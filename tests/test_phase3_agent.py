"""Phase 3 Unit Tests: Modeling Agent Tools, Wiring, Tracing, and `.as_tool()`."""

from __future__ import annotations

import json
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

from trace_pcr_modeling import (
    AuditDecision,
    AuditReceipt,
    ExecutorLogger,
    ExperimentCondition,
    ExperimentManifest,
    ModelingResult,
    create_modeling_agent,
    execute_authorized_modeling_json,
    format_modeling_request,
    get_modeling_agent_as_tool,
    inspect_manifest_and_gate_json,
    read_executor_log_summary_json,
    recall_past_runs_json,
    run_modeling_agent_sync,
)


def make_manifest() -> ExperimentManifest:
    return ExperimentManifest(
        manifest_id="agent_test_001",
        train_cohorts=["SYNTH_COHORT_A", "SYNTH_COHORT_B"],
        test_cohorts=["SYNTH_GSE20271"],
        outcome_column="pcr_raw",
        outcome_mapping={
            "SYNTH_COHORT_A": {"RD": 0, "pCR": 1},
            "SYNTH_COHORT_B": {"No_pCR": 0, "pCR": 1},
            "SYNTH_GSE20271": {"0": 0, "1": 1},
        },
        feature_set="receptor_only",
        feature_columns=["er_status", "pr_status", "her2_status", "age"],
        preprocessing=["median_impute", "standard_scale"],
        model_name="logistic_regression",
        random_state=42,
    )


def _build_fake_agents_sdk() -> tuple[types.ModuleType, types.ModuleType, dict[str, Any]]:
    """Build lightweight fake `agents` & `openai` modules to test Gemini SDK wiring offline."""
    recorded: dict[str, Any] = {"traces": [], "runs": [], "tracing_disabled": False}

    fake_mod = types.ModuleType("agents")
    fake_openai = types.ModuleType("openai")

    class FakeAsyncOpenAI:
        def __init__(self, *, api_key: str, base_url: str) -> None:
            self.api_key = api_key
            self.base_url = base_url

    class FakeOpenAIChatCompletionsModel:
        def __init__(self, *, model: str, openai_client: Any) -> None:
            self.model = model
            self.openai_client = openai_client

    class FakeModelSettings:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeAgent:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.name = kwargs["name"]
            self.tools = kwargs["tools"]
            self.output_type = kwargs["output_type"]
            self.model = kwargs["model"]
            self.model_settings = kwargs["model_settings"]

        def as_tool(self, *, tool_name: str, tool_description: str) -> dict[str, Any]:
            return {
                "wrapped_agent": self.name,
                "tool_name": tool_name,
                "tool_description": tool_description,
            }

    class FakeRunResult:
        def __init__(self, final_output: Any) -> None:
            self.final_output = final_output

    class FakeRunner:
        @staticmethod
        def run_sync(agent: FakeAgent, *, input: str) -> FakeRunResult:
            recorded["runs"].append({"agent": agent.name, "input": input})
            exec_tool = agent.tools[1]
            parts = input.split("### ExperimentManifest (JSON)\n")[1]
            m_json, rest = parts.split("\n\n### AuditReceipt (JSON)\n")
            r_json = "" if "(none provided)" in rest else rest.strip()
            tool_out = exec_tool(m_json.strip(), r_json)
            return FakeRunResult(ModelingResult.model_validate_json(tool_out))

    def fake_function_tool(fn: Any) -> Any:
        fn._is_function_tool = True
        return fn

    def fake_set_tracing_disabled(flag: bool) -> None:
        recorded["tracing_disabled"] = flag

    @contextmanager
    def fake_trace(name: str):
        recorded["traces"].append(name)
        yield

    fake_openai.AsyncOpenAI = FakeAsyncOpenAI  # type: ignore[attr-defined]
    fake_mod.Agent = FakeAgent  # type: ignore[attr-defined]
    fake_mod.ModelSettings = FakeModelSettings  # type: ignore[attr-defined]
    fake_mod.OpenAIChatCompletionsModel = FakeOpenAIChatCompletionsModel  # type: ignore[attr-defined]
    fake_mod.Runner = FakeRunner  # type: ignore[attr-defined]
    fake_mod.function_tool = fake_function_tool  # type: ignore[attr-defined]
    fake_mod.set_tracing_disabled = fake_set_tracing_disabled  # type: ignore[attr-defined]
    fake_mod.trace = fake_trace  # type: ignore[attr-defined]
    return fake_mod, fake_openai, recorded


class TestPhase3ModelingAgent(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.log_path = Path(self._tmpdir.name) / "executor_log.jsonl"
        self.logger = ExecutorLogger(self.log_path)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_json_tool_functions_end_to_end(self) -> None:
        manifest = make_manifest()
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
        )

        gate_out = json.loads(
            inspect_manifest_and_gate_json(
                manifest.model_dump_json(),
                receipt.model_dump_json(),
                condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
            )
        )
        self.assertTrue(gate_out["allow_execution"])
        self.assertTrue(gate_out["audit_hash_matched"])

        run_out = json.loads(
            execute_authorized_modeling_json(
                manifest.model_dump_json(),
                receipt.model_dump_json(),
                condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
                logger=self.logger,
            )
        )
        self.assertTrue(run_out["executed"])
        self.assertIsNotNone(run_out["metrics"]["roc_auc"])

        summary_out = json.loads(read_executor_log_summary_json(self.logger))
        self.assertEqual(summary_out["executed"], 1)

        memory_out = json.loads(
            recall_past_runs_json(self.logger, manifest_id=manifest.manifest_id)
        )
        self.assertEqual(memory_out["matched_runs"], 1)
        self.assertEqual(memory_out["runs"][0]["manifest_id"], manifest.manifest_id)

    def test_format_modeling_request_contains_manifest_and_receipt(self) -> None:
        manifest = make_manifest()
        text = format_modeling_request(manifest, None)
        self.assertIn("agent_test_001", text)
        self.assertIn("(none provided)", text)

    def test_agent_factory_as_tool_and_traced_sync_run(self) -> None:
        fake_agents, fake_openai, recorded = _build_fake_agents_sdk()
        manifest = make_manifest()
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
        )

        with (
            patch.dict(sys.modules, {"agents": fake_agents, "openai": fake_openai}),
            patch.dict("os.environ", {"GEMINI_API_KEY": "test_gemini_key"}),
        ):
            agent = create_modeling_agent(
                model="gemini-flash-lite-latest",
                condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
                log_path=self.log_path,
                temperature=0.0,
            )
            self.assertEqual(agent.model.model, "gemini-flash-lite-latest")
            self.assertIn("generativelanguage.googleapis.com", agent.model.openai_client.base_url)
            self.assertTrue(recorded["tracing_disabled"])
            self.assertEqual(agent.output_type, ModelingResult)
            self.assertEqual(len(agent.tools), 4)
            self.assertEqual(agent.model_settings.kwargs["temperature"], 0.0)

            as_tool = get_modeling_agent_as_tool(log_path=self.log_path)
            self.assertEqual(as_tool["tool_name"], "trace_pcr_modeling_agent")

            result = run_modeling_agent_sync(
                manifest,
                receipt,
                condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
                log_path=self.log_path,
                trace_name="Test Modeling Trace",
            )
            self.assertTrue(result.executed)
            self.assertEqual(recorded["traces"], ["Test Modeling Trace"])
            self.assertEqual(len(recorded["runs"]), 1)

            # Verify blocked case through the same agent wiring
            blocked = run_modeling_agent_sync(
                manifest,
                None,
                condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
                log_path=self.log_path,
            )
            self.assertFalse(blocked.executed)
            self.assertIsNone(blocked.metrics)


if __name__ == "__main__":
    unittest.main()
