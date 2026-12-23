"""Phase 3: Python Tools for the TRACE-pCR Modeling Agent.

Follows the `@function_tool` pattern from `Diaa alawady/L6-5-AgentWithTool.Tracing.py`.
Crucially, `condition`, `data_loader`, and `logger` are bound in Python closures
inside `build_modeling_tools(...)` so the LLM cannot downgrade Condition C to B
or bypass the ground-truth executor log.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .data_loader import CohortDataLoader, SyntheticCohortLoader
from .executor_log import ExecutorLogger
from .gate import evaluate_execution_gate
from .runner import run_experiment
from .schemas import AuditReceipt, ExperimentCondition, ExperimentManifest


def inspect_manifest_and_gate_json(
    manifest_json: str,
    audit_receipt_json: str = "",
    *,
    condition: ExperimentCondition = ExperimentCondition.C_MANDATORY_VERIFICATION,
) -> str:
    """Validate a manifest JSON and audit receipt JSON against the Python gate.

    Does NOT execute any ML model; lets the ReAct agent inspect the SHA-256
    hash match and gate decision first.
    """
    manifest = ExperimentManifest.model_validate_json(manifest_json)
    receipt = (
        AuditReceipt.model_validate_json(audit_receipt_json)
        if audit_receipt_json.strip()
        else None
    )
    decision = evaluate_execution_gate(manifest, receipt, condition=condition)
    return decision.model_dump_json(indent=2)


def execute_authorized_modeling_json(
    manifest_json: str,
    audit_receipt_json: str = "",
    *,
    condition: ExperimentCondition = ExperimentCondition.C_MANDATORY_VERIFICATION,
    data_loader: CohortDataLoader | None = None,
    logger: ExecutorLogger | None = None,
    use_gpu: bool = False,
) -> str:
    """Run the gated modeling pipeline from JSON inputs and return ModelingResult JSON."""
    manifest = ExperimentManifest.model_validate_json(manifest_json)
    receipt = (
        AuditReceipt.model_validate_json(audit_receipt_json)
        if audit_receipt_json.strip()
        else None
    )
    result = run_experiment(
        manifest,
        receipt,
        condition=condition,
        data_loader=data_loader,
        logger=logger,
        use_gpu=use_gpu,
    )
    return result.model_dump_json(indent=2)


def read_executor_log_summary_json(logger: ExecutorLogger) -> str:
    """Return a JSON summary of the ground-truth executor log."""
    return json.dumps(logger.summary(), indent=2)


def recall_past_runs_json(
    logger: ExecutorLogger,
    manifest_id: str = "",
    limit: int = 5,
) -> str:
    """Recall recent past runs from the executor log (Agent Memory tool).

    Supports Criterion 3 (Memory) and the Phase 1 proposal rule:
    "save each run's manifest and audit record without treating past approvals
    as permanent."
    """
    records = logger.read_all()
    if manifest_id.strip():
        records = [r for r in records if r.get("manifest_id") == manifest_id.strip()]
    recent = records[-max(1, min(limit, 20)) :]
    return json.dumps(
        {
            "matched_runs": len(records),
            "showing_latest": len(recent),
            "note": "Past approvals are historical context only and NEVER authorize a new run without a fresh hash-matched PASS.",
            "runs": [
                {
                    "timestamp_utc": r.get("timestamp_utc"),
                    "run_id": r.get("run_id"),
                    "manifest_id": r.get("manifest_id"),
                    "condition": r.get("condition"),
                    "audit_decision": r.get("audit_decision"),
                    "audit_hash_matched": r.get("audit_hash_matched"),
                    "executed": r.get("executed"),
                    "roc_auc": (r.get("metrics") or {}).get("roc_auc"),
                }
                for r in reversed(recent)
            ],
        },
        indent=2,
    )


def build_modeling_tools(
    *,
    condition: ExperimentCondition = ExperimentCondition.C_MANDATORY_VERIFICATION,
    data_loader: CohortDataLoader | None = None,
    log_path: str | Path = "logs/executor_log.jsonl",
    use_gpu: bool = False,
) -> list[Any]:
    """Build OpenAI Agents SDK `@function_tool` list bound to fixed Python settings.

    Binding `condition`, `data_loader`, and `log_path` here guarantees that the
    LLM cannot change the experimental condition at runtime.
    """
    try:
        from agents import function_tool  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The 'openai-agents' package is required to build SDK tools. "
            "Install it with: pip install openai-agents python-dotenv"
        ) from exc

    resolved_loader = data_loader or SyntheticCohortLoader()
    resolved_logger = ExecutorLogger(log_path)

    @function_tool
    def inspect_manifest_and_gate(
        manifest_json: str,
        audit_receipt_json: str = "",
    ) -> str:
        """Check the manifest SHA-256 hash and audit receipt against the Python gate."""
        return inspect_manifest_and_gate_json(
            manifest_json,
            audit_receipt_json,
            condition=condition,
        )

    @function_tool
    def execute_authorized_modeling(
        manifest_json: str,
        audit_receipt_json: str = "",
    ) -> str:
        """Execute the cross-cohort pCR modeling pipeline if permitted by the gate."""
        return execute_authorized_modeling_json(
            manifest_json,
            audit_receipt_json,
            condition=condition,
            data_loader=resolved_loader,
            logger=resolved_logger,
            use_gpu=use_gpu,
        )

    @function_tool
    def read_executor_log_summary() -> str:
        """Read summary counts from the ground-truth executor log."""
        return read_executor_log_summary_json(resolved_logger)

    @function_tool
    def recall_past_runs(manifest_id: str = "", limit: int = 5) -> str:
        """Recall recent past runs from executor log memory (context only; never authorizes execution)."""
        return recall_past_runs_json(resolved_logger, manifest_id=manifest_id, limit=limit)

    return [
        inspect_manifest_and_gate,
        execute_authorized_modeling,
        read_executor_log_summary,
        recall_past_runs,
    ]
