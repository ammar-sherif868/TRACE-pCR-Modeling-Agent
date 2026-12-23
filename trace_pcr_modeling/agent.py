
from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

from .data_loader import CohortDataLoader, SyntheticCohortLoader
from .schemas import (
    AuditReceipt,
    ExperimentCondition,
    ExperimentManifest,
    ModelingResult,
)
from .tools import build_modeling_tools

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-flash-lite-latest"

MODELING_AGENT_INSTRUCTIONS = """
You are the TRACE-pCR Modeling Agent for cross-cohort breast cancer pCR prediction.

**STRICT ROLE BOUNDARIES**
- Your ONLY job is to verify execution authorization via your Python tools, run
  the modeling pipeline when permitted, and return the exact verified result.
- Python rules—never your own judgment—control whether execution is permitted.
- NEVER override a BLOCK, REVIEW, or manifest hash mismatch.
- NEVER invent, estimate, or hallucinate metrics (ROC-AUC, accuracy, F1, etc.).
- NEVER claim that a model ran unless `executed` is `true` in the tool output.
**STEP-BY-STEP REACT WORKFLOW**
1. If the read-only Cohort Catalog MCP server is attached, call
   `validate_features_against_dictionary(feature_columns)` (or
   `get_cohort_dictionary`) to confirm feature rules against the official
   study dictionary.
2. Call `recall_past_runs(manifest_id)` to check historical run context from
   the executor log. Remember: past approvals are memory context ONLY and NEVER
   authorize a new run.
3. Call `inspect_manifest_and_gate(manifest_json, audit_receipt_json)` to check
   the current manifest SHA-256 hash and audit approval status.
4. Reflect on the gate decision, then call
   `execute_authorized_modeling(manifest_json, audit_receipt_json)` so the
   Python execution controller logs the official attempt and runs the ML
   pipeline if permitted.
5. Return the exact structured `ModelingResult` fields from the tool output
   without altering any numbers, hashes, or execution flags.
""".strip()


def format_modeling_request(
    manifest: ExperimentManifest,
    audit_receipt: AuditReceipt | None = None,
) -> str:
    """Format a manifest + optional audit receipt into a clean prompt for the agent."""
    receipt_block = (
        audit_receipt.model_dump_json(indent=2)
        if audit_receipt is not None
        else "(none provided)"
    )
    return (
        "Process the following TRACE-pCR modeling request.\n\n"
        "### ExperimentManifest (JSON)\n"
        f"{manifest.model_dump_json(indent=2)}\n\n"
        "### AuditReceipt (JSON)\n"
        f"{receipt_block}\n"
    )


def _build_gemini_model(model_name: str) -> Any:
    """Wrap Gemini's OpenAI-compatible endpoint in an Agents SDK model object."""
    try:
        from agents import OpenAIChatCompletionsModel  # type: ignore[import-not-found]
        from openai import AsyncOpenAI  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The 'openai-agents' and 'openai' packages are required for Live Gemini Agent mode. "
            "Install them with: pip install openai-agents python-dotenv"
        ) from exc

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "GEMINI_API_KEY is not set. Get a free key from "
            "https://aistudio.google.com/apikey and add GEMINI_API_KEY=... to your .env file "
            "(or Hugging Face Space Secrets)."
        )

    # Disable OpenAI cloud trace export when running purely on Gemini
    try:
        from agents import set_tracing_disabled  # type: ignore[import-not-found]

        set_tracing_disabled(True)
    except ImportError:
        pass

    client = AsyncOpenAI(api_key=api_key, base_url=GEMINI_BASE_URL)
    return OpenAIChatCompletionsModel(model=model_name, openai_client=client)


def create_modeling_agent(
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    condition: ExperimentCondition = ExperimentCondition.C_MANDATORY_VERIFICATION,
    data_loader: CohortDataLoader | None = None,
    log_path: str | Path = "logs/executor_log.jsonl",
    use_gpu: bool = False,
    temperature: float = 0.0,
    handoffs: list[Any] | None = None,
    mcp_servers: list[Any] | None = None,
) -> Any:
    """Create the standalone TRACE-pCR Modeling Agent backed by Google Gemini."""
    try:
        from agents import Agent, ModelSettings  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The 'openai-agents' package is required to create the Modeling Agent. "
            "Install it with: pip install openai-agents python-dotenv"
        ) from exc

    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]

        load_dotenv()
    except ImportError:
        pass

    gemini_model = _build_gemini_model(model)
    tools = build_modeling_tools(
        condition=condition,
        data_loader=data_loader or SyntheticCohortLoader(),
        log_path=log_path,
        use_gpu=use_gpu,
    )

    kwargs: dict[str, Any] = dict(
        name="TRACE-pCR Modeling Agent",
        instructions=MODELING_AGENT_INSTRUCTIONS,
        model=gemini_model,
        model_settings=ModelSettings(temperature=temperature),
        tools=tools,
        output_type=ModelingResult,
        handoffs=handoffs or [],
    )
    if mcp_servers:
        kwargs["mcp_servers"] = mcp_servers

    return Agent(**kwargs)


def get_modeling_agent_as_tool(
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    condition: ExperimentCondition = ExperimentCondition.C_MANDATORY_VERIFICATION,
    data_loader: CohortDataLoader | None = None,
    log_path: str | Path = "logs/executor_log.jsonl",
    use_gpu: bool = False,
    tool_name: str = "trace_pcr_modeling_agent",
    tool_description: str = (
        "Executes an audited cross-cohort breast cancer pCR modeling manifest "
        "through the Python hash-verified gate and returns verified metrics."
    ),
) -> Any:
    """Expose the Modeling Agent as a sub-agent tool (pattern from L5-3)."""
    agent = create_modeling_agent(
        model=model,
        condition=condition,
        data_loader=data_loader,
        log_path=log_path,
        use_gpu=use_gpu,
    )
    return agent.as_tool(
        tool_name=tool_name,
        tool_description=tool_description,
    )


async def run_modeling_agent_with_mcp(
    manifest: ExperimentManifest,
    audit_receipt: AuditReceipt | None = None,
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    condition: ExperimentCondition = ExperimentCondition.C_MANDATORY_VERIFICATION,
    data_loader: CohortDataLoader | None = None,
    log_path: str | Path = "logs/executor_log.jsonl",
    use_gpu: bool = False,
    trace_name: str = "TRACE-pCR Modeling Workflow (Gemini + Local STDIO MCP)",
) -> ModelingResult:
    """Run the Gemini Modeling Agent connected to the local read-only STDIO MCP server."""
    from agents import Runner, trace  # type: ignore[import-not-found]
    from agents.mcp import MCPServerStdio  # type: ignore[import-not-found]

    mcp_server = MCPServerStdio(
        name="trace-pcr-cohort-catalog",
        params={
            "command": sys.executable,
            "args": ["-m", "trace_pcr_modeling.cohort_mcp_server"],
        },
        cache_tools_list=True,
    )

    prompt = format_modeling_request(manifest, audit_receipt)
    async with mcp_server:
        agent = create_modeling_agent(
            model=model,
            condition=condition,
            data_loader=data_loader,
            log_path=log_path,
            use_gpu=use_gpu,
            mcp_servers=[mcp_server],
        )
        with trace(trace_name):
            run_result = await Runner.run(agent, input=prompt)

    output = run_result.final_output
    if isinstance(output, ModelingResult):
        return output
    return ModelingResult.model_validate(output)


def run_modeling_agent_sync(
    manifest: ExperimentManifest,
    audit_receipt: AuditReceipt | None = None,
    *,
    model: str = DEFAULT_GEMINI_MODEL,
    condition: ExperimentCondition = ExperimentCondition.C_MANDATORY_VERIFICATION,
    data_loader: CohortDataLoader | None = None,
    log_path: str | Path = "logs/executor_log.jsonl",
    use_gpu: bool = False,
    use_mcp: bool = False,
    trace_name: str = "TRACE-pCR Modeling Workflow (Gemini)",
) -> ModelingResult:
    """Run the Gemini-backed Modeling Agent synchronously via OpenAI Agents SDK.

    Set `use_mcp=True` to attach the local read-only STDIO Cohort Catalog MCP server.
    """
    if use_mcp:
        return asyncio.run(
            run_modeling_agent_with_mcp(
                manifest,
                audit_receipt,
                model=model,
                condition=condition,
                data_loader=data_loader,
                log_path=log_path,
                use_gpu=use_gpu,
                trace_name=trace_name,
            )
        )

    try:
        from agents import Runner, trace  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "The 'openai-agents' package is required to run the Modeling Agent. "
            "Install it with: pip install openai-agents python-dotenv"
        ) from exc

    agent = create_modeling_agent(
        model=model,
        condition=condition,
        data_loader=data_loader,
        log_path=log_path,
        use_gpu=use_gpu,
    )
    prompt = format_modeling_request(manifest, audit_receipt)

    with trace(trace_name):
        run_result = Runner.run_sync(agent, input=prompt)

    output = run_result.final_output
    if isinstance(output, ModelingResult):
        return output
    return ModelingResult.model_validate(output)
