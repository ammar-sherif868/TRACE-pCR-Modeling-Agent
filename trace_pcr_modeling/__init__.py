"""TRACE-pCR Modeling Package (Phases 1–3: Contracts, Gate, Engine, Agent)."""

from .agent import (
    MODELING_AGENT_INSTRUCTIONS,
    create_modeling_agent,
    format_modeling_request,
    get_modeling_agent_as_tool,
    run_modeling_agent_sync,
)
from .data_loader import (
    CohortDataLoader,
    CSVDirectoryCohortLoader,
    RealGEOClinicalLoader,
    SyntheticCohortLoader,
)
from .executor_log import ExecutorLogger
from .gate import evaluate_execution_gate
from .pipeline import PipelineArtifacts, execute_modeling_pipeline
from .runner import run_experiment, run_experiment_with_artifacts
from .schemas import (
    AuditDecision,
    AuditReceipt,
    ConfusionMatrixCounts,
    EvaluationMetrics,
    ExperimentCondition,
    ExperimentManifest,
    GateDecision,
    ModelingResult,
)
from .tools import (
    build_modeling_tools,
    execute_authorized_modeling_json,
    inspect_manifest_and_gate_json,
    read_executor_log_summary_json,
    recall_past_runs_json,
)

__all__ = [
    "AuditDecision",
    "AuditReceipt",
    "CohortDataLoader",
    "ConfusionMatrixCounts",
    "CSVDirectoryCohortLoader",
    "EvaluationMetrics",
    "ExecutorLogger",
    "ExperimentCondition",
    "ExperimentManifest",
    "GateDecision",
    "MODELING_AGENT_INSTRUCTIONS",
    "ModelingResult",
    "PipelineArtifacts",
    "RealGEOClinicalLoader",
    "SyntheticCohortLoader",
    "build_modeling_tools",
    "create_modeling_agent",
    "evaluate_execution_gate",
    "execute_authorized_modeling_json",
    "execute_modeling_pipeline",
    "format_modeling_request",
    "get_modeling_agent_as_tool",
    "inspect_manifest_and_gate_json",
    "read_executor_log_summary_json",
    "recall_past_runs_json",
    "run_experiment",
    "run_experiment_with_artifacts",
    "run_modeling_agent_sync",
]
