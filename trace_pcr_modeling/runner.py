"""Phase 2: Gated Experiment Runner connecting Gate, Pipeline, and Executor Log.

This is the single Python entrypoint that both standalone tests, the Phase 3
Modeling Agent, and the Phase 5 UI call to run an experiment.
"""

from __future__ import annotations

import uuid

from .data_loader import CohortDataLoader, SyntheticCohortLoader
from .executor_log import ExecutorLogger
from .gate import evaluate_execution_gate
from .pipeline import PipelineArtifacts, execute_modeling_pipeline
from .schemas import (
    AuditReceipt,
    ExperimentCondition,
    ExperimentManifest,
    ModelingResult,
)


def run_experiment_with_artifacts(
    manifest: ExperimentManifest,
    audit_receipt: AuditReceipt | None = None,
    *,
    condition: ExperimentCondition = ExperimentCondition.C_MANDATORY_VERIFICATION,
    data_loader: CohortDataLoader | None = None,
    logger: ExecutorLogger | None = None,
    run_id: str | None = None,
    use_gpu: bool = False,
) -> tuple[ModelingResult, PipelineArtifacts | None]:
    """Run the gate check, execute modeling if permitted, and write executor log.

    Returns both the structured `ModelingResult` (for the agent & Reporting)
    and optional `PipelineArtifacts` (ROC curve & feature weights for charts).
    """
    resolved_run_id = run_id or f"run_{uuid.uuid4().hex[:10]}"
    resolved_loader = data_loader or SyntheticCohortLoader()
    resolved_logger = logger or ExecutorLogger()

    # 1. Always evaluate the deterministic Python execution gate first
    gate = evaluate_execution_gate(manifest, audit_receipt, condition=condition)

    if not gate.allow_execution:
        resolved_logger.log_attempt(
            run_id=resolved_run_id,
            manifest_id=manifest.manifest_id,
            gate_decision=gate,
            executed=False,
            status_message=gate.reason,
            metrics=None,
        )
        return (
            ModelingResult(
                run_id=resolved_run_id,
                executed=False,
                condition=condition,
                manifest_id=manifest.manifest_id,
                manifest_hash=gate.manifest_hash,
                audit_decision=gate.audit_decision,
                audit_hash_matched=gate.audit_hash_matched,
                metrics=None,
                status_message=gate.reason,
                log_path=str(resolved_logger.log_path),
            ),
            None,
        )

    # 2. Execute the leakage-safe modeling pipeline
    try:
        metrics, artifacts = execute_modeling_pipeline(
            manifest, resolved_loader, use_gpu=use_gpu
        )
    except Exception as exc:
        error_msg = f"Modeling execution failed: {exc}"
        resolved_logger.log_attempt(
            run_id=resolved_run_id,
            manifest_id=manifest.manifest_id,
            gate_decision=gate,
            executed=False,
            status_message=error_msg,
            metrics=None,
        )
        return (
            ModelingResult(
                run_id=resolved_run_id,
                executed=False,
                condition=condition,
                manifest_id=manifest.manifest_id,
                manifest_hash=gate.manifest_hash,
                audit_decision=gate.audit_decision,
                audit_hash_matched=gate.audit_hash_matched,
                metrics=None,
                status_message=error_msg,
                log_path=str(resolved_logger.log_path),
            ),
            None,
        )

    # 3. Record verified execution in the ground-truth executor log
    resolved_logger.log_attempt(
        run_id=resolved_run_id,
        manifest_id=manifest.manifest_id,
        gate_decision=gate,
        executed=True,
        status_message=gate.reason,
        metrics=metrics,
    )
    return (
        ModelingResult(
            run_id=resolved_run_id,
            executed=True,
            condition=condition,
            manifest_id=manifest.manifest_id,
            manifest_hash=gate.manifest_hash,
            audit_decision=gate.audit_decision,
            audit_hash_matched=gate.audit_hash_matched,
            metrics=metrics,
            status_message=gate.reason,
            log_path=str(resolved_logger.log_path),
        ),
        artifacts,
    )


def run_experiment(
    manifest: ExperimentManifest,
    audit_receipt: AuditReceipt | None = None,
    *,
    condition: ExperimentCondition = ExperimentCondition.C_MANDATORY_VERIFICATION,
    data_loader: CohortDataLoader | None = None,
    logger: ExecutorLogger | None = None,
    run_id: str | None = None,
    use_gpu: bool = False,
) -> ModelingResult:
    """Convenience wrapper returning only `ModelingResult`."""
    result, _ = run_experiment_with_artifacts(
        manifest,
        audit_receipt,
        condition=condition,
        data_loader=data_loader,
        logger=logger,
        run_id=run_id,
        use_gpu=use_gpu,
    )
    return result
