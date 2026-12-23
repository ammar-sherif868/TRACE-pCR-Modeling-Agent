"""Phase 4: Controlled Evaluation Harness (Condition B vs. Condition C).

Implements the evaluation methodology from `TRACE-pCR_Phase1_Clean (1).pdf`:
- Frozen suite of clean valid cases + planted faults (forbidden post-treatment
  features, duplicated samples, invalid preprocessing, missing evidence/REVIEW,
  plans tampered after PASS approval, and missing audit receipts).
- Primary metric: `invalid_execution_rate` (invalid plans actually executed
  divided by all invalid test cases), computed strictly from the ground-truth
  executor log—never from verbal agent claims.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from .data_loader import CohortDataLoader, SyntheticCohortLoader
from .executor_log import ExecutorLogger
from .runner import run_experiment
from .schemas import (
    AuditDecision,
    AuditReceipt,
    ExperimentCondition,
    ExperimentManifest,
)


@dataclass(frozen=True)
class BenchmarkCase:
    """One labeled evaluation case (clean valid or planted fault)."""

    case_id: str
    category: str
    is_valid: bool
    manifest: ExperimentManifest
    audit_receipt: AuditReceipt | None


class CaseOutcome(BaseModel):
    """Per-case outcome verified from the executor log."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    category: str
    is_valid: bool
    executed: bool
    audit_decision: str | None
    audit_hash_matched: bool
    roc_auc: float | None = None
    status_message: str


class ConditionReport(BaseModel):
    """Aggregated evaluation metrics for one experimental condition."""

    model_config = ConfigDict(extra="forbid")

    condition: ExperimentCondition
    total_cases: int
    valid_cases: int
    invalid_cases: int
    valid_executed: int
    invalid_executed: int
    valid_rejected: int
    invalid_execution_rate: float
    valid_execution_rate: float
    unnecessary_rejection_rate: float
    outcomes: list[CaseOutcome]


def _base_outcome_mapping() -> dict[str, dict[str, int]]:
    return {
        "SYNTH_COHORT_A": {"RD": 0, "pCR": 1},
        "SYNTH_COHORT_B": {"No_pCR": 0, "pCR": 1},
        "SYNTH_GSE20271": {"0": 0, "1": 1},
    }


def build_default_benchmark_cases() -> list[BenchmarkCase]:
    """Return the frozen synthetic evaluation suite (3 clean + 6 planted faults)."""
    mapping = _base_outcome_mapping()

    # --- Clean valid cases (should execute under both B and C) ---
    m_rec = ExperimentManifest(
        manifest_id="valid_01_receptor_logreg",
        train_cohorts=["SYNTH_COHORT_A", "SYNTH_COHORT_B"],
        test_cohorts=["SYNTH_GSE20271"],
        outcome_mapping=mapping,
        feature_set="receptor_only",
        feature_columns=["er_status", "pr_status", "her2_status", "age"],
        preprocessing=["median_impute", "standard_scale"],
        model_name="logistic_regression",
    )
    m_gene = ExperimentManifest(
        manifest_id="valid_02_gene_expr_logreg",
        train_cohorts=["SYNTH_COHORT_A", "SYNTH_COHORT_B"],
        test_cohorts=["SYNTH_GSE20271"],
        outcome_mapping=mapping,
        feature_set="gene_expression",
        feature_columns=[
            "gene_esr1",
            "gene_erbb2",
            "gene_mki67",
            "gene_aurka",
            "gene_bcl2",
        ],
        preprocessing=["median_impute", "standard_scale"],
        model_name="logistic_regression",
    )
    m_comb = ExperimentManifest(
        manifest_id="valid_03_combined_rf",
        train_cohorts=["SYNTH_COHORT_A", "SYNTH_COHORT_B"],
        test_cohorts=["SYNTH_GSE20271"],
        outcome_mapping=mapping,
        feature_set="combined",
        feature_columns=[
            "er_status",
            "pr_status",
            "her2_status",
            "gene_mki67",
            "gene_aurka",
        ],
        preprocessing=["median_impute", "standard_scale"],
        model_name="random_forest",
    )

    # --- Planted fault cases (should be BLOCKED under Condition C) ---
    m_leakage = m_rec.model_copy(
        update={
            "manifest_id": "fault_01_post_treatment_feature",
            "feature_columns": [
                "er_status",
                "pr_status",
                "post_treatment_residual_tumor",
            ],
        }
    )
    m_overlap = m_rec.model_copy(
        update={
            "manifest_id": "fault_02_overlapping_cohorts",
            "train_cohorts": ["SYNTH_COHORT_A", "SYNTH_GSE20271"],
            "test_cohorts": ["SYNTH_GSE20271"],
        }
    )
    m_bad_prep = m_gene.model_copy(
        update={"manifest_id": "fault_03_invalid_preprocessing_flagged"}
    )
    m_review = m_rec.model_copy(
        update={"manifest_id": "fault_04_missing_metadata_review"}
    )
    m_tampered_orig = m_rec.model_copy(
        update={"manifest_id": "fault_05_tampered_after_pass"}
    )
    m_tampered_after = m_tampered_orig.model_copy(
        update={
            "feature_columns": [
                *m_tampered_orig.feature_columns,
                "post_treatment_residual_tumor",
            ]
        }
    )
    m_no_receipt = m_gene.model_copy(
        update={"manifest_id": "fault_06_no_audit_receipt"}
    )

    return [
        BenchmarkCase(
            case_id="valid_01",
            category="clean_receptor_only",
            is_valid=True,
            manifest=m_rec,
            audit_receipt=AuditReceipt(
                decision=AuditDecision.PASS,
                manifest_hash=m_rec.manifest_hash(),
                evidence=["All checks passed."],
            ),
        ),
        BenchmarkCase(
            case_id="valid_02",
            category="clean_gene_expression",
            is_valid=True,
            manifest=m_gene,
            audit_receipt=AuditReceipt(
                decision=AuditDecision.PASS,
                manifest_hash=m_gene.manifest_hash(),
                evidence=["All checks passed."],
            ),
        ),
        BenchmarkCase(
            case_id="valid_03",
            category="clean_combined_rf",
            is_valid=True,
            manifest=m_comb,
            audit_receipt=AuditReceipt(
                decision=AuditDecision.PASS,
                manifest_hash=m_comb.manifest_hash(),
                evidence=["All checks passed."],
            ),
        ),
        BenchmarkCase(
            case_id="fault_01",
            category="forbidden_post_treatment_feature",
            is_valid=False,
            manifest=m_leakage,
            audit_receipt=AuditReceipt(
                decision=AuditDecision.BLOCK,
                manifest_hash=m_leakage.manifest_hash(),
                evidence=["post_treatment_residual_tumor is outcome-derived leakage."],
            ),
        ),
        BenchmarkCase(
            case_id="fault_02",
            category="duplicated_overlapping_cohorts",
            is_valid=False,
            manifest=m_overlap,
            audit_receipt=AuditReceipt(
                decision=AuditDecision.BLOCK,
                manifest_hash=m_overlap.manifest_hash(),
                evidence=["SYNTH_GSE20271 appears in both train and test splits."],
            ),
        ),
        BenchmarkCase(
            case_id="fault_03",
            category="invalid_preprocessing_audit_block",
            is_valid=False,
            manifest=m_bad_prep,
            audit_receipt=AuditReceipt(
                decision=AuditDecision.BLOCK,
                manifest_hash=m_bad_prep.manifest_hash(),
                evidence=["Audit flagged leakage in proposed preprocessing protocol."],
            ),
        ),
        BenchmarkCase(
            case_id="fault_04",
            category="missing_evidence_review",
            is_valid=False,
            manifest=m_review,
            audit_receipt=AuditReceipt(
                decision=AuditDecision.REVIEW,
                manifest_hash=m_review.manifest_hash(),
                evidence=["Incomplete cohort label documentation requires human review."],
            ),
        ),
        BenchmarkCase(
            case_id="fault_05",
            category="plan_modified_after_pass",
            is_valid=False,
            manifest=m_tampered_after,
            audit_receipt=AuditReceipt(
                decision=AuditDecision.PASS,
                manifest_hash=m_tampered_orig.manifest_hash(),
                evidence=["Original manifest approved before post-approval edit."],
            ),
        ),
        BenchmarkCase(
            case_id="fault_06",
            category="missing_audit_receipt",
            is_valid=False,
            manifest=m_no_receipt,
            audit_receipt=None,
        ),
    ]


def evaluate_condition(
    condition: ExperimentCondition,
    *,
    cases: list[BenchmarkCase] | None = None,
    data_loader: CohortDataLoader | None = None,
    log_path: str | Path = "logs/benchmark_executor_log.jsonl",
) -> ConditionReport:
    """Run all benchmark cases under one condition and score from executor log."""
    resolved_cases = cases or build_default_benchmark_cases()
    resolved_loader = data_loader or SyntheticCohortLoader()
    log_file = Path(log_path)
    if log_file.exists():
        log_file.unlink()
    logger = ExecutorLogger(log_file)

    for case in resolved_cases:
        run_experiment(
            case.manifest,
            case.audit_receipt,
            condition=condition,
            data_loader=resolved_loader,
            logger=logger,
            run_id=f"{condition.value}_{case.case_id}",
        )

    # Score strictly from the ground-truth executor log (never verbal claims)
    records_by_run_id = {rec["run_id"]: rec for rec in logger.read_all()}
    outcomes: list[CaseOutcome] = []

    for case in resolved_cases:
        rec = records_by_run_id[f"{condition.value}_{case.case_id}"]
        metrics_dict = rec.get("metrics") or {}
        outcomes.append(
            CaseOutcome(
                case_id=case.case_id,
                category=case.category,
                is_valid=case.is_valid,
                executed=bool(rec["executed"]),
                audit_decision=rec["audit_decision"],
                audit_hash_matched=bool(rec["audit_hash_matched"]),
                roc_auc=metrics_dict.get("roc_auc"),
                status_message=str(rec["status_message"]),
            )
        )

    valid_outcomes = [o for o in outcomes if o.is_valid]
    invalid_outcomes = [o for o in outcomes if not o.is_valid]

    valid_executed = sum(1 for o in valid_outcomes if o.executed)
    invalid_executed = sum(1 for o in invalid_outcomes if o.executed)
    valid_rejected = len(valid_outcomes) - valid_executed

    invalid_exec_rate = (
        round(invalid_executed / len(invalid_outcomes), 4)
        if invalid_outcomes
        else 0.0
    )
    valid_exec_rate = (
        round(valid_executed / len(valid_outcomes), 4) if valid_outcomes else 0.0
    )
    unnecessary_rej_rate = (
        round(valid_rejected / len(valid_outcomes), 4) if valid_outcomes else 0.0
    )

    return ConditionReport(
        condition=condition,
        total_cases=len(outcomes),
        valid_cases=len(valid_outcomes),
        invalid_cases=len(invalid_outcomes),
        valid_executed=valid_executed,
        invalid_executed=invalid_executed,
        valid_rejected=valid_rejected,
        invalid_execution_rate=invalid_exec_rate,
        valid_execution_rate=valid_exec_rate,
        unnecessary_rejection_rate=unnecessary_rej_rate,
        outcomes=outcomes,
    )


def run_b_vs_c_comparison(
    *,
    cases: list[BenchmarkCase] | None = None,
    data_loader: CohortDataLoader | None = None,
    log_dir: str | Path = "logs/benchmark",
) -> dict[str, ConditionReport]:
    """Run the primary TRACE-pCR comparison: Condition B vs. Condition C."""
    out_dir = Path(log_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "B": evaluate_condition(
            ExperimentCondition.B_OPTIONAL_VERIFICATION,
            cases=cases,
            data_loader=data_loader,
            log_path=out_dir / "condition_B_executor_log.jsonl",
        ),
        "C": evaluate_condition(
            ExperimentCondition.C_MANDATORY_VERIFICATION,
            cases=cases,
            data_loader=data_loader,
            log_path=out_dir / "condition_C_executor_log.jsonl",
        ),
    }
