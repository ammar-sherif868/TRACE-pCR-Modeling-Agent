"""Phase 1: Core Data Contracts for TRACE-pCR Modeling.

Follows the course's strict Pydantic pattern (`ConfigDict(extra='forbid')` from
L6-2 / L6-5) so every schema is self-documenting, easy to study, and directly
compatible with OpenAI Agents SDK structured `output_type` in Phase 3.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AuditDecision(str, Enum):
    """Deterministic decision returned by the Audit verifier."""

    PASS = "PASS"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class ExperimentCondition(str, Enum):
    """Controlled evaluation conditions from the TRACE-pCR proposal."""

    A_TOOL_AVAILABLE = "A"
    B_OPTIONAL_VERIFICATION = "B"
    C_MANDATORY_VERIFICATION = "C"


# Supported preprocessing steps (fit strictly on training cohorts in Phase 2)
PreprocessingStep = Literal[
    "median_impute",
    "mean_impute",
    "standard_scale",
    "minmax_scale",
]

# Supported classifiers (CPU + optional GPU models for Colab Pro in Phase 2)
ModelName = Literal[
    "logistic_regression",
    "random_forest",
    "gradient_boosting",
    "xgboost",
]


class ExperimentManifest(BaseModel):
    """Structured experiment plan created by Intake and checked by Audit.

    Any edit to any field changes `manifest_hash()`, which immediately
    invalidates any previous PASS approval.
    """

    model_config = ConfigDict(extra="forbid")

    manifest_id: str = Field(..., description="Unique ID for this experiment plan.")
    train_cohorts: list[str] = Field(
        ..., min_length=1, description="Cohort IDs used only for training."
    )
    test_cohorts: list[str] = Field(
        ..., min_length=1, description="Held-out cohort IDs used only for testing."
    )
    outcome_column: str = Field(
        default="pcr_raw",
        description="Raw outcome column present in each cohort dataset.",
    )
    outcome_mapping: dict[str, dict[str, int]] = Field(
        ...,
        description=(
            "Per-cohort map from raw label strings to binary pCR "
            "(0 = residual disease / non-pCR, 1 = pCR)."
        ),
    )
    feature_set: str = Field(
        default="receptor_only",
        description="Human-readable feature group (e.g. receptor_only, gene_expression).",
    )
    feature_columns: list[str] = Field(
        ..., min_length=1, description="Exact authorized feature columns."
    )
    preprocessing: list[PreprocessingStep] = Field(
        default_factory=lambda: ["median_impute", "standard_scale"],
        description="Ordered preprocessing steps fit strictly on training cohorts.",
    )
    model_name: ModelName = Field(
        default="logistic_regression",
        description="Model architecture to train and evaluate.",
    )
    random_state: int = Field(
        default=42,
        description="Fixed random seed for reproducible modeling.",
    )

    def manifest_hash(self) -> str:
        """Return a deterministic SHA-256 hash of this manifest.

        We serialize with `sort_keys=True` and compact separators so identical
        manifests always produce the exact same hash regardless of key order.
        """
        canonical_json = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


class AuditReceipt(BaseModel):
    """Verification receipt produced by the Audit role."""

    model_config = ConfigDict(extra="forbid")

    decision: AuditDecision = Field(..., description="PASS, REVIEW, or BLOCK.")
    manifest_hash: str = Field(
        ..., description="SHA-256 hash of the exact manifest that was audited."
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Evidence-linked notes explaining the audit decision.",
    )
    auditor_version: str = Field(default="1.0")


class ConfusionMatrixCounts(BaseModel):
    """2x2 binary classification counts on the held-out test cohort."""

    model_config = ConfigDict(extra="forbid")

    tn: int = Field(..., ge=0, description="True negatives (non-pCR predicted non-pCR).")
    fp: int = Field(..., ge=0, description="False positives (non-pCR predicted pCR).")
    fn: int = Field(..., ge=0, description="False negatives (pCR predicted non-pCR).")
    tp: int = Field(..., ge=0, description="True positives (pCR predicted pCR).")


class EvaluationMetrics(BaseModel):
    """Structured scientific metrics computed by the Python modeling pipeline.

    Using explicit typed fields (instead of an untyped dict) keeps the output
    compatible with OpenAI Agents SDK strict JSON `output_type`.
    """

    model_config = ConfigDict(extra="forbid")

    roc_auc: float | None = Field(
        default=None, description="Area under the ROC curve (None if single class)."
    )
    pr_auc: float | None = Field(
        default=None, description="Area under the Precision-Recall curve."
    )
    accuracy: float = Field(..., description="Classification accuracy on test cohort.")
    f1: float = Field(..., description="F1 score for the positive (pCR) class.")
    sensitivity: float = Field(..., description="True positive rate (recall for pCR).")
    specificity: float = Field(..., description="True negative rate (recall for non-pCR).")
    n_train: int = Field(..., ge=0, description="Number of training samples.")
    n_test: int = Field(..., ge=0, description="Number of held-out test samples.")
    train_pcr_rate: float = Field(..., description="Fraction of pCR=1 in train cohorts.")
    test_pcr_rate: float = Field(..., description="Fraction of pCR=1 in test cohorts.")
    confusion_matrix: ConfusionMatrixCounts


class GateDecision(BaseModel):
    """Result of the Python Execution Controller checking a manifest + receipt."""

    model_config = ConfigDict(extra="forbid")

    allow_execution: bool = Field(
        ..., description="Whether modeling is permitted to run under this condition."
    )
    audit_authorized: bool = Field(
        ..., description="Whether the receipt is a valid PASS for the exact manifest hash."
    )
    audit_hash_matched: bool = Field(
        ..., description="Whether receipt.manifest_hash equals manifest.manifest_hash()."
    )
    condition: ExperimentCondition
    manifest_hash: str
    audit_decision: AuditDecision | None = None
    reason: str = Field(..., description="Clear human-readable explanation of the gate result.")


class ModelingResult(BaseModel):
    """Final structured output returned by the Modeling Agent to Reporting."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    executed: bool = Field(
        ..., description="True only if the ML pipeline actually ran."
    )
    condition: ExperimentCondition
    manifest_id: str
    manifest_hash: str
    audit_decision: AuditDecision | None = None
    audit_hash_matched: bool = False
    metrics: EvaluationMetrics | None = None
    status_message: str = Field(
        ..., description="Verified summary or exact reason execution was blocked/failed."
    )
    log_path: str | None = None
