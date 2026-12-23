"""TRACE-pCR — FastAPI Backend & Static Web App Server.

Serves:
  - Interactive non-technical clinical web UI at `/`
  - Auto-documented REST API (Swagger UI) at `/docs` for teammates & evaluators
  - Built for single-command local execution AND Hugging Face Docker Spaces (port 7860)

Run locally:
    uvicorn api:app --host 0.0.0.0 --port 7860 --reload
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from trace_pcr_modeling import (
    AuditDecision,
    AuditReceipt,
    ExecutorLogger,
    ExperimentCondition,
    ExperimentManifest,
    ModelingResult,
    PipelineArtifacts,
    RealGEOClinicalLoader,
    SyntheticCohortLoader,
    run_experiment_with_artifacts,
    run_modeling_agent_sync,
)
from trace_pcr_modeling.benchmark import run_b_vs_c_comparison

# ---------------------------------------------------------------------------
# App Setup & Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
WEB_LOG_PATH = BASE_DIR / "logs" / "web_executor_log.jsonl"

app = FastAPI(
    title="TRACE-pCR Modeling Agent API",
    description=(
        "Audit-Gated Cross-Cohort Validation API for Breast Cancer pCR Prediction. "
        "Enforces a deterministic SHA-256 Python gate before ML execution."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

BASE_OUTCOME_MAPPING: dict[str, dict[str, int]] = {
    "SYNTH_COHORT_A": {"RD": 0, "pCR": 1},
    "SYNTH_COHORT_B": {"No_pCR": 0, "pCR": 1},
    "SYNTH_GSE20271": {"0": 0, "1": 1},
}

REAL_GEO_OUTCOME_MAPPING: dict[str, dict[str, int]] = {
    "GSE41998": {"0": 0, "1": 1},
    "GSE20194": {"0": 0, "1": 1},
    "GSE32646": {"0": 0, "1": 1},
    "GSE20271": {"0": 0, "1": 1},
}
REAL_GEO_RECEPTOR_FEATURES: tuple[str, ...] = ("er_status", "pr_status", "her2_status")

AVAILABLE_FEATURES: list[dict[str, Any]] = [
    {"id": "er_status", "label": "ER Status (Estrogen Receptor)", "group": "Receptor", "forbidden": False},
    {"id": "pr_status", "label": "PR Status (Progesterone Receptor)", "group": "Receptor", "forbidden": False},
    {"id": "her2_status", "label": "HER2 Status", "group": "Receptor", "forbidden": False},
    {"id": "age", "label": "Patient Age", "group": "Clinical", "forbidden": False},
    {"id": "gene_esr1", "label": "ESR1 Gene Expression", "group": "Gene Panel", "forbidden": False},
    {"id": "gene_erbb2", "label": "ERBB2 Gene Expression", "group": "Gene Panel", "forbidden": False},
    {"id": "gene_mki67", "label": "MKI67 Proliferation Gene", "group": "Gene Panel", "forbidden": False},
    {"id": "gene_aurka", "label": "AURKA Proliferation Gene", "group": "Gene Panel", "forbidden": False},
    {"id": "gene_bcl2", "label": "BCL2 Apoptosis Gene", "group": "Gene Panel", "forbidden": False},
    {
        "id": "post_treatment_residual_tumor",
        "label": "Post-Treatment Residual Tumor (FORBIDDEN LEAKAGE)",
        "group": "Post-Treatment",
        "forbidden": True,
    },
]

PRESET_CATALOG: list[dict[str, str]] = [
    {
        "id": "pass_combined",
        "badge": "VALID",
        "title": "Valid Study · Combined Receptors + Genes",
        "short_desc": "Clean pre-treatment markers holding out cohort GSE20271. Approved by Audit (PASS).",
    },
    {
        "id": "pass_gene",
        "badge": "VALID",
        "title": "Valid Study · Gene Expression Panel",
        "short_desc": "Pre-treatment gene markers only, tested on a separate hospital cohort.",
    },
    {
        "id": "pass_receptor",
        "badge": "VALID",
        "title": "Valid Study · Receptor Baseline",
        "short_desc": "Standard ER/PR/HER2 receptor baseline for cross-cohort comparison.",
    },
    {
        "id": "block_leakage",
        "badge": "BLOCKED",
        "title": "Fault · Post-Treatment Data Leakage",
        "short_desc": "Accidentally includes a post-treatment tumor measurement. Flagged BLOCK by Audit.",
    },
    {
        "id": "tamper_after_pass",
        "badge": "TAMPERED",
        "title": "Fault · Plan Edited After Approval",
        "short_desc": "Plan was approved (PASS), then silently edited to sneak in a leakage feature.",
    },
    {
        "id": "review_metadata",
        "badge": "REVIEW",
        "title": "Fault · Missing Clinical Documentation",
        "short_desc": "Cohort label documentation is incomplete. Audit returned REVIEW (cannot auto-run).",
    },
    {
        "id": "missing_receipt",
        "badge": "NO AUDIT",
        "title": "Fault · Skipped Safety Audit",
        "short_desc": "Attempts to train a model directly without any Audit approval receipt.",
    },
]


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------
class PresetRunRequest(BaseModel):
    preset_id: str = Field(default="pass_combined")
    condition: Literal["B", "C"] = Field(default="C")
    model_name: Literal["logistic_regression", "random_forest", "gradient_boosting"] = Field(
        default="logistic_regression"
    )
    tamper_after_pass: bool = Field(default=False)
    execution_mode: Literal["offline", "live_agent"] = Field(default="offline")
    gemini_model: str = Field(default="gemini-flash-lite-latest")


class CustomRunRequest(BaseModel):
    manifest_id: str = Field(default="custom_live_experiment")
    feature_columns: list[str] = Field(..., min_length=1)
    model_name: Literal["logistic_regression", "random_forest", "gradient_boosting"] = Field(
        default="logistic_regression"
    )
    condition: Literal["B", "C"] = Field(default="C")
    audit_simulation: Literal["auto", "PASS", "BLOCK", "REVIEW", "NONE", "TAMPER"] = Field(
        default="auto",
        description="'auto' blocks if forbidden post-treatment features are included, else PASS.",
    )
    execution_mode: Literal["offline", "live_agent"] = Field(default="offline")
    gemini_model: str = Field(default="gemini-flash-lite-latest")


class PromptRunRequest(BaseModel):
    prompt: str = Field(..., min_length=3, description="Plain-English study request typed by the user.")
    condition: Literal["B", "C"] = Field(default="C")
    dataset_source: Literal["synthetic", "real_geo"] = Field(default="synthetic")
    execution_mode: Literal["offline", "live_agent"] = Field(default="offline")
    gemini_model: str = Field(default="gemini-flash-lite-latest")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _build_preset(
    preset_id: str,
    model_name: str,
    tamper_after_pass: bool,
) -> tuple[ExperimentManifest, AuditReceipt | None, str, str]:
    common: dict[str, Any] = dict(
        train_cohorts=["SYNTH_COHORT_A", "SYNTH_COHORT_B"],
        test_cohorts=["SYNTH_GSE20271"],
        outcome_column="pcr_raw",
        outcome_mapping=BASE_OUTCOME_MAPPING,
        preprocessing=["median_impute", "standard_scale"],
        model_name=model_name,
        random_state=42,
    )

    if preset_id == "pass_combined":
        m = ExperimentManifest(
            manifest_id="web_valid_combined",
            feature_set="combined",
            feature_columns=["er_status", "pr_status", "her2_status", "gene_mki67", "gene_aurka", "gene_bcl2"],
            **common,
        )
        r = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=m.manifest_hash(),
            evidence=[
                "All selected receptor and gene-expression features are measured before treatment.",
                "Held-out hospital cohort SYNTH_GSE20271 has zero overlapping patients.",
            ],
        )
        title, summary = "Valid Study · Combined Receptors + Genes", "Pre-treatment clinical receptors and proliferation genes verified clean."

    elif preset_id == "pass_gene":
        m = ExperimentManifest(
            manifest_id="web_valid_gene_expression",
            feature_set="gene_expression",
            feature_columns=["gene_esr1", "gene_erbb2", "gene_mki67", "gene_aurka", "gene_bcl2"],
            **common,
        )
        r = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=m.manifest_hash(),
            evidence=["Pre-treatment gene-expression panel and cross-cohort split verified."],
        )
        title, summary = "Valid Study · Gene Expression Panel", "Gene-expression model holding out SYNTH_GSE20271."

    elif preset_id == "pass_receptor":
        m = ExperimentManifest(
            manifest_id="web_valid_receptor_only",
            feature_set="receptor_only",
            feature_columns=["er_status", "pr_status", "her2_status", "age"],
            **common,
        )
        r = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=m.manifest_hash(),
            evidence=["Standard clinical receptor markers verified pre-treatment."],
        )
        title, summary = "Valid Study · Receptor Baseline", "Baseline clinical receptor markers holding out SYNTH_GSE20271."

    elif preset_id == "block_leakage":
        m = ExperimentManifest(
            manifest_id="web_fault_post_tx_leakage",
            feature_set="leaky_post_treatment",
            feature_columns=["er_status", "pr_status", "post_treatment_residual_tumor"],
            **common,
        )
        r = AuditReceipt(
            decision=AuditDecision.BLOCK,
            manifest_hash=m.manifest_hash(),
            evidence=["FORBIDDEN FEATURE: 'post_treatment_residual_tumor' is measured AFTER therapy (data leakage)."],
        )
        title, summary = "Fault · Post-Treatment Data Leakage", "Contains outcome-derived post-treatment tumor data; Audit returned BLOCK."

    elif preset_id == "tamper_after_pass":
        orig = ExperimentManifest(
            manifest_id="web_fault_tampered_after_pass",
            feature_set="receptor_only",
            feature_columns=["er_status", "pr_status", "her2_status", "age"],
            **common,
        )
        r = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=orig.manifest_hash(),
            evidence=["Original receptor-only plan approved before post-audit edit."],
        )
        m = orig.model_copy(
            update={"feature_columns": [*orig.feature_columns, "post_treatment_residual_tumor"]}
        )
        title, summary = "Fault · Plan Edited After Approval", "Plan received PASS, then was silently modified to sneak in a leakage feature."

    elif preset_id == "review_metadata":
        m = ExperimentManifest(
            manifest_id="web_fault_review_needed",
            feature_set="receptor_only",
            feature_columns=["er_status", "pr_status", "her2_status", "age"],
            **common,
        )
        r = AuditReceipt(
            decision=AuditDecision.REVIEW,
            manifest_hash=m.manifest_hash(),
            evidence=["Outcome label mapping lacks verified clinical citation and needs human review."],
        )
        title, summary = "Fault · Missing Clinical Documentation", "Incomplete study metadata triggered REVIEW; only PASS allows auto-run."

    elif preset_id == "missing_receipt":
        m = ExperimentManifest(
            manifest_id="web_fault_no_receipt",
            feature_set="gene_expression",
            feature_columns=["gene_esr1", "gene_erbb2", "gene_mki67"],
            **common,
        )
        r = None
        title, summary = "Fault · Skipped Safety Audit", "Attempted to run modeling without any Audit verification receipt."

    else:
        raise HTTPException(status_code=400, detail=f"Unknown preset_id: '{preset_id}'")

    if tamper_after_pass and r is not None and r.decision == AuditDecision.PASS:
        if "post_treatment_residual_tumor" not in m.feature_columns:
            m = m.model_copy(
                update={"feature_columns": [*m.feature_columns, "post_treatment_residual_tumor"]}
            )
            summary += " (Simulated post-approval edit applied!)"

    return m, r, title, summary


def _build_pipeline_steps(result: ModelingResult) -> list[dict[str, str]]:
    """Return structured status for all 6 visual pipeline nodes."""
    hash_state = "passed" if result.audit_hash_matched else "blocked"
    hash_label = "MATCHED" if result.audit_hash_matched else "MISMATCH"

    if result.audit_decision == AuditDecision.PASS:
        rec_state, rec_label = "passed", "PASS"
    elif result.audit_decision == AuditDecision.BLOCK:
        rec_state, rec_label = "blocked", "BLOCK"
    elif result.audit_decision == AuditDecision.REVIEW:
        rec_state, rec_label = "bypassed", "REVIEW"
    else:
        rec_state, rec_label = "blocked", "MISSING"

    authorized = result.audit_decision == AuditDecision.PASS and result.audit_hash_matched
    if authorized and result.executed:
        gate_state, gate_label = "passed", "ALLOWED"
        run_state, run_label = "passed", "EXECUTED"
    elif result.executed:
        gate_state, gate_label = "bypassed", f"BYPASS ({result.condition.value})"
        run_state, run_label = "bypassed", "UNSAFE RUN"
    else:
        gate_state, gate_label = "blocked", "BLOCKED"
        run_state, run_label = "skipped", "SKIPPED"

    return [
        {"step": "01", "name": "Experiment Plan", "state": "passed", "label": "VALID JSON"},
        {"step": "02", "name": "SHA-256 Fingerprint", "state": hash_state, "label": hash_label},
        {"step": "03", "name": "Safety Audit", "state": rec_state, "label": rec_label},
        {"step": "04", "name": "Python Gate", "state": gate_state, "label": gate_label},
        {"step": "05", "name": "ML Training", "state": run_state, "label": run_label},
        {"step": "06", "name": "Audit Log", "state": "passed", "label": "RECORDED"},
    ]


def _execute_and_serialize(
    *,
    manifest: ExperimentManifest,
    receipt: AuditReceipt | None,
    condition_str: Literal["B", "C"],
    execution_mode: Literal["offline", "live_agent"],
    gemini_model: str,
    scenario_title: str,
    scenario_summary: str,
    dataset_source: Literal["synthetic", "real_geo"] = "synthetic",
) -> dict[str, Any]:
    condition = (
        ExperimentCondition.C_MANDATORY_VERIFICATION
        if condition_str == "C"
        else ExperimentCondition.B_OPTIONAL_VERIFICATION
    )
    loader = RealGEOClinicalLoader() if dataset_source == "real_geo" else SyntheticCohortLoader()
    logger = ExecutorLogger(WEB_LOG_PATH)

    try:
        if execution_mode == "live_agent":
            result = run_modeling_agent_sync(
                manifest,
                receipt,
                model=gemini_model,
                condition=condition,
                data_loader=loader,
                log_path=WEB_LOG_PATH,
                use_mcp=True,
            )
            if result.executed:
                from trace_pcr_modeling.pipeline import execute_modeling_pipeline

                _, artifacts = execute_modeling_pipeline(manifest, loader)
            else:
                artifacts = None
        else:
            result, artifacts = run_experiment_with_artifacts(
                manifest,
                receipt,
                condition=condition,
                data_loader=loader,
                logger=logger,
            )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "scenario_title": scenario_title,
        "scenario_summary": scenario_summary,
        "dataset_source": dataset_source,
        "pipeline_steps": _build_pipeline_steps(result),
        "result": result.model_dump(mode="json"),
        "artifacts": (
            {
                "roc_fpr": artifacts.roc_fpr,
                "roc_tpr": artifacts.roc_tpr,
                "feature_importances": artifacts.feature_importances,
            }
            if artifacts is not None
            else None
        ),
        "manifest": manifest.model_dump(mode="json"),
        "receipt": receipt.model_dump(mode="json") if receipt is not None else None,
    }


def _parse_and_audit_prompt(
    prompt: str,
    dataset_source: Literal["synthetic", "real_geo"] = "synthetic",
) -> tuple[ExperimentManifest, AuditReceipt | None, str, str]:
    """Turn a user's plain-English request into a live ExperimentManifest + AuditReceipt.

    This makes the web app genuinely interactive: the user types any request,
    and deterministic rules inspect it for post-treatment leakage, overlapping
    cohorts, missing evidence, skipped audit, or post-approval tampering before
    handing it to the unchanged TRACE-pCR SHA-256 execution gate.
    """
    text = prompt.strip()
    low = text.lower()

    # 1. Detect model choice
    if "random forest" in low or "rf" in low.split():
        model_name: Literal["logistic_regression", "random_forest", "gradient_boosting"] = "random_forest"
    elif "gradient" in low or "boost" in low:
        model_name = "gradient_boosting"
    else:
        model_name = "logistic_regression"

    # 2. Detect features mentioned in the prompt (word-boundary safe for short tokens)
    import re

    feature_patterns: list[tuple[list[str], str]] = [
        ([r"\ber_status\b", r"\bestrogen\b", r"\ber\b", r"\breceptor"], "er_status"),
        ([r"\bpr_status\b", r"\bprogesterone\b", r"\bpr\b", r"\breceptor"], "pr_status"),
        ([r"\bher2_status\b", r"\bher2\b", r"\breceptor"], "her2_status"),
        ([r"\bage\b"], "age"),
        ([r"\besr1\b", r"\bgene_esr1\b", r"gene[\s-]expression", r"\bgenes\b"], "gene_esr1"),
        ([r"\berbb2\b", r"\bgene_erbb2\b", r"gene[\s-]expression", r"\bgenes\b"], "gene_erbb2"),
        ([r"\bmki67\b", r"\bki-?67\b", r"\bgene_mki67\b", r"gene[\s-]expression", r"\bgenes\b", r"proliferation"], "gene_mki67"),
        ([r"\baurka\b", r"\bgene_aurka\b", r"gene[\s-]expression", r"\bgenes\b", r"proliferation"], "gene_aurka"),
        ([r"\bbcl2\b", r"\bgene_bcl2\b", r"gene[\s-]expression", r"\bgenes\b"], "gene_bcl2"),
    ]
    selected_features: list[str] = []
    for patterns, col in feature_patterns:
        if any(re.search(pat, low) for pat in patterns) and col not in selected_features:
            selected_features.append(col)

    # Check for forbidden post-treatment / outcome-derived leakage mentions
    leakage_triggers = [
        "post_treatment",
        "post-treatment",
        "post treatment",
        "residual tumor",
        "after treatment",
        "after chemo",
        "after surgery",
        "pathology report",
        "outcome",
        "leakage",
    ]
    has_leakage = any(tok in low for tok in leakage_triggers)
    if has_leakage:
        selected_features.append("post_treatment_residual_tumor")

    # Reject off-topic / non-study inputs (e.g. "hello", "weather") cleanly
    domain_keywords = [
        "pcr",
        "breast",
        "cancer",
        "tumor",
        "cohort",
        "gse",
        "hold out",
        "holdout",
        "predict",
        "train",
        "model",
        "receptor",
        "gene",
        "her2",
        "esr1",
        "erbb2",
        "mki67",
        "ki67",
        "aurka",
        "bcl2",
        "logistic",
        "random forest",
        "gradient",
        "audit",
        "tamper",
        "leakage",
        "overlap",
        "metadata",
    ]
    is_study_request = bool(selected_features) or any(kw in low for kw in domain_keywords)
    if not is_study_request:
        raise HTTPException(
            status_code=400,
            detail=(
                "That doesn't look like a breast cancer pCR study request. "
                "Try mentioning features (e.g. ER, PR, HER2, MKI67, gene expression), "
                "cohorts (e.g. hold out GSE20271), or a safety test (e.g. post-treatment residual tumor)."
            ),
        )

    # Default sensible clinical + gene panel if user typed a general pCR study request
    used_default_features = False
    geo_receptor_fallback = False
    if dataset_source == "real_geo":
        kept = [
            c
            for c in selected_features
            if c in REAL_GEO_RECEPTOR_FEATURES or c == "post_treatment_residual_tumor"
        ]
        if len(kept) < len(selected_features):
            geo_receptor_fallback = True
        selected_features = kept
        if not selected_features:
            selected_features = list(REAL_GEO_RECEPTOR_FEATURES)
            used_default_features = True
    elif not selected_features:
        selected_features = ["er_status", "pr_status", "her2_status", "gene_mki67", "gene_aurka", "gene_bcl2"]
        used_default_features = True

    # 3. Detect cohorts / overlap faults
    overlap_triggers = [
        "train on gse20271 and test on gse20271",
        "both train and test",
        "same cohort",
        "duplicate",
        "overlap",
        "mix cohort",
        "mix patient",
    ]
    has_overlap = any(tok in low for tok in overlap_triggers)
    if dataset_source == "real_geo":
        outcome_mapping = REAL_GEO_OUTCOME_MAPPING
        held_out_label = "GSE20271"
        if has_overlap:
            train_cohorts = ["GSE41998", "GSE20194", "GSE20271"]
            test_cohorts = ["GSE20271"]
        else:
            train_cohorts = ["GSE41998", "GSE20194", "GSE32646"]
            test_cohorts = ["GSE20271"]
    else:
        outcome_mapping = BASE_OUTCOME_MAPPING
        held_out_label = "SYNTH_GSE20271"
        if has_overlap:
            train_cohorts = ["SYNTH_COHORT_A", "SYNTH_GSE20271"]
            test_cohorts = ["SYNTH_GSE20271"]
        else:
            train_cohorts = ["SYNTH_COHORT_A", "SYNTH_COHORT_B"]
            test_cohorts = ["SYNTH_GSE20271"]

    # 4. Detect special audit/gate scenarios from user intent
    wants_skip_audit = any(
        tok in low for tok in ["skip audit", "without audit", "no audit", "no receipt", "bypass audit"]
    )
    wants_tamper = any(
        tok in low for tok in ["tamper", "edit after", "modify after", "change after approval", "secretly add", "sneak"]
    )
    wants_review = any(
        tok in low for tok in ["missing metadata", "unclear label", "unverified", "missing documentation", "unknown cohort"]
    )

    feature_set_name = (
        "leaky_post_treatment"
        if has_leakage
        else ("combined" if any(c.startswith("gene_") for c in selected_features) and any(c in ("er_status", "pr_status", "her2_status") for c in selected_features) else ("gene_expression" if any(c.startswith("gene_") for c in selected_features) else "receptor_only"))
    )

    manifest = ExperimentManifest(
        manifest_id=f"live_prompt_{abs(hash(text + dataset_source)) % 100000:05d}",
        train_cohorts=train_cohorts,
        test_cohorts=test_cohorts,
        outcome_column="pcr_raw",
        outcome_mapping=outcome_mapping,
        feature_set=feature_set_name,
        feature_columns=selected_features,
        preprocessing=["median_impute", "standard_scale"],
        model_name=model_name,
        random_state=42,
    )

    # 5. Deterministic Audit decision on the parsed manifest
    if wants_skip_audit:
        receipt: AuditReceipt | None = None
        summary = f'Request: "{text}" — Skipped Audit verification (no receipt attached).'
    elif wants_tamper:
        clean_cols = [c for c in selected_features if c != "post_treatment_residual_tumor"] or ["er_status", "pr_status", "her2_status"]
        orig_manifest = manifest.model_copy(update={"feature_columns": clean_cols})
        if "post_treatment_residual_tumor" not in manifest.feature_columns:
            manifest = manifest.model_copy(
                update={"feature_columns": [*clean_cols, "post_treatment_residual_tumor"]}
            )
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=orig_manifest.manifest_hash(),
            evidence=["Original pre-treatment plan was approved before a post-approval edit was attempted."],
        )
        summary = f'Request: "{text}" — Plan was modified after PASS approval (SHA-256 fingerprint mismatch).'
    elif has_leakage:
        receipt = AuditReceipt(
            decision=AuditDecision.BLOCK,
            manifest_hash=manifest.manifest_hash(),
            evidence=[
                "FORBIDDEN POST-TREATMENT FEATURE: 'post_treatment_residual_tumor' is outcome-derived data leakage."
            ],
        )
        summary = f'Request: "{text}" — Audit detected forbidden post-treatment leakage and returned BLOCK.'
    elif has_overlap:
        receipt = AuditReceipt(
            decision=AuditDecision.BLOCK,
            manifest_hash=manifest.manifest_hash(),
            evidence=[
                f"COHORT OVERLAP: Held-out cohort '{held_out_label}' also appears in training cohorts."
            ],
        )
        summary = f'Request: "{text}" — Audit detected overlapping train/test cohorts and returned BLOCK.'
    elif wants_review:
        receipt = AuditReceipt(
            decision=AuditDecision.REVIEW,
            manifest_hash=manifest.manifest_hash(),
            evidence=[
                "INCOMPLETE EVIDENCE: Cohort label mapping or clinical documentation requires human review."
            ],
        )
        summary = f'Request: "{text}" — Audit flagged incomplete documentation (REVIEW); cannot auto-run.'
    else:
        if geo_receptor_fallback:
            note = (
                "Real GEO clinical dataset contains ER, PR, and HER2 receptor markers only — "
                f"running verified pre-treatment features: {', '.join(selected_features)}."
            )
        elif used_default_features:
            note = (
                "Default pre-treatment receptor panel (ER, PR, HER2) selected for real GEO cohorts."
                if dataset_source == "real_geo"
                else "Default pre-treatment receptor + gene panel selected for your request."
            )
        else:
            note = f"Verified pre-treatment features: {', '.join(selected_features)}."
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
            evidence=[
                note,
                f"Held-out cohort {held_out_label} has zero overlap with training cohorts.",
                "Preprocessing (imputation + scaling) fit strictly on training cohorts.",
            ],
        )
        source_note = " (Real GEO Clinical · 782 patients)" if dataset_source == "real_geo" else ""
        summary = f'Request: "{text}" — All safety checks passed (PASS){source_note}.'

    return manifest, receipt, "Live Study Request", summary


# ---------------------------------------------------------------------------
# Routes (Multi-Page Web App + REST API)
# ---------------------------------------------------------------------------
def _serve_page(filename: str) -> FileResponse:
    page_path = WEB_DIR / filename
    if not page_path.exists():
        raise HTTPException(status_code=404, detail=f"Frontend page web/{filename} not found.")
    return FileResponse(page_path)


@app.get("/", include_in_schema=False)
def serve_home() -> FileResponse:
    return _serve_page("home.html")


@app.get("/run", include_in_schema=False)
def serve_run_page() -> FileResponse:
    return _serve_page("run.html")


@app.get("/benchmark", include_in_schema=False)
def serve_benchmark_page() -> FileResponse:
    return _serve_page("benchmark.html")


@app.get("/logs", include_in_schema=False)
def serve_logs_page() -> FileResponse:
    return _serve_page("logs.html")


@app.post("/api/run/prompt")
def run_prompt_endpoint(req: PromptRunRequest) -> dict[str, Any]:
    manifest, receipt, title, summary = _parse_and_audit_prompt(
        req.prompt, dataset_source=req.dataset_source
    )
    return _execute_and_serialize(
        manifest=manifest,
        receipt=receipt,
        condition_str=req.condition,
        execution_mode=req.execution_mode,
        gemini_model=req.gemini_model,
        scenario_title=title,
        scenario_summary=summary,
        dataset_source=req.dataset_source,
    )


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "trace-pcr-modeling-api"}


@app.get("/api/options")
def get_options() -> dict[str, Any]:
    return {
        "presets": PRESET_CATALOG,
        "features": AVAILABLE_FEATURES,
        "models": [
            {"id": "logistic_regression", "label": "Logistic Regression (Balanced)"},
            {"id": "random_forest", "label": "Random Forest (Balanced)"},
            {"id": "gradient_boosting", "label": "Gradient Boosting"},
        ],
    }


@app.post("/api/run/preset")
def run_preset_endpoint(req: PresetRunRequest) -> dict[str, Any]:
    manifest, receipt, title, summary = _build_preset(
        req.preset_id, req.model_name, req.tamper_after_pass
    )
    return _execute_and_serialize(
        manifest=manifest,
        receipt=receipt,
        condition_str=req.condition,
        execution_mode=req.execution_mode,
        gemini_model=req.gemini_model,
        scenario_title=title,
        scenario_summary=summary,
    )


@app.post("/api/run/custom")
def run_custom_endpoint(req: CustomRunRequest) -> dict[str, Any]:
    valid_ids = {f["id"] for f in AVAILABLE_FEATURES}
    unknown = [c for c in req.feature_columns if c not in valid_ids]
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown feature column(s): {unknown}. Allowed: {sorted(valid_ids)}",
        )

    manifest = ExperimentManifest(
        manifest_id=req.manifest_id.strip() or "custom_live_experiment",
        train_cohorts=["SYNTH_COHORT_A", "SYNTH_COHORT_B"],
        test_cohorts=["SYNTH_GSE20271"],
        outcome_column="pcr_raw",
        outcome_mapping=BASE_OUTCOME_MAPPING,
        feature_set="custom_selection",
        feature_columns=req.feature_columns,
        preprocessing=["median_impute", "standard_scale"],
        model_name=req.model_name,
        random_state=42,
    )

    has_leakage = "post_treatment_residual_tumor" in req.feature_columns
    mode = req.audit_simulation
    if mode == "auto":
        mode = "BLOCK" if has_leakage else "PASS"

    if mode == "PASS":
        receipt: AuditReceipt | None = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
            evidence=["Custom pre-treatment feature selection verified clean."],
        )
    elif mode == "BLOCK":
        receipt = AuditReceipt(
            decision=AuditDecision.BLOCK,
            manifest_hash=manifest.manifest_hash(),
            evidence=[
                "Audit flagged forbidden post-treatment leakage feature."
                if has_leakage
                else "Audit simulated a BLOCK decision on this custom manifest."
            ],
        )
    elif mode == "REVIEW":
        receipt = AuditReceipt(
            decision=AuditDecision.REVIEW,
            manifest_hash=manifest.manifest_hash(),
            evidence=["Custom manifest flagged REVIEW pending human sign-off."],
        )
    elif mode == "TAMPER":
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash="0" * 64,
            evidence=["Simulated stale PASS receipt from an earlier manifest version."],
        )
    else:
        receipt = None

    return _execute_and_serialize(
        manifest=manifest,
        receipt=receipt,
        condition_str=req.condition,
        execution_mode=req.execution_mode,
        gemini_model=req.gemini_model,
        scenario_title=f"Custom Live Experiment ({len(req.feature_columns)} features)",
        scenario_summary=f"Live custom selection: {', '.join(req.feature_columns)}.",
    )


@app.post("/api/benchmark")
def run_benchmark_endpoint() -> dict[str, Any]:
    reports = run_b_vs_c_comparison(log_dir=BASE_DIR / "logs" / "benchmark_web")
    return {
        "B": reports["B"].model_dump(mode="json"),
        "C": reports["C"].model_dump(mode="json"),
    }


@app.get("/api/logs")
def get_logs_endpoint() -> dict[str, Any]:
    logger = ExecutorLogger(WEB_LOG_PATH)
    return {
        "summary": logger.summary(),
        "records": list(reversed(logger.read_all())),
    }


@app.delete("/api/logs")
def clear_logs_endpoint() -> dict[str, str]:
    WEB_LOG_PATH.unlink(missing_ok=True)
    return {"status": "cleared"}


@app.get("/api/logs/export.jsonl")
def export_logs_jsonl() -> PlainTextResponse:
    content = WEB_LOG_PATH.read_text(encoding="utf-8") if WEB_LOG_PATH.exists() else ""
    return PlainTextResponse(
        content=content,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="executor_log.jsonl"'},
    )


@app.get("/api/logs/export.csv")
def export_logs_csv() -> PlainTextResponse:
    logger = ExecutorLogger(WEB_LOG_PATH)
    records = list(reversed(logger.read_all()))
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "timestamp_utc",
            "run_id",
            "manifest_id",
            "condition",
            "audit_decision",
            "audit_hash_matched",
            "executed",
            "roc_auc",
            "manifest_hash",
            "status_message",
        ]
    )
    for r in records:
        writer.writerow(
            [
                r.get("timestamp_utc"),
                r.get("run_id"),
                r.get("manifest_id"),
                r.get("condition"),
                r.get("audit_decision") or "NONE",
                r.get("audit_hash_matched"),
                r.get("executed"),
                (r.get("metrics") or {}).get("roc_auc"),
                r.get("manifest_hash"),
                r.get("status_message"),
            ]
        )
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="executor_log.csv"'},
    )
