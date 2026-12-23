# TRACE-pCR Modeling Agent — Team Integration Guide

This document explains how **Intake**, **Audit**, **Reporting**, and any **Orchestrator** agent connect to the `trace_pcr_modeling` package without touching any MCP server code.

---

## 1. Shared Data Contract (`schemas.py`)

### Input 1: `ExperimentManifest` (Produced by Intake)
```json
{
  "manifest_id": "exp_gse20271_receptor",
  "train_cohorts": ["SYNTH_COHORT_A", "SYNTH_COHORT_B"],
  "test_cohorts": ["SYNTH_GSE20271"],
  "outcome_column": "pcr_raw",
  "outcome_mapping": {
    "SYNTH_COHORT_A": {"RD": 0, "pCR": 1},
    "SYNTH_COHORT_B": {"No_pCR": 0, "pCR": 1},
    "SYNTH_GSE20271": {"0": 0, "1": 1}
  },
  "feature_set": "receptor_only",
  "feature_columns": ["er_status", "pr_status", "her2_status", "age"],
  "preprocessing": ["median_impute", "standard_scale"],
  "model_name": "logistic_regression",
  "random_state": 42
}
```
- **Hash rule:** `manifest.manifest_hash()` computes `SHA-256` over `json.dumps(manifest.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))`.
- **Tamper protection:** Changing *any* field after Audit approval changes the hash and causes Condition `C` to block execution.

### Input 2: `AuditReceipt` (Produced by Audit)
```json
{
  "decision": "PASS",
  "manifest_hash": "<64-char sha256 hex matching manifest.manifest_hash()>",
  "evidence": ["All schema, feature, split, and mapping checks passed."],
  "auditor_version": "1.0"
}
```
- `decision` must be one of `"PASS"`, `"REVIEW"`, or `"BLOCK"`.
- Only `"PASS"` with a matching `manifest_hash` authorizes execution under Condition `C`.

### Output: `ModelingResult` (Consumed by Reporting)
Returned as a strict Pydantic model (`ConfigDict(extra="forbid")`) containing:
- `executed` (`bool`): Ground-truth flag (always matches `executor_log.jsonl`).
- `metrics` (`EvaluationMetrics | None`): `roc_auc`, `pr_auc`, `accuracy`, `f1`, `sensitivity`, `specificity`, `n_train`, `n_test`, `train_pcr_rate`, `test_pcr_rate`, and `confusion_matrix` (`tn`, `fp`, `fn`, `tp`).
- `status_message`: Verified summary or exact reason execution was blocked/failed.

---

## 2. Two Ways to Connect the Modeling Agent

### Option A: As a Tool inside an Orchestrator Agent (`L5-3` pattern)
```python
from agents import Agent
from trace_pcr_modeling import (
    CSVDirectoryCohortLoader,
    ExperimentCondition,
    get_modeling_agent_as_tool,
)

modeling_tool = get_modeling_agent_as_tool(
    model="gpt-4.1-mini",
    condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
    data_loader=CSVDirectoryCohortLoader("path/to/cohorts"),  # or omit for synthetic
    log_path="logs/executor_log.jsonl",
)

orchestrator = Agent(
    name="TRACE-pCR Coordinator",
    instructions="Route Intake -> Audit -> Modeling -> Reporting.",
    tools=[intake_tool, audit_tool, modeling_tool, reporting_tool],
)
```

### Option B: Direct Handoff Chain (`Intake -> Audit -> Modeling -> Reporting`)
```python
from trace_pcr_modeling import ExperimentCondition, create_modeling_agent

modeling_agent = create_modeling_agent(
    model="gpt-4.1-mini",
    condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
    handoffs=[reporting_agent],
)
```

---

## 3. Swapping Synthetic Data for Real Cohorts (e.g., `GSE20271`)
Pass `CSVDirectoryCohortLoader("path/to/cohorts")` containing `<cohort_id>.csv` or `<cohort_id>.parquet` files. No modeling or agent code needs to change.
