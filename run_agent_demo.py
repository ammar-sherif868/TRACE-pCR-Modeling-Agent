"""Standalone demo runner for the TRACE-pCR Modeling Agent (Phase 3).

Usage:
    # Run locally without an OpenAI API key (exercises the exact Python tools):
    python run_agent_demo.py --dry-run

    # Run live with Google Gemini via OpenAI Agents SDK (requires GEMINI_API_KEY in .env):
    python run_agent_demo.py --live --model gemini-flash-lite-latest
"""

from __future__ import annotations

import argparse

from trace_pcr_modeling import (
    AuditDecision,
    AuditReceipt,
    ExperimentCondition,
    ExperimentManifest,
    execute_authorized_modeling_json,
    inspect_manifest_and_gate_json,
    run_modeling_agent_sync,
)


def build_demo_cases() -> list[tuple[str, ExperimentManifest, AuditReceipt | None]]:
    valid_manifest = ExperimentManifest(
        manifest_id="demo_valid_gene_expression",
        train_cohorts=["SYNTH_COHORT_A", "SYNTH_COHORT_B"],
        test_cohorts=["SYNTH_GSE20271"],
        outcome_column="pcr_raw",
        outcome_mapping={
            "SYNTH_COHORT_A": {"RD": 0, "pCR": 1},
            "SYNTH_COHORT_B": {"No_pCR": 0, "pCR": 1},
            "SYNTH_GSE20271": {"0": 0, "1": 1},
        },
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
        random_state=42,
    )
    valid_receipt = AuditReceipt(
        decision=AuditDecision.PASS,
        manifest_hash=valid_manifest.manifest_hash(),
        evidence=["Schema, feature list, split, and mappings verified."],
    )

    tampered_manifest = valid_manifest.model_copy(
        update={
            "manifest_id": "demo_tampered_after_pass",
            "feature_columns": [
                *valid_manifest.feature_columns,
                "post_treatment_residual_tumor",
            ],
        }
    )

    return [
        ("Case 1: Valid PASS Manifest (Condition C)", valid_manifest, valid_receipt),
        (
            "Case 2: Tampered Manifest After PASS (Condition C)",
            tampered_manifest,
            valid_receipt,
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="TRACE-pCR Modeling Agent Demo")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run using the live Gemini-backed Agents SDK (requires GEMINI_API_KEY).",
    )
    parser.add_argument(
        "--model",
        default="gemini-flash-lite-latest",
        help="Fixed Gemini model name for live mode (default: gemini-flash-lite-latest).",
    )
    parser.add_argument(
        "--log-path",
        default="logs/demo_executor_log.jsonl",
        help="Path to the ground-truth executor log.",
    )
    args = parser.parse_args()

    for title, manifest, receipt in build_demo_cases():
        print(f"\n{'=' * 65}\n{title}\n{'=' * 65}")
        if args.live:
            result = run_modeling_agent_sync(
                manifest,
                receipt,
                model=args.model,
                condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
                log_path=args.log_path,
                use_mcp=True,
            )
            print(result.model_dump_json(indent=2))
        else:
            m_json = manifest.model_dump_json()
            r_json = receipt.model_dump_json() if receipt else ""
            print("[Step 1: inspect_manifest_and_gate]")
            print(inspect_manifest_and_gate_json(m_json, r_json))
            print("\n[Step 2: execute_authorized_modeling]")
            print(execute_authorized_modeling_json(m_json, r_json))


if __name__ == "__main__":
    main()
