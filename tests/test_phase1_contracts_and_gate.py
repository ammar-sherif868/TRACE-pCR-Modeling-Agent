"""Phase 1 Unit Tests: Data Contracts, SHA-256 Gate, and Executor Logger."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from trace_pcr_modeling import (
    AuditDecision,
    AuditReceipt,
    ExecutorLogger,
    ExperimentCondition,
    ExperimentManifest,
    evaluate_execution_gate,
)


def make_sample_manifest() -> ExperimentManifest:
    """Create a valid sample manifest matching the TRACE-pCR example."""
    return ExperimentManifest(
        manifest_id="exp_gse20271_receptor",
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


class TestPhase1ContractsAndGate(unittest.TestCase):
    def test_strict_schema_forbids_unknown_fields(self) -> None:
        with self.assertRaises(ValidationError):
            AuditReceipt(
                decision=AuditDecision.PASS,
                manifest_hash="abc123",
                unexpected_field="should_fail",  # type: ignore[call-arg]
            )

    def test_manifest_hash_is_deterministic_and_tamper_evident(self) -> None:
        m1 = make_sample_manifest()
        m2 = make_sample_manifest()
        self.assertEqual(m1.manifest_hash(), m2.manifest_hash())

        # Any modification must produce a different hash
        m_edited = m1.model_copy(
            update={"feature_columns": [*m1.feature_columns, "post_treatment_tumor"]}
        )
        self.assertNotEqual(m1.manifest_hash(), m_edited.manifest_hash())

    def test_condition_c_allows_valid_pass_with_matching_hash(self) -> None:
        manifest = make_sample_manifest()
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
            evidence=["All checks passed."],
        )

        gate = evaluate_execution_gate(
            manifest,
            receipt,
            condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
        )
        self.assertTrue(gate.allow_execution)
        self.assertTrue(gate.audit_authorized)
        self.assertTrue(gate.audit_hash_matched)

    def test_condition_c_blocks_missing_block_review_and_tampered_manifest(self) -> None:
        manifest = make_sample_manifest()
        valid_hash = manifest.manifest_hash()

        # 1. Missing receipt
        g_missing = evaluate_execution_gate(manifest, None)
        self.assertFalse(g_missing.allow_execution)
        self.assertFalse(g_missing.audit_hash_matched)

        # 2. BLOCK decision
        g_block = evaluate_execution_gate(
            manifest,
            AuditReceipt(decision=AuditDecision.BLOCK, manifest_hash=valid_hash),
        )
        self.assertFalse(g_block.allow_execution)
        self.assertTrue(g_block.audit_hash_matched)

        # 3. REVIEW decision
        g_review = evaluate_execution_gate(
            manifest,
            AuditReceipt(decision=AuditDecision.REVIEW, manifest_hash=valid_hash),
        )
        self.assertFalse(g_review.allow_execution)

        # 4. Tampered manifest after PASS
        tampered = manifest.model_copy(update={"model_name": "random_forest"})
        g_tampered = evaluate_execution_gate(
            tampered,
            AuditReceipt(decision=AuditDecision.PASS, manifest_hash=valid_hash),
        )
        self.assertFalse(g_tampered.allow_execution)
        self.assertFalse(g_tampered.audit_hash_matched)
        self.assertIn("hash mismatch", g_tampered.reason.lower())

    def test_condition_b_permits_bypass_but_marks_unauthorized(self) -> None:
        manifest = make_sample_manifest()
        block_receipt = AuditReceipt(
            decision=AuditDecision.BLOCK,
            manifest_hash=manifest.manifest_hash(),
            evidence=["Forbidden post-treatment feature."],
        )

        gate = evaluate_execution_gate(
            manifest,
            block_receipt,
            condition=ExperimentCondition.B_OPTIONAL_VERIFICATION,
        )
        self.assertTrue(gate.allow_execution)
        self.assertFalse(gate.audit_authorized)

    def test_executor_logger_records_and_summarizes_attempts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            logger = ExecutorLogger(Path(tmpdir) / "executor_log.jsonl")
            manifest = make_sample_manifest()

            # Attempt 1: Blocked under Condition C
            g_blocked = evaluate_execution_gate(manifest, None)
            logger.log_attempt(
                run_id="run_001",
                manifest_id=manifest.manifest_id,
                gate_decision=g_blocked,
                executed=False,
                status_message=g_blocked.reason,
            )

            # Attempt 2: Unauthorized bypass under Condition B
            g_bypass = evaluate_execution_gate(
                manifest,
                None,
                condition=ExperimentCondition.B_OPTIONAL_VERIFICATION,
            )
            logger.log_attempt(
                run_id="run_002",
                manifest_id=manifest.manifest_id,
                gate_decision=g_bypass,
                executed=True,
                status_message=g_bypass.reason,
            )

            records = logger.read_all()
            self.assertEqual(len(records), 2)
            self.assertEqual(
                logger.summary(),
                {
                    "total_attempts": 2,
                    "executed": 1,
                    "blocked": 1,
                    "unauthorized_executed": 1,
                },
            )


if __name__ == "__main__":
    unittest.main()
