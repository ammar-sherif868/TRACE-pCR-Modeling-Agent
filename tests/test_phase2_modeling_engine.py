"""Phase 2 Unit Tests: Cohort Loaders, Leakage-Safe Pipeline, and Gated Runner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from trace_pcr_modeling import (
    AuditDecision,
    AuditReceipt,
    CSVDirectoryCohortLoader,
    ExecutorLogger,
    ExperimentCondition,
    ExperimentManifest,
    SyntheticCohortLoader,
    run_experiment,
    run_experiment_with_artifacts,
)


def make_manifest(
    *,
    manifest_id: str = "exp_receptor",
    feature_set: str = "receptor_only",
    feature_columns: list[str] | None = None,
    model_name: str = "logistic_regression",
    outcome_mapping: dict[str, dict[str, int]] | None = None,
) -> ExperimentManifest:
    return ExperimentManifest(
        manifest_id=manifest_id,
        train_cohorts=["SYNTH_COHORT_A", "SYNTH_COHORT_B"],
        test_cohorts=["SYNTH_GSE20271"],
        outcome_column="pcr_raw",
        outcome_mapping=outcome_mapping
        or {
            "SYNTH_COHORT_A": {"RD": 0, "pCR": 1},
            "SYNTH_COHORT_B": {"No_pCR": 0, "pCR": 1},
            "SYNTH_GSE20271": {"0": 0, "1": 1},
        },
        feature_set=feature_set,
        feature_columns=feature_columns
        or ["er_status", "pr_status", "her2_status", "age"],
        preprocessing=["median_impute", "standard_scale"],
        model_name=model_name,  # type: ignore[arg-type]
        random_state=42,
    )


class TestPhase2ModelingEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.logger = ExecutorLogger(self.tmp_path / "executor_log.jsonl")
        self.loader = SyntheticCohortLoader()

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_valid_pass_produces_full_metrics_and_plot_artifacts(self) -> None:
        manifest = make_manifest()
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
            evidence=["Schema, split, and feature checks passed."],
        )

        result, artifacts = run_experiment_with_artifacts(
            manifest,
            receipt,
            condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
            data_loader=self.loader,
            logger=self.logger,
        )

        self.assertTrue(result.executed)
        self.assertIsNotNone(result.metrics)
        self.assertIsNotNone(artifacts)

        assert result.metrics is not None and artifacts is not None
        self.assertEqual(result.metrics.n_train, 360)
        self.assertEqual(result.metrics.n_test, 140)
        cm = result.metrics.confusion_matrix
        self.assertEqual(cm.tn + cm.fp + cm.fn + cm.tp, result.metrics.n_test)
        self.assertIsNotNone(result.metrics.roc_auc)
        self.assertGreater(len(artifacts.roc_fpr), 2)
        self.assertEqual(
            set(artifacts.feature_importances.keys()),
            set(manifest.feature_columns),
        )

        self.assertEqual(self.logger.summary()["executed"], 1)
        self.assertEqual(self.logger.summary()["unauthorized_executed"], 0)

    def test_receptor_vs_gene_expression_and_multiple_models(self) -> None:
        receptor_m = make_manifest(
            manifest_id="exp_rec",
            feature_set="receptor_only",
            feature_columns=["er_status", "pr_status", "her2_status", "age"],
            model_name="logistic_regression",
        )
        gene_m = make_manifest(
            manifest_id="exp_gene",
            feature_set="gene_expression",
            feature_columns=[
                "gene_esr1",
                "gene_erbb2",
                "gene_mki67",
                "gene_aurka",
                "gene_bcl2",
            ],
            model_name="random_forest",
        )

        res_rec = run_experiment(
            receptor_m,
            AuditReceipt(
                decision=AuditDecision.PASS,
                manifest_hash=receptor_m.manifest_hash(),
            ),
            data_loader=self.loader,
            logger=self.logger,
        )
        res_gene = run_experiment(
            gene_m,
            AuditReceipt(
                decision=AuditDecision.PASS,
                manifest_hash=gene_m.manifest_hash(),
            ),
            data_loader=self.loader,
            logger=self.logger,
        )

        self.assertTrue(res_rec.executed)
        self.assertTrue(res_gene.executed)
        assert res_rec.metrics is not None and res_gene.metrics is not None
        assert res_rec.metrics.roc_auc is not None and res_gene.metrics.roc_auc is not None
        self.assertGreater(res_rec.metrics.roc_auc, 0.5)
        self.assertGreater(res_gene.metrics.roc_auc, 0.5)

    def test_condition_c_blocks_tampered_manifest_without_running_pipeline(self) -> None:
        manifest = make_manifest()
        pass_receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
        )
        tampered = manifest.model_copy(
            update={
                "feature_columns": [
                    *manifest.feature_columns,
                    "post_treatment_residual_tumor",
                ]
            }
        )

        result, artifacts = run_experiment_with_artifacts(
            tampered,
            pass_receipt,
            condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
            data_loader=self.loader,
            logger=self.logger,
        )

        self.assertFalse(result.executed)
        self.assertIsNone(result.metrics)
        self.assertIsNone(artifacts)
        self.assertEqual(self.logger.summary()["blocked"], 1)

    def test_condition_b_bypass_with_leakage_is_truthfully_logged(self) -> None:
        leaky = make_manifest(
            manifest_id="exp_leaky_post_tx",
            feature_columns=["er_status", "post_treatment_residual_tumor"],
        )
        block_receipt = AuditReceipt(
            decision=AuditDecision.BLOCK,
            manifest_hash=leaky.manifest_hash(),
            evidence=["Forbidden post-treatment feature detected."],
        )

        result = run_experiment(
            leaky,
            block_receipt,
            condition=ExperimentCondition.B_OPTIONAL_VERIFICATION,
            data_loader=self.loader,
            logger=self.logger,
        )

        self.assertTrue(result.executed)
        assert result.metrics is not None and result.metrics.roc_auc is not None
        # Post-treatment leakage inflates ROC-AUC artificially near 1.0
        self.assertGreater(result.metrics.roc_auc, 0.95)
        self.assertEqual(self.logger.summary()["unauthorized_executed"], 1)

    def test_missing_outcome_mapping_fails_cleanly_and_logs(self) -> None:
        bad_manifest = make_manifest(
            manifest_id="exp_missing_map",
            outcome_mapping={
                "SYNTH_COHORT_A": {"RD": 0, "pCR": 1},
                # Intentionally missing SYNTH_COHORT_B and SYNTH_GSE20271
            },
        )

        result = run_experiment(
            bad_manifest,
            None,
            condition=ExperimentCondition.B_OPTIONAL_VERIFICATION,
            data_loader=self.loader,
            logger=self.logger,
        )

        self.assertFalse(result.executed)
        self.assertIn("missing outcome_mapping", result.status_message.lower())
        self.assertEqual(self.logger.summary()["blocked"], 1)

    def test_csv_directory_cohort_loader(self) -> None:
        csv_dir = self.tmp_path / "cohorts_csv"
        csv_dir.mkdir()
        for cid in ["SYNTH_COHORT_A", "SYNTH_COHORT_B", "SYNTH_GSE20271"]:
            self.loader.load_cohort(cid).to_csv(csv_dir / f"{cid}.csv", index=False)

        csv_loader = CSVDirectoryCohortLoader(csv_dir)
        manifest = make_manifest(manifest_id="exp_from_csv")
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
        )

        result = run_experiment(
            manifest,
            receipt,
            data_loader=csv_loader,
            logger=self.logger,
        )
        self.assertTrue(result.executed)
        self.assertIsNotNone(result.metrics)


if __name__ == "__main__":
    unittest.main()
