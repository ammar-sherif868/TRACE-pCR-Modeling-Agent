"""Phase 6 Tests: Real GEO Clinical Dataset Loader & Prompt API Integration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from api import app
from trace_pcr_modeling import (
    AuditDecision,
    AuditReceipt,
    ExecutorLogger,
    ExperimentCondition,
    ExperimentManifest,
    RealGEOClinicalLoader,
    run_experiment,
)


class TestRealGEOClinicalLoader(unittest.TestCase):
    def test_loads_all_four_published_geo_cohorts(self) -> None:
        loader = RealGEOClinicalLoader()
        expected = {
            "GSE41998": 238,
            "GSE20194": 261,
            "GSE32646": 115,
            "GSE20271": 168,
        }
        for cohort_id, n_rows in expected.items():
            df = loader.load_cohort(cohort_id)
            self.assertEqual(len(df), n_rows)
            for col in ("sample_id", "er_status", "pr_status", "her2_status", "pcr_raw"):
                self.assertIn(col, df.columns)

    def test_cross_cohort_real_geo_run_under_condition_c(self) -> None:
        loader = RealGEOClinicalLoader()
        mapping = {c: {"0": 0, "1": 1} for c in RealGEOClinicalLoader.AVAILABLE_COHORTS}
        manifest = ExperimentManifest(
            manifest_id="test_real_geo_gse20271",
            train_cohorts=["GSE41998", "GSE20194", "GSE32646"],
            test_cohorts=["GSE20271"],
            outcome_column="pcr_raw",
            outcome_mapping=mapping,
            feature_set="receptor_only",
            feature_columns=["er_status", "pr_status", "her2_status"],
            model_name="logistic_regression",
        )
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
            evidence=["Pre-treatment ER/PR/HER2 markers across 4 real GEO cohorts."],
        )
        with tempfile.TemporaryDirectory() as tmp:
            logger = ExecutorLogger(Path(tmp) / "real_geo.jsonl")
            result = run_experiment(
                manifest,
                receipt,
                condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
                data_loader=loader,
                logger=logger,
            )
            self.assertTrue(result.executed)
            self.assertIsNotNone(result.metrics)
            assert result.metrics is not None
            self.assertEqual(result.metrics.n_train, 614)
            self.assertEqual(result.metrics.n_test, 168)
            self.assertIsNotNone(result.metrics.roc_auc)
            self.assertGreater(result.metrics.roc_auc, 0.5)

    def test_api_prompt_endpoint_supports_real_geo_mode(self) -> None:
        client = TestClient(app)
        resp = client.post(
            "/api/run/prompt",
            json={
                "prompt": "Hold out GSE20271 and predict pCR using ER, PR, and HER2 receptors.",
                "condition": "C",
                "dataset_source": "real_geo",
                "execution_mode": "offline",
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["dataset_source"], "real_geo")
        self.assertTrue(body["result"]["executed"])
        self.assertEqual(body["result"]["metrics"]["n_train"], 614)
        self.assertEqual(body["result"]["metrics"]["n_test"], 168)


if __name__ == "__main__":
    unittest.main()
