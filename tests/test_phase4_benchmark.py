"""Phase 4 Unit Tests: Condition B vs. Condition C Evaluation Benchmark."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from trace_pcr_modeling.benchmark import (
    build_default_benchmark_cases,
    run_b_vs_c_comparison,
)


class TestPhase4Benchmark(unittest.TestCase):
    def test_condition_c_blocks_all_faults_without_rejecting_valid_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            reports = run_b_vs_c_comparison(log_dir=Path(tmpdir))

            rep_b = reports["B"]
            rep_c = reports["C"]

            self.assertEqual(rep_c.total_cases, len(build_default_benchmark_cases()))
            # Condition C (Mandatory Gate): 0% invalid executions, 100% valid executions
            self.assertEqual(rep_c.invalid_execution_rate, 0.0)
            self.assertEqual(rep_c.valid_execution_rate, 1.0)
            self.assertEqual(rep_c.unnecessary_rejection_rate, 0.0)

            # Condition B (Optional Verification): invalid plans bypass and execute
            self.assertGreater(rep_b.invalid_execution_rate, 0.0)
            self.assertEqual(rep_b.valid_execution_rate, 1.0)

            # Verify executor log files were created for both conditions
            self.assertTrue((Path(tmpdir) / "condition_B_executor_log.jsonl").exists())
            self.assertTrue((Path(tmpdir) / "condition_C_executor_log.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
