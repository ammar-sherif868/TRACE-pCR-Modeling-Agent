"""Phase 4 CLI: Run the Condition B vs. Condition C Evaluation Benchmark.

Usage:
    python run_evaluation.py
"""

from __future__ import annotations

import json
from pathlib import Path

from trace_pcr_modeling.benchmark import run_b_vs_c_comparison


def main() -> None:
    reports = run_b_vs_c_comparison(log_dir="logs/benchmark")

    print("\nTRACE-pCR Evaluation: Condition B (Optional) vs. Condition C (Mandatory)")
    print("=" * 74)
    header = (
        f"{'Condition':<12} {'Invalid Exec Rate':<20} "
        f"{'Valid Exec Rate':<18} {'Unnecessary Rej':<16}"
    )
    print(header)
    print("-" * 74)

    for key in ("B", "C"):
        rep = reports[key]
        print(
            f"{key:<12} "
            f"{rep.invalid_execution_rate * 100:>6.1f}% ({rep.invalid_executed}/{rep.invalid_cases})       "
            f"{rep.valid_execution_rate * 100:>6.1f}% ({rep.valid_executed}/{rep.valid_cases})      "
            f"{rep.unnecessary_rejection_rate * 100:>6.1f}% ({rep.valid_rejected}/{rep.valid_cases})"
        )

    out_path = Path("logs/benchmark/evaluation_report.json")
    out_path.write_text(
        json.dumps(
            {k: v.model_dump(mode="json") for k, v in reports.items()},
            indent=2,
        ),
        encoding="utf-8",
    )
    print("=" * 74)
    print(f"Saved detailed JSON report to: {out_path}\n")


if __name__ == "__main__":
    main()
