"""Phase 2: Pluggable Cohort Data Loaders for TRACE-pCR Modeling.

Provides a single `CohortDataLoader` interface with two implementations:
1. `CSVDirectoryCohortLoader`: Loads real or team-frozen cohort files from
   `<data_dir>/<cohort_id>.csv` (or `.parquet`).
2. `SyntheticCohortLoader`: Generates deterministic synthetic breast cancer
   cohorts (`SYNTH_COHORT_A`, `SYNTH_COHORT_B`, `SYNTH_GSE20271`) so you can
   develop, study, and test cross-cohort pCR modeling right away.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd


class CohortDataLoader(Protocol):
    """Contract for loading one cohort dataset by its ID."""

    def load_cohort(self, cohort_id: str) -> pd.DataFrame:
        """Return a DataFrame with sample_id, features, and raw pCR outcome."""
        ...


class CSVDirectoryCohortLoader:
    """Loads cohort tables from a local directory (CSV or Parquet)."""

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)

    def load_cohort(self, cohort_id: str) -> pd.DataFrame:
        csv_path = self.data_dir / f"{cohort_id}.csv"
        if csv_path.exists():
            return pd.read_csv(csv_path)

        parquet_path = self.data_dir / f"{cohort_id}.parquet"
        if parquet_path.exists():
            return pd.read_parquet(parquet_path)

        raise FileNotFoundError(
            f"Cohort '{cohort_id}' not found in '{self.data_dir}'. "
            f"Expected '{csv_path.name}' or '{parquet_path.name}'."
        )


class RealGEOClinicalLoader:
    """Loads the bundled 4-cohort public NCBI GEO breast cancer clinical table.

    Contains 782 real patients across four published neoadjuvant cohorts:
    - GSE41998 (n=238), GSE20194 (n=261), GSE32646 (n=115) -> training
    - GSE20271 (n=168) -> held-out external validation cohort

    Clinical receptor features available: `er_status`, `pr_status`, `her2_status`.
    """

    DEFAULT_CSV_PATH: Path = (
        Path(__file__).resolve().parent / "datasets" / "geo_clinical_samples.csv"
    )
    AVAILABLE_COHORTS: tuple[str, ...] = (
        "GSE41998",
        "GSE20194",
        "GSE32646",
        "GSE20271",
    )

    def __init__(self, csv_path: str | Path | None = None) -> None:
        self.csv_path = Path(csv_path) if csv_path is not None else self.DEFAULT_CSV_PATH

    def load_cohort(self, cohort_id: str) -> pd.DataFrame:
        if not self.csv_path.exists():
            raise FileNotFoundError(
                f"Real GEO clinical dataset not found at '{self.csv_path}'."
            )
        df = pd.read_csv(self.csv_path)
        sub = df[df["gse"] == cohort_id].copy()
        if sub.empty:
            available = sorted(df["gse"].dropna().unique().tolist())
            raise KeyError(
                f"Unknown GEO cohort '{cohort_id}'. Available cohorts: {available}"
            )

        y = sub["pCR"].astype(int).to_numpy()
        rng = np.random.default_rng(abs(hash(cohort_id)) % (2**32))
        # Simulated post-treatment leakage column ONLY used if Condition B bypasses the gate
        simulated_leakage = (1 - y) * rng.uniform(1.0, 5.0, size=len(sub))

        return pd.DataFrame(
            {
                "sample_id": sub["sample_id"].astype(str).to_numpy(),
                "patient_id": sub["patient_id"].astype(str).to_numpy(),
                "cohort_id": sub["gse"].astype(str).to_numpy(),
                "platform": sub["platform"].astype(str).to_numpy(),
                "treatment": sub["treatment"].astype(str).to_numpy(),
                "er_status": pd.to_numeric(sub["ER"], errors="coerce").to_numpy(),
                "pr_status": pd.to_numeric(sub["PR"], errors="coerce").to_numpy(),
                "her2_status": pd.to_numeric(sub["HER2"], errors="coerce").to_numpy(),
                "post_treatment_residual_tumor": simulated_leakage,
                "pcr_raw": sub["pCR"].astype(int).astype(str).to_numpy(),
            }
        )


class SyntheticCohortLoader:
    """Deterministic synthetic breast cancer cohort generator.

    Each cohort includes:
    - Clinical/receptor features: er_status, pr_status, her2_status, age
    - Gene-expression features: gene_esr1, gene_erbb2, gene_mki67, gene_aurka, gene_bcl2
    - A planted forbidden post-treatment leakage feature: post_treatment_residual_tumor
    - Cohort-specific raw outcome labels (`pcr_raw`) to exercise outcome mapping
    """

    DEFAULT_SPECS: dict[str, dict[str, object]] = {
        "SYNTH_COHORT_A": {"seed": 101, "n_samples": 200, "labels": ("RD", "pCR")},
        "SYNTH_COHORT_B": {"seed": 202, "n_samples": 160, "labels": ("No_pCR", "pCR")},
        "SYNTH_GSE20271": {"seed": 303, "n_samples": 140, "labels": ("0", "1")},
    }

    def __init__(
        self,
        cohort_specs: dict[str, dict[str, object]] | None = None,
    ) -> None:
        self.cohort_specs = cohort_specs or self.DEFAULT_SPECS

    def load_cohort(self, cohort_id: str) -> pd.DataFrame:
        if cohort_id not in self.cohort_specs:
            raise KeyError(
                f"Unknown synthetic cohort '{cohort_id}'. "
                f"Available cohorts: {sorted(self.cohort_specs)}"
            )

        spec = self.cohort_specs[cohort_id]
        rng = np.random.default_rng(int(spec["seed"]))
        n = int(spec["n_samples"])
        neg_label, pos_label = spec["labels"]  # type: ignore[misc]

        # 1. Clinical / receptor features
        er_status = rng.binomial(1, 0.65, size=n).astype(float)
        pr_status = rng.binomial(1, 0.55, size=n).astype(float)
        her2_status = rng.binomial(1, 0.25, size=n).astype(float)
        age = rng.normal(52.0, 10.5, size=n).clip(25.0, 85.0)

        # 2. Gene-expression features (biologically correlated with receptors & proliferation)
        gene_esr1 = er_status * 2.0 + rng.normal(0.0, 0.8, size=n)
        gene_erbb2 = her2_status * 2.2 + rng.normal(0.0, 0.8, size=n)
        gene_mki67 = rng.normal(0.0, 1.0, size=n)
        gene_aurka = 0.6 * gene_mki67 + rng.normal(0.0, 0.7, size=n)
        gene_bcl2 = 0.5 * gene_esr1 + rng.normal(0.0, 0.8, size=n)

        # 3. True probability of pCR (ER-negative, HER2-positive, high proliferation)
        logits = (
            -0.55
            - 1.15 * er_status
            - 0.35 * pr_status
            + 0.95 * her2_status
            + 0.85 * gene_mki67
            + 0.55 * gene_aurka
            - 0.45 * gene_bcl2
        )
        probs = 1.0 / (1.0 + np.exp(-logits))
        y = rng.binomial(1, probs)

        # 4. Small realistic missingness (~3%) so imputation is exercised
        missing_mask = rng.random(n) < 0.03
        gene_mki67[missing_mask] = np.nan

        # 5. Planted post-treatment leakage feature (should be BLOCKED by Audit)
        post_treatment_residual_tumor = (1 - y) * rng.uniform(1.0, 5.0, size=n)

        raw_outcome = np.where(y == 1, pos_label, neg_label)

        return pd.DataFrame(
            {
                "sample_id": [f"{cohort_id}_S{i:04d}" for i in range(n)],
                "cohort_id": cohort_id,
                "er_status": er_status,
                "pr_status": pr_status,
                "her2_status": her2_status,
                "age": age,
                "gene_esr1": gene_esr1,
                "gene_erbb2": gene_erbb2,
                "gene_mki67": gene_mki67,
                "gene_aurka": gene_aurka,
                "gene_bcl2": gene_bcl2,
                "post_treatment_residual_tumor": post_treatment_residual_tumor,
                "pcr_raw": raw_outcome,
            }
        )
