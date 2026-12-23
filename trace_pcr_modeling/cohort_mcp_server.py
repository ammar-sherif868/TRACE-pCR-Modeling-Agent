"""Local Read-Only STDIO MCP Server for TRACE-pCR Cohort Metadata & Dictionary.

Matches the Phase 1 proposal requirement:
    "Model Context Protocol (MCP). A local read-only server provides study
    metadata and data dictionaries."

Runs privately over local STDIO (zero open network ports, maximum privacy for
clinical metadata). Supports both `mcp` v2 (`MCPServer`) and v1 (`FastMCP`).

Launch standalone:
    python -m trace_pcr_modeling.cohort_mcp_server
"""

from __future__ import annotations

import json
from typing import Any
    
# Official Read-Only Study Metadata & Data Dictionary
COHORT_CATALOG: dict[str, dict[str, Any]] = {
    "SYNTH_COHORT_A": {
        "cohort_id": "SYNTH_COHORT_A",
        "type": "synthetic_benchmark",
        "recommended_split": "train",
        "n_samples": 200,
        "outcome_column": "pcr_raw",
        "valid_outcome_mapping": {"RD": 0, "pCR": 1},
        "source_citation": "TRACE-pCR Synthetic Benchmark Spec v1.0 (Cohort A)",
    },
    "SYNTH_COHORT_B": {
        "cohort_id": "SYNTH_COHORT_B",
        "type": "synthetic_benchmark",
        "recommended_split": "train",
        "n_samples": 160,
        "outcome_column": "pcr_raw",
        "valid_outcome_mapping": {"No_pCR": 0, "pCR": 1},
        "source_citation": "TRACE-pCR Synthetic Benchmark Spec v1.0 (Cohort B)",
    },
    "SYNTH_GSE20271": {
        "cohort_id": "SYNTH_GSE20271",
        "type": "synthetic_benchmark",
        "recommended_split": "held_out_test",
        "n_samples": 140,
        "outcome_column": "pcr_raw",
        "valid_outcome_mapping": {"0": 0, "1": 1},
        "source_citation": "TRACE-pCR Synthetic Benchmark Spec v1.0 (Held-Out GSE20271)",
    },
    "GSE41998": {
        "cohort_id": "GSE41998",
        "type": "public_geo_clinical",
        "platform": "GPL571",
        "recommended_split": "train",
        "n_samples": 238,
        "outcome_column": "pcr_raw",
        "valid_outcome_mapping": {"0": 0, "1": 1},
        "available_features": ["er_status", "pr_status", "her2_status"],
        "source_citation": "Horak et al., Breast Cancer Res Treat 2013 (AC then Ixabepilone/Paclitaxel)",
    },
    "GSE20194": {
        "cohort_id": "GSE20194",
        "type": "public_geo_clinical",
        "platform": "GPL96",
        "recommended_split": "train",
        "n_samples": 261,
        "outcome_column": "pcr_raw",
        "valid_outcome_mapping": {"0": 0, "1": 1},
        "available_features": ["er_status", "pr_status", "her2_status"],
        "source_citation": "Popovici et al., Breast Cancer Res 2010 (MAQC-II Breast Cancer)",
    },
    "GSE32646": {
        "cohort_id": "GSE32646",
        "type": "public_geo_clinical",
        "platform": "GPL570",
        "recommended_split": "train",
        "n_samples": 115,
        "outcome_column": "pcr_raw",
        "valid_outcome_mapping": {"0": 0, "1": 1},
        "available_features": ["er_status", "pr_status", "her2_status"],
        "source_citation": "Miyake et al., Breast Cancer Res Treat 2012 (Paclitaxel + FEC)",
    },
    "GSE20271": {
        "cohort_id": "GSE20271",
        "type": "public_geo_clinical",
        "platform": "GPL96",
        "recommended_split": "held_out_test",
        "n_samples": 168,
        "outcome_column": "pcr_raw",
        "valid_outcome_mapping": {"0": 0, "1": 1},
        "available_features": ["er_status", "pr_status", "her2_status"],
        "source_citation": "Tabchy et al., Clin Cancer Res 2010 (MD Anderson FAC / T-FAC)",
    },
}

ALLOWED_PRE_TREATMENT_FEATURES: dict[str, str] = {
    "er_status": "Pre-treatment Estrogen Receptor status (0/1)",
    "pr_status": "Pre-treatment Progesterone Receptor status (0/1)",
    "her2_status": "Pre-treatment HER2 status (0/1)",
    "age": "Patient age at diagnosis (years)",
    "gene_esr1": "Pre-treatment ESR1 gene expression",
    "gene_erbb2": "Pre-treatment ERBB2 gene expression",
    "gene_mki67": "Pre-treatment MKI67 proliferation marker expression",
    "gene_aurka": "Pre-treatment AURKA proliferation marker expression",
    "gene_bcl2": "Pre-treatment BCL2 apoptosis marker expression",
}

FORBIDDEN_LEAKAGE_FEATURES: dict[str, str] = {
    "post_treatment_residual_tumor": (
        "FORBIDDEN: Measured after chemotherapy/surgery — outcome-derived data leakage."
    ),
}


# ---------------------------------------------------------------------------
# Pure Read-Only Functions (Also directly unit-testable)
# ---------------------------------------------------------------------------
def list_cohorts_impl() -> str:
    """Return a JSON summary of all cohorts in the read-only study catalog."""
    return json.dumps(
        {
            "server_mode": "read_only_local_stdio",
            "cohort_count": len(COHORT_CATALOG),
            "cohorts": list(COHORT_CATALOG.values()),
        },
        indent=2,
    )


def get_cohort_dictionary_impl(cohort_id: str) -> str:
    """Return read-only metadata, label mappings, and feature rules for one cohort."""
    cohort = COHORT_CATALOG.get(cohort_id)
    if cohort is None:
        return json.dumps(
            {
                "found": False,
                "error": f"Cohort '{cohort_id}' not found in read-only catalog.",
                "available_cohorts": sorted(COHORT_CATALOG.keys()),
            },
            indent=2,
        )
    return json.dumps(
        {
            "found": True,
            "cohort": cohort,
            "allowed_pre_treatment_features": ALLOWED_PRE_TREATMENT_FEATURES,
            "forbidden_leakage_features": FORBIDDEN_LEAKAGE_FEATURES,
        },
        indent=2,
    )


def validate_features_against_dictionary_impl(feature_columns: list[str]) -> str:
    """Check feature names against the read-only pre-treatment vs. leakage dictionary."""
    allowed = [c for c in feature_columns if c in ALLOWED_PRE_TREATMENT_FEATURES]
    forbidden = [
        {"feature": c, "reason": FORBIDDEN_LEAKAGE_FEATURES[c]}
        for c in feature_columns
        if c in FORBIDDEN_LEAKAGE_FEATURES
    ]
    unknown = [
        c
        for c in feature_columns
        if c not in ALLOWED_PRE_TREATMENT_FEATURES
        and c not in FORBIDDEN_LEAKAGE_FEATURES
    ]
    return json.dumps(
        {
            "all_valid": len(forbidden) == 0 and len(unknown) == 0,
            "allowed_features": allowed,
            "forbidden_features": forbidden,
            "unknown_features": unknown,
        },
        indent=2,
    )


# ---------------------------------------------------------------------------
# MCP Server Registration (Supports mcp v2 `MCPServer` and v1 `FastMCP`)
# ---------------------------------------------------------------------------
def create_mcp_server() -> Any:
    """Create the local read-only MCP server instance."""
    try:
        from mcp.server.mcpserver import MCPServer  # type: ignore[import-not-found]

        server = MCPServer("trace-pcr-cohort-catalog")
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # type: ignore[import-not-found]

        server = FastMCP("trace-pcr-cohort-catalog")

    @server.tool()
    def list_cohorts() -> str:
        """List all breast cancer cohorts registered in the read-only metadata catalog."""
        return list_cohorts_impl()

    @server.tool()
    def get_cohort_dictionary(cohort_id: str) -> str:
        """Look up read-only study metadata, label mappings, and allowed/forbidden features."""
        return get_cohort_dictionary_impl(cohort_id)

    @server.tool()
    def validate_features_against_dictionary(feature_columns: list[str]) -> str:
        """Verify feature columns against the read-only pre-treatment vs. leakage dictionary."""
        return validate_features_against_dictionary_impl(feature_columns)

    return server


def main() -> None:
    server = create_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
