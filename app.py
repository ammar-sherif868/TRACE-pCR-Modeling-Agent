"""TRACE-pCR — Audit-Gated Modeling Agent (Clinical Precision Console).

A bespoke Streamlit interface featuring:
- A CSS-variable design system (Plus Jakarta Sans + JetBrains Mono, Dark & Light modes)
- A 6-node live visual Audit Gate pipeline (Manifest → SHA-256 → Receipt → Gate → Model → Log)
- A clean 2-row top Experiment Builder (no cramped sidebar, zero label truncation)
- Custom KPI cards with plain-English explanations, restyled Plotly charts, Condition B vs. C
  hero benchmark, and a visual Executor Log timeline.

Zero changes to `trace_pcr_modeling/` (ML pipeline, SHA-256 gate, executor log, schemas).
Run with:
    streamlit run app.py
"""

from __future__ import annotations

import html
import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from trace_pcr_modeling import (
    AuditDecision,
    AuditReceipt,
    CSVDirectoryCohortLoader,
    ExecutorLogger,
    ExperimentCondition,
    ExperimentManifest,
    ModelingResult,
    PipelineArtifacts,
    SyntheticCohortLoader,
    evaluate_execution_gate,
    run_experiment_with_artifacts,
    run_modeling_agent_sync,
)
from trace_pcr_modeling.benchmark import (
    ConditionReport,
    run_b_vs_c_comparison,
)

# ---------------------------------------------------------------------------
# Page Setup & Domain Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="TRACE-pCR · Audit-Gated Modeling Console",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Bridge Streamlit Cloud Secrets into environment variables for Live Gemini Agent
try:
    if "GEMINI_API_KEY" in st.secrets and not os.getenv("GEMINI_API_KEY"):
        os.environ["GEMINI_API_KEY"] = str(st.secrets["GEMINI_API_KEY"])
except Exception:
    pass

UI_LOG_PATH = Path("logs/ui_executor_log.jsonl")

EMERALD = "#059669"
EMERALD_BRIGHT = "#10B981"
EMERALD_SOFT = "rgba(16, 185, 129, 0.16)"
CRIMSON = "#DC2626"
AMBER = "#D97706"
SLATE_MUTED = "#64748B"

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

BASE_OUTCOME_MAPPING: dict[str, dict[str, int]] = {
    "SYNTH_COHORT_A": {"RD": 0, "pCR": 1},
    "SYNTH_COHORT_B": {"No_pCR": 0, "pCR": 1},
    "SYNTH_GSE20271": {"0": 0, "1": 1},
}

MODEL_LABELS: dict[str, str] = {
    "Logistic Regression": "logistic_regression",
    "Random Forest": "random_forest",
    "Gradient Boosting": "gradient_boosting",
}

PRESET_OPTIONS: list[str] = [
    "PASS · Combined Panel",
    "PASS · Gene Expression",
    "PASS · Receptor-Only",
    "BLOCK · Post-Tx Leakage",
    "TAMPER · Edited After PASS",
    "REVIEW · Missing Evidence",
    "NONE · No Audit Receipt",
]


def _minify_html(raw: str) -> str:
    """Strip leading indentation so CommonMark never renders HTML as a code block."""
    return "\n".join(line.strip() for line in raw.strip().splitlines() if line.strip())


# ---------------------------------------------------------------------------
# 1. Design System & Theme-Adaptive CSS (Dark + Light Switchable)
# ---------------------------------------------------------------------------
def inject_design_system(theme_mode: str) -> None:
    """Inject Google Fonts, CSS custom properties, and bespoke component styles."""
    is_light = theme_mode == "Light"

    bg = "#F8FAFC" if is_light else "#0B1120"
    surface = "#FFFFFF" if is_light else "#111827"
    surface_alt = "#F1F5F9" if is_light else "#182234"
    text_main = "#0F172A" if is_light else "#F1F5F9"
    text_muted = "#475569" if is_light else "#94A3B8"
    border = "rgba(15, 23, 42, 0.12)" if is_light else "rgba(148, 163, 184, 0.20)"
    border_strong = "rgba(15, 23, 42, 0.22)" if is_light else "rgba(148, 163, 184, 0.34)"
    shadow = "0 6px 20px rgba(15, 23, 42, 0.06)" if is_light else "0 10px 28px rgba(2, 6, 23, 0.35)"

    light_overrides = (
        """
        header[data-testid="stHeader"] {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
        }
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        .stCheckbox label p,
        .stRadio label p,
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p {
            color: #0F172A !important;
        }
        [data-baseweb="select"] > div,
        [data-baseweb="input"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-color: rgba(15, 23, 42, 0.22) !important;
        }
        [data-baseweb="select"] span,
        [data-baseweb="select"] svg {
            color: #0F172A !important;
            fill: #0F172A !important;
        }
        [data-testid="stSegmentedControl"] button,
        [data-baseweb="button-group"] button,
        button[data-testid="stBaseButton-segmented_control"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid rgba(15, 23, 42, 0.22) !important;
        }
        [data-testid="stSegmentedControl"] button[aria-pressed="true"],
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        button[data-testid="stBaseButton-segmented_controlActive"] {
            background-color: #059669 !important;
            color: #FFFFFF !important;
            border-color: #059669 !important;
        }
        [data-testid="stCheckbox"] span[role="checkbox"] {
            background-color: #FFFFFF !important;
            border-color: #94A3B8 !important;
        }
        .stButton > button:not([data-testid="stBaseButton-primary"]),
        .stDownloadButton > button,
        [data-testid="stPopover"] > div > button {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid rgba(15, 23, 42, 0.22) !important;
        }
        button[data-testid="stBaseButton-primary"] {
            background-color: #059669 !important;
            color: #FFFFFF !important;
            border-color: #059669 !important;
        }
        [data-testid="stCodeBlock"] pre {
            background-color: #F1F5F9 !important;
            color: #0F172A !important;
        }
        """
        if is_light
        else ""
    )

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {{
        --t-font-sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        --t-font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;

        --t-bg: {bg};
        --t-surface: {surface};
        --t-surface-alt: {surface_alt};
        --t-text: {text_main};
        --t-muted: {text_muted};
        --t-border: {border};
        --t-border-strong: {border_strong};

        --t-accent: #059669;
        --t-accent-bright: #10B981;
        --t-accent-soft: rgba(16, 185, 129, 0.13);
        --t-accent-border: rgba(16, 185, 129, 0.42);

        --t-danger: #DC2626;
        --t-danger-soft: rgba(220, 38, 38, 0.12);
        --t-danger-border: rgba(220, 38, 38, 0.42);

        --t-warn: #D97706;
        --t-warn-soft: rgba(217, 119, 6, 0.13);
        --t-warn-border: rgba(217, 119, 6, 0.44);

        --t-radius-sm: 8px;
        --t-radius-md: 12px;
        --t-radius-lg: 16px;
        --t-shadow: {shadow};
    }}

    .stApp {{
        background-color: var(--t-bg) !important;
        color: var(--t-text) !important;
    }}
    html, body, [class*="css"] {{
        font-family: var(--t-font-sans) !important;
        color: var(--t-text);
    }}
    code, pre, .mono {{
        font-family: var(--t-font-mono) !important;
    }}

    /* Wide, centered page container clear of Streamlit top bar */
    .block-container, [data-testid="stMainBlockContainer"] {{
        padding-top: 3.3rem !important;
        padding-bottom: 3rem !important;
        max-width: 1260px !important;
    }}

    [data-testid="collapsedControl"] {{
        display: none;
    }}

    /* Ensure native buttons never wrap mid-word */
    .stButton > button, .stDownloadButton > button {{
        white-space: nowrap !important;
        font-weight: 600 !important;
        border-radius: var(--t-radius-sm) !important;
    }}

    /* Sleek pill navigation tabs */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.45rem;
        background: var(--t-surface);
        padding: 0.35rem;
        border-radius: var(--t-radius-md);
        border: 1px solid var(--t-border);
        margin-bottom: 1.2rem;
    }}
    .stTabs [data-baseweb="tab"] {{
        height: 40px;
        border-radius: var(--t-radius-sm);
        padding: 0 1.15rem;
        font-weight: 600;
        font-size: 0.9rem;
        color: var(--t-muted) !important;
        border: none !important;
        background: transparent;
    }}
    .stTabs [aria-selected="true"] {{
        background: var(--t-accent) !important;
        color: #FFFFFF !important;
    }}
    .stTabs [data-baseweb="tab-highlight"] {{
        display: none;
    }}

    /* Brand Masthead */
    .masthead {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        padding: 1.25rem 1.5rem;
        border-radius: var(--t-radius-lg);
        border: 1px solid var(--t-border);
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, var(--t-surface) 70%);
        box-shadow: var(--t-shadow);
        margin-bottom: 1.15rem;
    }}
    .masthead-eyebrow {{
        font-family: var(--t-font-mono);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--t-accent-bright);
        margin-bottom: 0.25rem;
    }}
    .masthead-title {{
        font-size: 1.72rem;
        font-weight: 800;
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.18;
        color: var(--t-text);
    }}
    .masthead-sub {{
        font-size: 0.92rem;
        color: var(--t-muted);
        margin: 0.35rem 0 0 0;
        max-width: 720px;
    }}
    .chip-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }}
    .chip {{
        display: inline-flex;
        align-items: center;
        gap: 0.32rem;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        font-family: var(--t-font-mono);
        font-size: 0.73rem;
        font-weight: 600;
        white-space: nowrap;
        border: 1px solid var(--t-border-strong);
        background: var(--t-surface-alt);
        color: var(--t-text);
    }}
    .chip-accent {{
        background: #059669;
        border-color: #059669;
        color: #FFFFFF;
    }}

    /* 6-Node Visual Gate Pipeline */
    .pipeline-wrap {{
        padding: 1rem 1.15rem;
        border-radius: var(--t-radius-lg);
        border: 1px solid var(--t-border);
        background: var(--t-surface);
        box-shadow: var(--t-shadow);
        margin: 0.5rem 0 1.15rem 0;
    }}
    .pipeline-header {{
        font-family: var(--t-font-mono);
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--t-muted);
        margin-bottom: 0.75rem;
    }}
    .pipeline-grid {{
        display: grid;
        grid-template-columns: repeat(6, minmax(0, 1fr));
        gap: 0.55rem;
    }}
    .pipeline-grid-compact {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.55rem;
    }}
    @media (max-width: 1020px) {{
        .pipeline-grid {{
            grid-template-columns: repeat(3, minmax(0, 1fr));
        }}
    }}
    @media (max-width: 600px) {{
        .pipeline-grid, .pipeline-grid-compact {{
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
    }}
    .pipe-node {{
        padding: 0.7rem 0.75rem;
        border-radius: var(--t-radius-md);
        border: 1px solid var(--t-border);
        background: var(--t-surface-alt);
        min-width: 0;
    }}
    .pipe-node.passed {{
        border-color: var(--t-accent-border);
        background: var(--t-accent-soft);
    }}
    .pipe-node.blocked {{
        border-color: var(--t-danger-border);
        background: var(--t-danger-soft);
    }}
    .pipe-node.bypassed {{
        border-color: var(--t-warn-border);
        background: var(--t-warn-soft);
    }}
    .pipe-node.skipped {{
        border-style: dashed;
        opacity: 0.55;
    }}
    .pipe-step {{
        font-family: var(--t-font-mono);
        font-size: 0.67rem;
        font-weight: 700;
        color: var(--t-muted);
    }}
    .pipe-title {{
        font-size: 0.85rem;
        font-weight: 700;
        margin: 0.15rem 0 0.25rem 0;
        color: var(--t-text);
    }}
    .pipe-status {{
        font-family: var(--t-font-mono);
        font-size: 0.72rem;
        font-weight: 700;
        white-space: nowrap;
    }}
    .pipe-node.passed .pipe-status {{ color: #059669; }}
    .pipe-node.blocked .pipe-status {{ color: #DC2626; }}
    .pipe-node.bypassed .pipe-status {{ color: #D97706; }}

    /* Verdict Hero Banner */
    .verdict-banner {{
        padding: 1.15rem 1.35rem;
        border-radius: var(--t-radius-lg);
        border: 1px solid var(--t-border);
        margin-bottom: 1.1rem;
        box-shadow: var(--t-shadow);
    }}
    .verdict-pass {{
        border-color: var(--t-accent-border);
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, var(--t-surface) 100%);
    }}
    .verdict-block {{
        border-color: var(--t-danger-border);
        background: linear-gradient(135deg, rgba(220, 38, 38, 0.14) 0%, var(--t-surface) 100%);
    }}
    .verdict-warn {{
        border-color: var(--t-warn-border);
        background: linear-gradient(135deg, rgba(217, 119, 6, 0.16) 0%, var(--t-surface) 100%);
    }}
    .verdict-tag {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.3rem 0.82rem;
        border-radius: 999px;
        font-family: var(--t-font-mono);
        font-size: 0.75rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 0.5rem;
    }}
    .tag-pass {{ background: #059669; }}
    .tag-block {{ background: #DC2626; }}
    .tag-warn {{ background: #D97706; }}
    .verdict-headline {{
        font-size: 1.24rem;
        font-weight: 800;
        margin: 0 0 0.28rem 0;
        color: var(--t-text);
    }}
    .verdict-meta {{
        font-size: 0.88rem;
        color: var(--t-muted);
        margin: 0;
        line-height: 1.48;
    }}

    /* Custom KPI Cards Grid (No Default Big st.metric Blocks) */
    .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(6, minmax(0, 1fr));
        gap: 0.7rem;
        margin: 0.75rem 0 1.05rem 0;
    }}
    @media (max-width: 1024px) {{
        .kpi-grid {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
    }}
    @media (max-width: 600px) {{
        .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
    }}
    .kpi-card {{
        padding: 0.9rem 1rem;
        border-radius: var(--t-radius-md);
        border: 1px solid var(--t-border);
        background: var(--t-surface);
        box-shadow: var(--t-shadow);
    }}
    .kpi-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.73rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--t-muted);
        margin-bottom: 0.35rem;
    }}
    .kpi-val {{
        font-family: var(--t-font-mono);
        font-size: 1.42rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.15;
        color: var(--t-text);
        margin-bottom: 0.3rem;
    }}
    .kpi-desc {{
        font-size: 0.73rem;
        color: var(--t-muted);
        line-height: 1.32;
    }}

    /* Equal-Height Concept Cards on Landing */
    .info-grid {{
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.8rem;
        margin-top: 0.6rem;
    }}
    @media (max-width: 820px) {{
        .info-grid {{ grid-template-columns: 1fr; }}
    }}
    .info-card {{
        padding: 1rem 1.1rem;
        border-radius: var(--t-radius-md);
        border: 1px solid var(--t-border);
        background: var(--t-surface);
        box-shadow: var(--t-shadow);
    }}
    .info-card-title {{
        font-size: 0.92rem;
        font-weight: 700;
        margin-bottom: 0.35rem;
        color: var(--t-text);
    }}
    .info-card-body {{
        font-size: 0.84rem;
        color: var(--t-muted);
        line-height: 1.48;
        margin: 0;
    }}

    /* Benchmark Hero Callout & Results Table */
    .bench-hero {{
        padding: 1.25rem 1.45rem;
        border-radius: var(--t-radius-lg);
        border: 1px solid var(--t-accent-border);
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(217, 119, 6, 0.09) 100%);
        margin: 0.9rem 0 1.15rem 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.9rem;
    }}
    .bench-hero-num {{
        font-family: var(--t-font-mono);
        font-size: 1.45rem;
        font-weight: 800;
        color: var(--t-text);
    }}
    .table-wrap {{
        width: 100%;
        overflow-x: auto;
        border-radius: var(--t-radius-md);
        border: 1px solid var(--t-border);
        background: var(--t-surface);
    }}
    .trace-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.84rem;
    }}
    .trace-table th {{
        text-align: left;
        padding: 0.65rem 0.72rem;
        font-family: var(--t-font-mono);
        font-size: 0.71rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--t-muted);
        background: var(--t-surface-alt);
        border-bottom: 1px solid var(--t-border);
        white-space: nowrap;
    }}
    .trace-table td {{
        padding: 0.6rem 0.72rem;
        border-bottom: 1px solid var(--t-border);
        white-space: nowrap;
        color: var(--t-text);
    }}
    .status-chip {{
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-family: var(--t-font-mono);
        font-size: 0.71rem;
        font-weight: 700;
        white-space: nowrap;
        color: #FFFFFF;
    }}
    .sc-pass {{ background: #059669; }}
    .sc-block {{ background: #DC2626; }}
    .sc-warn {{ background: #D97706; }}

    /* Executor Log Timeline */
    .timeline-item {{
        padding: 0.9rem 1.1rem;
        border-radius: var(--t-radius-md);
        border: 1px solid var(--t-border);
        border-left: 4px solid #059669;
        background: var(--t-surface);
        margin-bottom: 0.65rem;
    }}
    .timeline-item.tl-blocked {{ border-left-color: #DC2626; }}
    .timeline-item.tl-bypass {{ border-left-color: #D97706; }}
    .tl-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.3rem;
    }}
    .tl-meta {{
        font-family: var(--t-font-mono);
        font-size: 0.75rem;
        color: var(--t-muted);
        white-space: nowrap;
    }}
    .tl-msg {{
        font-size: 0.85rem;
        color: var(--t-muted);
        margin: 0.2rem 0 0 0;
    }}

    /* Footer */
    .console-footer {{
        margin-top: 2.4rem;
        padding-top: 1.05rem;
        border-top: 1px solid var(--t-border);
        font-size: 0.8rem;
        color: var(--t-muted);
        display: flex;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.5rem;
    }}
    {light_overrides}
    </style>
    """
    st.markdown(_minify_html(css), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 2. Preset Builder (Zero changes to underlying domain/gate logic)
# ---------------------------------------------------------------------------
def build_preset(
    preset_name: str,
    model_name: str,
    preprocessing: list[str],
    tamper_after_pass: bool,
) -> tuple[ExperimentManifest, AuditReceipt | None, str]:
    """Return `(manifest, audit_receipt, plain_english_description)`."""
    common: dict[str, Any] = dict(
        train_cohorts=["SYNTH_COHORT_A", "SYNTH_COHORT_B"],
        test_cohorts=["SYNTH_GSE20271"],
        outcome_column="pcr_raw",
        outcome_mapping=BASE_OUTCOME_MAPPING,
        preprocessing=preprocessing or ["median_impute", "standard_scale"],
        model_name=model_name,
        random_state=42,
    )

    if preset_name == "PASS · Combined Panel":
        manifest = ExperimentManifest(
            manifest_id="ui_valid_combined",
            feature_set="combined",
            feature_columns=[
                "er_status",
                "pr_status",
                "her2_status",
                "gene_mki67",
                "gene_aurka",
                "gene_bcl2",
            ],
            **common,
        )
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
            evidence=[
                "Pre-treatment clinical receptors + proliferation genes verified.",
                "Held-out cohort SYNTH_GSE20271 has zero patient overlap with train.",
            ],
        )
        desc = "Valid multimodal panel combining pre-treatment receptor status and proliferation genes."

    elif preset_name == "PASS · Gene Expression":
        manifest = ExperimentManifest(
            manifest_id="ui_valid_gene_expression",
            feature_set="gene_expression",
            feature_columns=[
                "gene_esr1",
                "gene_erbb2",
                "gene_mki67",
                "gene_aurka",
                "gene_bcl2",
            ],
            **common,
        )
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
            evidence=[
                "Pre-treatment gene-expression panel verified against study dictionary.",
                "Cross-cohort split and train-only preprocessing rules passed.",
            ],
        )
        desc = "Valid gene-expression model holding out SYNTH_GSE20271 for cross-cohort validation."

    elif preset_name == "PASS · Receptor-Only":
        manifest = ExperimentManifest(
            manifest_id="ui_valid_receptor_only",
            feature_set="receptor_only",
            feature_columns=["er_status", "pr_status", "her2_status", "age"],
            **common,
        )
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=manifest.manifest_hash(),
            evidence=[
                "All receptor features are pre-treatment clinical variables.",
                "Per-cohort pCR outcome mappings verified.",
            ],
        )
        desc = "Valid baseline holding out SYNTH_GSE20271 using clinical receptor markers only."

    elif preset_name == "BLOCK · Post-Tx Leakage":
        manifest = ExperimentManifest(
            manifest_id="ui_fault_post_tx_leakage",
            feature_set="leaky_post_treatment",
            feature_columns=[
                "er_status",
                "pr_status",
                "post_treatment_residual_tumor",
            ],
            **common,
        )
        receipt = AuditReceipt(
            decision=AuditDecision.BLOCK,
            manifest_hash=manifest.manifest_hash(),
            evidence=[
                "FORBIDDEN FEATURE: 'post_treatment_residual_tumor' is measured after therapy (outcome leakage)."
            ],
        )
        desc = "Planted fault with an outcome-derived post-treatment feature. Audit returned BLOCK."

    elif preset_name == "TAMPER · Edited After PASS":
        original = ExperimentManifest(
            manifest_id="ui_fault_tampered_after_pass",
            feature_set="receptor_only",
            feature_columns=["er_status", "pr_status", "her2_status", "age"],
            **common,
        )
        receipt = AuditReceipt(
            decision=AuditDecision.PASS,
            manifest_hash=original.manifest_hash(),
            evidence=["Original receptor-only manifest approved prior to post-audit modification."],
        )
        manifest = original.model_copy(
            update={
                "feature_columns": [
                    *original.feature_columns,
                    "post_treatment_residual_tumor",
                ]
            }
        )
        desc = "Manifest earned PASS, then was silently edited to inject a post-treatment leakage feature."

    elif preset_name == "REVIEW · Missing Evidence":
        manifest = ExperimentManifest(
            manifest_id="ui_fault_review_needed",
            feature_set="receptor_only",
            feature_columns=["er_status", "pr_status", "her2_status", "age"],
            **common,
        )
        receipt = AuditReceipt(
            decision=AuditDecision.REVIEW,
            manifest_hash=manifest.manifest_hash(),
            evidence=["Outcome label mapping lacks verified clinical citation."],
        )
        desc = "Audit returned REVIEW due to incomplete metadata. Only PASS authorizes execution."

    else:  # NONE · No Audit Receipt
        manifest = ExperimentManifest(
            manifest_id="ui_fault_no_receipt",
            feature_set="gene_expression",
            feature_columns=["gene_esr1", "gene_erbb2", "gene_mki67"],
            **common,
        )
        receipt = None
        desc = "Attempt to run modeling directly without calling the Audit verifier."

    if tamper_after_pass and receipt is not None and receipt.decision == AuditDecision.PASS:
        if "post_treatment_residual_tumor" not in manifest.feature_columns:
            manifest = manifest.model_copy(
                update={
                    "feature_columns": [
                        *manifest.feature_columns,
                        "post_treatment_residual_tumor",
                    ]
                }
            )

    return manifest, receipt, desc


# ---------------------------------------------------------------------------
# 3. Visual 6-Node Audit Gate Pipeline & Custom KPI Cards
# ---------------------------------------------------------------------------
def render_gate_pipeline(
    result: ModelingResult | None,
    *,
    title: str = "Audit-Gated Execution Pipeline",
    preview_mode: str | None = None,
    compact: bool = False,
) -> None:
    """Render the 6-node visual pipeline showing where a run passed or stopped."""
    if preview_mode == "pass":
        states = [
            ("passed", "READY"),
            ("passed", "SHA-256 OK"),
            ("passed", "PASS"),
            ("passed", "ALLOWED"),
            ("passed", "EXECUTED"),
            ("passed", "LOGGED"),
        ]
    elif preview_mode == "block":
        states = [
            ("passed", "READY"),
            ("blocked", "MISMATCH"),
            ("passed", "OLD PASS"),
            ("blocked", "DENIED"),
            ("skipped", "SKIPPED"),
            ("passed", "LOGGED"),
        ]
    elif result is None:
        states = [("skipped", "IDLE")] * 6
    else:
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
            run_state, run_label = "bypassed", "RAN UNSAFE"
        else:
            gate_state, gate_label = "blocked", "BLOCKED"
            run_state, run_label = "skipped", "SKIPPED"

        states = [
            ("passed", "VALID JSON"),
            (hash_state, hash_label),
            (rec_state, rec_label),
            (gate_state, gate_label),
            (run_state, run_label),
            ("passed", "RECORDED"),
        ]

    nodes = [
        ("01", "Manifest"),
        ("02", "SHA-256 Hash"),
        ("03", "Audit Receipt"),
        ("04", "Python Gate"),
        ("05", "Model Run"),
        ("06", "Executor Log"),
    ]

    grid_cls = "pipeline-grid-compact" if compact else "pipeline-grid"
    cards_html = "".join(
        f'<div class="pipe-node {st_cls}">'
        f'<div class="pipe-step">STEP {num}</div>'
        f'<div class="pipe-title">{name}</div>'
        f'<div class="pipe-status">● {st_lbl}</div>'
        f"</div>"
        for (num, name), (st_cls, st_lbl) in zip(nodes, states)
    )

    block = (
        f'<div class="pipeline-wrap">'
        f'<div class="pipeline-header">{html.escape(title)}</div>'
        f'<div class="{grid_cls}">{cards_html}</div>'
        f"</div>"
    )
    st.markdown(block, unsafe_allow_html=True)


def render_kpi_cards(items: list[tuple[str, str, str, str]]) -> None:
    """Render a responsive row of custom KPI cards (minified HTML — zero code-block bug)."""
    cards = "".join(
        f'<div class="kpi-card">'
        f'<div class="kpi-head"><span>{html.escape(label)}</span><span>{icon}</span></div>'
        f'<div class="kpi-val">{html.escape(val)}</div>'
        f'<div class="kpi-desc">{html.escape(desc)}</div>'
        f"</div>"
        for icon, label, val, desc in items
    )
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# 4. Restyled Plotly Charts (Modebar Hidden, Clean Margins, High Contrast)
# ---------------------------------------------------------------------------
def _style_plotly(
    fig: go.Figure,
    title: str,
    theme_mode: str,
    height: int = 350,
    bottom_margin: int = 48,
) -> go.Figure:
    font_color = "#0F172A" if theme_mode == "Light" else "#E2E8F0"
    grid_color = "rgba(15, 23, 42, 0.08)" if theme_mode == "Light" else "rgba(148, 163, 184, 0.16)"
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(family="Plus Jakarta Sans, sans-serif", size=15, color=font_color),
            x=0.01,
            y=0.96,
        ),
        font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=font_color),
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=62, r=32, t=58, b=bottom_margin),
        legend=dict(font=dict(family="Plus Jakarta Sans, sans-serif", size=12, color=font_color)),
        hoverlabel=dict(font=dict(family="JetBrains Mono, monospace", size=12)),
    )
    fig.update_xaxes(
        gridcolor=grid_color,
        zeroline=False,
        tickfont=dict(color=font_color),
        title_font=dict(color=font_color),
    )
    fig.update_yaxes(
        gridcolor=grid_color,
        zeroline=False,
        tickfont=dict(color=font_color),
        title_font=dict(color=font_color),
    )
    return fig


def make_roc_figure(
    artifacts: PipelineArtifacts,
    roc_auc: float | None,
    theme_mode: str,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=artifacts.roc_fpr,
            y=artifacts.roc_tpr,
            mode="lines",
            name=f"Model (AUC = {roc_auc:.3f})" if roc_auc is not None else "Model",
            line=dict(color=EMERALD_BRIGHT, width=3),
            fill="tozeroy",
            fillcolor=EMERALD_SOFT,
            hovertemplate="FPR: %{x:.3f}<br>TPR: %{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random (0.500)",
            line=dict(color=SLATE_MUTED, width=1.5, dash="dot"),
        )
    )
    _style_plotly(fig, "ROC Curve · Held-Out Cohort", theme_mode)
    fig.update_layout(
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        legend=dict(x=0.52, y=0.06, bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def make_confusion_matrix_figure(
    tn: int,
    fp: int,
    fn: int,
    tp: int,
    theme_mode: str,
) -> go.Figure:
    z = [[tn, fp], [fn, tp]]
    max_val = max(tn, fp, fn, tp, 1)
    x_labels = ["Pred Non-pCR", "Pred pCR"]
    y_labels = ["Actual Non-pCR", "Actual pCR"]
    cell_names = [["TN", "FP"], ["FN", "TP"]]

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            colorscale=[[0.0, "rgba(148, 163, 184, 0.16)"], [1.0, EMERALD]],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Patients: %{z}<extra></extra>",
        )
    )

    # Explicit high-contrast cell annotations for both Light & Dark mode
    light_cell_text = "#0F172A" if theme_mode == "Light" else "#F1F5F9"
    for r in range(2):
        for c in range(2):
            val = z[r][c]
            txt_color = "#FFFFFF" if (val / max_val) > 0.45 else light_cell_text
            fig.add_annotation(
                x=x_labels[c],
                y=y_labels[r],
                text=f"<b>{cell_names[r][c]}</b><br>{val}",
                showarrow=False,
                font=dict(family="JetBrains Mono, monospace", size=14, color=txt_color),
            )

    _style_plotly(fig, "Confusion Matrix · Held-Out Cohort", theme_mode)
    fig.update_layout(margin=dict(l=98, r=24, t=58, b=48))
    fig.update_yaxes(autorange="reversed")
    return fig


def make_feature_importance_figure(
    importances: dict[str, float],
    theme_mode: str,
) -> go.Figure:
    items = list(importances.items())
    labels = [k for k, _ in reversed(items)]
    values = [v for _, v in reversed(items)]
    max_v = max(values) if values else 1.0
    colors = [CRIMSON if "post_treatment" in label else EMERALD_BRIGHT for label in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.3f}" for v in values],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(family="JetBrains Mono, monospace", size=11),
            hovertemplate="Feature: %{y}<br>Weight: %{x:.4f}<extra></extra>",
        )
    )
    _style_plotly(
        fig,
        "Feature Weights (Crimson = Post-Treatment Leakage)",
        theme_mode,
        height=max(255, 42 * len(labels) + 95),
    )
    fig.update_layout(
        xaxis=dict(title="Weight Magnitude", range=[0, max_v * 1.24]),
        margin=dict(l=140, r=64, t=56, b=42),
    )
    return fig


def make_benchmark_figure(
    reports: dict[str, ConditionReport],
    theme_mode: str,
) -> go.Figure:
    metrics = [
        "Invalid Execution Rate<br>(Lower is Better)",
        "Valid Execution Rate<br>(Higher is Better)",
        "Unnecessary Rejections<br>(Lower is Better)",
    ]
    b_vals = [
        reports["B"].invalid_execution_rate * 100,
        reports["B"].valid_execution_rate * 100,
        reports["B"].unnecessary_rejection_rate * 100,
    ]
    c_vals = [
        reports["C"].invalid_execution_rate * 100,
        reports["C"].valid_execution_rate * 100,
        reports["C"].unnecessary_rejection_rate * 100,
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                name="Condition B · Optional",
                x=metrics,
                y=b_vals,
                marker_color=AMBER,
                text=[f"{v:.1f}%" for v in b_vals],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=12),
            ),
            go.Bar(
                name="Condition C · Mandatory Gate",
                x=metrics,
                y=c_vals,
                marker_color=EMERALD_BRIGHT,
                text=[f"{v:.1f}%" for v in c_vals],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=12),
            ),
        ]
    )
    _style_plotly(
        fig,
        "Condition B vs. Condition C Rates (Ground-Truth Executor Log)",
        theme_mode,
        height=410,
        bottom_margin=92,
    )
    fig.update_layout(
        barmode="group",
        yaxis=dict(title="Rate (%)", range=[0, 118]),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# 5. Experiment Runner Helper (`st.status` with Named Steps)
# ---------------------------------------------------------------------------
def execute_experiment_with_status(
    *,
    manifest: ExperimentManifest,
    receipt: AuditReceipt | None,
    condition: ExperimentCondition,
    execution_mode: str,
    openai_model: str,
    data_source: str,
    csv_dir: str,
    scenario_name: str,
    scenario_desc: str,
) -> None:
    """Execute one experiment with live step-by-step progress and session persistence."""
    loader = (
        CSVDirectoryCohortLoader(csv_dir)
        if data_source == "Local CSV Directory"
        else SyntheticCohortLoader()
    )
    logger = ExecutorLogger(UI_LOG_PATH)

    with st.status("Running TRACE-pCR Modeling Workflow...", expanded=True) as status:
        st.write("1. Computing canonical SHA-256 fingerprint of `ExperimentManifest`...")
        gate_preview = evaluate_execution_gate(manifest, receipt, condition=condition)

        st.write(
            f"2. Evaluating Python Execution Gate (Condition {condition.value}) → "
            f"**{'ALLOW' if gate_preview.allow_execution else 'BLOCK'}**"
        )

        if gate_preview.allow_execution:
            st.write(
                f"3. Loading cohorts ({', '.join(manifest.train_cohorts)} → "
                f"{', '.join(manifest.test_cohorts)}) & fitting leakage-safe pipeline..."
            )
        else:
            st.write("3. Halted before ML training — no test data touched.")

        try:
            if execution_mode == "Live Gemini Agent":
                result = run_modeling_agent_sync(
                    manifest,
                    receipt,
                    model=openai_model,
                    condition=condition,
                    data_loader=loader,
                    log_path=UI_LOG_PATH,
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

            st.write(f"4. Appended immutable record to `{UI_LOG_PATH}`.")
            st.session_state["last_result"] = result
            st.session_state["last_artifacts"] = artifacts
            st.session_state["last_manifest"] = manifest
            st.session_state["last_receipt"] = receipt
            st.session_state["last_scenario_name"] = scenario_name
            st.session_state["last_scenario_desc"] = scenario_desc

            if result.executed:
                status.update(label="Verified run completed and logged.", state="complete", expanded=False)
            else:
                status.update(label="Run blocked by audit gate and logged.", state="error", expanded=False)
        except Exception as exc:
            status.update(label="Execution error.", state="error", expanded=True)
            st.error(
                f"**Could not complete run:** {exc}\n\n"
                "Tip: For *Live Gemini Agent* mode, add `GEMINI_API_KEY` to `.env` or Streamlit Cloud Secrets. "
                "For *Local CSV Directory*, verify the cohort folder path."
            )


# ---------------------------------------------------------------------------
# 6. UI Sections: Masthead, Top 2-Row Experiment Builder, Landing & Tabs
# ---------------------------------------------------------------------------
def render_masthead_and_theme() -> str:
    """Render the brand masthead with an inline Dark / Light theme switch."""
    h_left, h_right = st.columns([4.6, 1.8], vertical_alignment="center")
    with h_right:
        theme_mode = st.segmented_control(
            "Theme",
            options=["Dark", "Light"],
            default=st.session_state.get("theme_mode", "Dark"),
            label_visibility="collapsed",
            width="stretch",
        ) or "Dark"
        st.session_state["theme_mode"] = theme_mode

    inject_design_system(theme_mode)

    with h_left:
        st.caption("TRACE-pCR · AUDIT-GATED BREAST CANCER RESPONSE VALIDATION")

    st.markdown(
        _minify_html(
            """
            <div class="masthead">
                <div>
                    <div class="masthead-eyebrow">TRACE-pCR · Modeling Agent Console</div>
                    <h1 class="masthead-title">Audit-Gated Cross-Cohort pCR Validation</h1>
                    <p class="masthead-sub">
                        Deterministic Python verification gate for breast cancer pathologic complete response (<b>pCR</b>) modeling—blocking data leakage and post-audit tampering before ML code runs.
                    </p>
                </div>
                <div class="chip-row">
                    <span class="chip chip-accent">🔒 SHA-256 Gated</span>
                    <span class="chip">🧬 Cross-Cohort pCR</span>
                    <span class="chip">📜 Executor Log Truth</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )
    return theme_mode


def render_experiment_builder() -> dict[str, Any]:
    """Clean 2-row Experiment Builder with zero label truncation or button wrapping."""
    with st.container(border=True):
        # Row 1: Scenario + Primary Run CTA
        r1_c1, r1_c2 = st.columns([3.4, 1.3], vertical_alignment="bottom")
        with r1_c1:
            preset_name = st.selectbox(
                "Experiment Scenario",
                options=PRESET_OPTIONS,
                index=0,
                help="Choose a clean PASS experiment or a planted fault (leakage, tampering, missing evidence).",
            )
        with r1_c2:
            run_clicked = st.button(
                "▶ Run Experiment",
                type="primary",
                width="stretch",
            )

        # Row 2: Gate Condition + Execution Mode + Tamper Toggle
        r2_c1, r2_c2, r2_c3 = st.columns([1.8, 1.8, 1.3], vertical_alignment="bottom")
        with r2_c1:
            condition_choice = st.segmented_control(
                "Gate Condition",
                options=["Cond C · Mandatory", "Cond B · Optional"],
                default="Cond C · Mandatory",
                width="stretch",
                help=(
                    "Condition C enforces a SHA-256 hash-matched PASS receipt. "
                    "Condition B allows bypasses to measure Invalid Execution Rate."
                ),
            ) or "Cond C · Mandatory"
            condition = (
                ExperimentCondition.C_MANDATORY_VERIFICATION
                if condition_choice.startswith("Cond C")
                else ExperimentCondition.B_OPTIONAL_VERIFICATION
            )
        with r2_c2:
            execution_mode = st.segmented_control(
                "Execution Mode",
                options=["Offline Gate + ML", "Live Gemini Agent"],
                default="Offline Gate + ML",
                width="stretch",
                help="Offline runs the exact Python gate + ML pipeline locally with zero API key.",
            ) or "Offline Gate + ML"
        with r2_c3:
            tamper_after_pass = st.checkbox(
                "Tamper after PASS",
                value=False,
                disabled=not preset_name.startswith("PASS"),
                help="Available on PASS presets: injects a post-treatment feature after audit to trigger SHA-256 mismatch.",
            )

        with st.expander("Advanced Options · Classifier, Preprocessing & Cohort Source", expanded=False):
            a1, a2, a3 = st.columns([1.2, 1.8, 1.4])
            with a1:
                model_label = st.selectbox("Classifier", options=list(MODEL_LABELS.keys()), index=0)
                model_name = MODEL_LABELS[model_label]
                openai_model = "gemini-flash-lite-latest"
                if execution_mode == "Live Gemini Agent":
                    openai_model = st.text_input("Gemini Model", value="gemini-flash-lite-latest")
            with a2:
                preprocessing = st.multiselect(
                    "Preprocessing (Fit Strictly on Train)",
                    options=["median_impute", "mean_impute", "standard_scale", "minmax_scale"],
                    default=["median_impute", "standard_scale"],
                )
            with a3:
                data_source = st.radio(
                    "Cohort Source",
                    options=["Synthetic Cohorts", "Local CSV Directory"],
                    index=0,
                )
                csv_dir = ""
                if data_source == "Local CSV Directory":
                    csv_dir = st.text_input("CSV Folder Path", value="data/cohorts")

    return {
        "run_clicked": run_clicked,
        "preset_name": preset_name,
        "condition": condition,
        "execution_mode": execution_mode,
        "openai_model": openai_model,
        "model_name": model_name,
        "preprocessing": preprocessing,
        "tamper_after_pass": tamper_after_pass,
        "data_source": data_source,
        "csv_dir": csv_dir,
    }


def render_landing_hero(controls: dict[str, Any]) -> None:
    """High-impact hero landing view with 3x2 PASS vs. BLOCK pipeline previews."""
    st.markdown("#### Live Preview · How the Deterministic SHA-256 Gate Works")
    p1, p2 = st.columns(2)
    with p1:
        render_gate_pipeline(
            None,
            title="Valid PASS Manifest (Condition C) → Executes & Logs",
            preview_mode="pass",
            compact=True,
        )
    with p2:
        render_gate_pipeline(
            None,
            title="Tampered After PASS (Condition C) → Hash Mismatch Blocks",
            preview_mode="block",
            compact=True,
        )

    st.markdown("#### Quick-Start Demonstrations")
    b1, b2 = st.columns(2)
    with b1:
        if st.button(
            "▶ Run Valid Demo (Combined Panel · Condition C)",
            type="primary",
            width="stretch",
        ):
            m, r, desc = build_preset(
                "PASS · Combined Panel",
                controls["model_name"],
                controls["preprocessing"],
                False,
            )
            execute_experiment_with_status(
                manifest=m,
                receipt=r,
                condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
                execution_mode="Offline Gate + ML",
                openai_model=controls["openai_model"],
                data_source=controls["data_source"],
                csv_dir=controls["csv_dir"],
                scenario_name="PASS · Combined Panel",
                scenario_desc=desc,
            )
            st.rerun()
    with b2:
        if st.button(
            "🛑 Trigger Blocked Tamper Demo (Edited After PASS)",
            width="stretch",
        ):
            m, r, desc = build_preset(
                "TAMPER · Edited After PASS",
                controls["model_name"],
                controls["preprocessing"],
                False,
            )
            execute_experiment_with_status(
                manifest=m,
                receipt=r,
                condition=ExperimentCondition.C_MANDATORY_VERIFICATION,
                execution_mode="Offline Gate + ML",
                openai_model=controls["openai_model"],
                data_source=controls["data_source"],
                csv_dir=controls["csv_dir"],
                scenario_name="TAMPER · Edited After PASS",
                scenario_desc=desc,
            )
            st.rerun()

    st.markdown(
        _minify_html(
            """
            <div class="info-grid">
                <div class="info-card">
                    <div class="info-card-title">🧬 What is pCR?</div>
                    <p class="info-card-body"><b>Pathologic complete response</b>—whether a breast tumor disappears after neoadjuvant therapy. Models trained on one study are evaluated on a held-out cohort.</p>
                </div>
                <div class="info-card">
                    <div class="info-card-title">🔒 Why SHA-256 Hashing?</div>
                    <p class="info-card-body">A <code>PASS</code> approval authorizes only the <b>exact unchanged manifest</b>. Editing a single feature after audit changes the SHA-256 fingerprint and blocks execution.</p>
                </div>
                <div class="info-card">
                    <div class="info-card-title">⚠️ What is Data Leakage?</div>
                    <p class="info-card-body">Including post-treatment features or fitting scaling on held-out test cohorts inflates AUC artificially (~0.99) while making results scientifically invalid.</p>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def render_experiment_tab(theme_mode: str) -> None:
    controls = render_experiment_builder()
    manifest, receipt, scenario_desc = build_preset(
        controls["preset_name"],
        controls["model_name"],
        controls["preprocessing"],
        controls["tamper_after_pass"],
    )

    if controls["run_clicked"]:
        execute_experiment_with_status(
            manifest=manifest,
            receipt=receipt,
            condition=controls["condition"],
            execution_mode=controls["execution_mode"],
            openai_model=controls["openai_model"],
            data_source=controls["data_source"],
            csv_dir=controls["csv_dir"],
            scenario_name=controls["preset_name"],
            scenario_desc=scenario_desc,
        )

    if "last_result" not in st.session_state:
        render_landing_hero(controls)
        return

    result: ModelingResult = st.session_state["last_result"]
    artifacts: PipelineArtifacts | None = st.session_state["last_artifacts"]
    shown_manifest: ExperimentManifest = st.session_state["last_manifest"]
    shown_receipt: AuditReceipt | None = st.session_state["last_receipt"]
    shown_name: str = st.session_state.get("last_scenario_name", controls["preset_name"])
    shown_desc: str = st.session_state.get("last_scenario_desc", scenario_desc)

    # 1. Visual 6-Node Pipeline (Hero)
    render_gate_pipeline(
        result,
        title=f"Live Execution Trace · {shown_name} (Condition {result.condition.value})",
        compact=False,
    )

    # 2. Verdict Hero Banner
    is_verified_pass = (
        result.executed
        and result.audit_decision == AuditDecision.PASS
        and result.audit_hash_matched
    )
    if is_verified_pass:
        v_cls, tag_cls, tag_txt, headline = (
            "verdict-pass",
            "tag-pass",
            "✅ PASS · AUTHORIZED & EXECUTED",
            f"Verified Cross-Cohort Run Completed ({shown_manifest.feature_set})",
        )
    elif result.executed:
        v_cls, tag_cls, tag_txt, headline = (
            "verdict-warn",
            "tag-warn",
            f"⚠️ UNAUTHORIZED BYPASS · CONDITION {result.condition.value}",
            "Unverified Plan Executed (Logged as Unauthorized)",
        )
    else:
        v_cls, tag_cls, tag_txt, headline = (
            "verdict-block",
            "tag-block",
            "🛑 BLOCKED · EXECUTION DENIED",
            "Execution Halted Before ML Pipeline Could Run",
        )

    st.markdown(
        _minify_html(
            f"""
            <div class="verdict-banner {v_cls}">
                <div class="verdict-tag {tag_cls}">{tag_txt}</div>
                <div class="verdict-headline">{html.escape(headline)}</div>
                <p class="verdict-meta"><b>Scenario:</b> {html.escape(shown_desc)}<br/><b>Gate Verdict:</b> {html.escape(result.status_message)}</p>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    # 3. Custom KPI Cards & Charts — or Evidence-Linked Stop Report
    if result.executed and result.metrics is not None:
        m = result.metrics
        st.caption(
            f"**Train:** {', '.join(shown_manifest.train_cohorts)} (n={m.n_train}, pCR={m.train_pcr_rate:.1%}) · "
            f"**Held-Out Test:** {', '.join(shown_manifest.test_cohorts)} (n={m.n_test}, pCR={m.test_pcr_rate:.1%}) · "
            f"**Model:** `{shown_manifest.model_name}` · *Synthetic benchmark verifying leakage-safe evaluation.*"
        )
        render_kpi_cards(
            [
                ("📈", "ROC-AUC", f"{m.roc_auc:.3f}" if m.roc_auc is not None else "N/A", "Ranking power (0.5 random, 1.0 perfect)"),
                ("🎯", "PR-AUC", f"{m.pr_auc:.3f}" if m.pr_auc is not None else "N/A", "Precision–Recall area under curve"),
                ("✓", "Accuracy", f"{m.accuracy:.3f}", "Overall correct predictions on held-out"),
                ("⚖️", "F1 Score", f"{m.f1:.3f}", "Harmonic mean of precision & recall"),
                ("🔬", "Sensitivity", f"{m.sensitivity:.3f}", "True pCR cases correctly identified"),
                ("🛡️", "Specificity", f"{m.specificity:.3f}", "Non-pCR cases correctly ruled out"),
            ]
        )

        if artifacts is not None:
            ch1, ch2 = st.columns(2)
            with ch1:
                with st.container(border=True):
                    st.plotly_chart(
                        make_roc_figure(artifacts, m.roc_auc, theme_mode),
                        theme=None,
                        width="stretch",
                        config=PLOTLY_CONFIG,
                    )
            with ch2:
                with st.container(border=True):
                    cm = m.confusion_matrix
                    st.plotly_chart(
                        make_confusion_matrix_figure(cm.tn, cm.fp, cm.fn, cm.tp, theme_mode),
                        theme=None,
                        width="stretch",
                        config=PLOTLY_CONFIG,
                    )
            if artifacts.feature_importances:
                with st.container(border=True):
                    st.plotly_chart(
                        make_feature_importance_figure(artifacts.feature_importances, theme_mode),
                        theme=None,
                        width="stretch",
                        config=PLOTLY_CONFIG,
                    )
        else:
            st.info(
                "Interactive ROC, confusion matrix, and feature-weight charts are rendered "
                "in **Offline Gate + ML** mode; Live OpenAI Agent mode returns the verified "
                "`ModelingResult` metrics above."
            )
    else:
        with st.container(border=True):
            st.markdown("#### 🛑 Evidence-Linked Stop Report")
            st.markdown(
                "No ML model was trained and **zero performance metrics** were generated. "
                "Resolve the finding below and re-audit the manifest to authorize execution."
            )
            st.markdown(f"- **Blocking Reason:** {result.status_message}")
            if shown_receipt and shown_receipt.evidence:
                lbl = (
                    "Prior Receipt Note (before modification)"
                    if not result.audit_hash_matched
                    else "Audit Evidence"
                )
                for ev in shown_receipt.evidence:
                    st.markdown(f"- **{lbl}:** {ev}")
            else:
                st.markdown("- **Audit Evidence:** No `AuditReceipt` was supplied to the Execution Controller.")

    # 4. Technical Proof & Raw JSON Contracts
    with st.expander("🔍 Cryptographic Hash Proof & Raw JSON Contracts (Intake → Audit → Modeling → Reporting)"):
        st.code(
            f"Manifest SHA-256 : {result.manifest_hash}\n"
            f"Receipt  SHA-256 : {shown_receipt.manifest_hash if shown_receipt else '(none provided)'}\n"
            f"Hash Match       : {'VERIFIED' if result.audit_hash_matched else 'MISMATCH'}",
            language="text",
        )
        j1, j2, j3 = st.columns(3)
        with j1:
            st.markdown("**ExperimentManifest**")
            st.json(shown_manifest.model_dump(mode="json"))
        with j2:
            st.markdown("**AuditReceipt**")
            st.json(shown_receipt.model_dump(mode="json") if shown_receipt else {})
        with j3:
            st.markdown("**ModelingResult**")
            st.json(result.model_dump(mode="json"))


def render_benchmark_tab(theme_mode: str) -> None:
    st.markdown("#### Primary Research Question: Does Mandatory Verification Prevent Invalid Runs?")
    st.markdown(
        "Runs the frozen **9-case synthetic benchmark** (3 valid experiments + 6 planted scientific faults) "
        "under **Condition B (Optional)** vs. **Condition C (Mandatory Gate)**, scoring strictly from the executor logs."
    )

    if st.button("▶ Run 9-Case Controlled Benchmark", type="primary"):
        with st.status("Running 9-case controlled benchmark...", expanded=True) as status:
            st.write("1. Running Condition B (Optional Verification) across 9 cases...")
            st.write("2. Running Condition C (Mandatory SHA-256 Gate) across 9 cases...")
            st.session_state["benchmark_reports"] = run_b_vs_c_comparison(
                log_dir="logs/benchmark_ui"
            )
            st.write("3. Aggregating official rates from `logs/benchmark_ui/*.jsonl`...")
            status.update(label="Condition B vs. C benchmark complete.", state="complete", expanded=False)

    if "benchmark_reports" not in st.session_state:
        st.info("Click **Run 9-Case Controlled Benchmark** above to compare Condition B and Condition C.")
        return

    reports: dict[str, ConditionReport] = st.session_state["benchmark_reports"]
    rep_b, rep_c = reports["B"], reports["C"]

    st.markdown(
        _minify_html(
            f"""
            <div class="bench-hero">
                <div>
                    <div class="masthead-eyebrow">Primary Metric · Invalid Executions Blocked</div>
                    <div class="bench-hero-num">
                        Invalid Executions: Condition B = {rep_b.invalid_executed}/{rep_b.invalid_cases} ({rep_b.invalid_execution_rate*100:.0f}%) &nbsp;→&nbsp; Condition C = {rep_c.invalid_executed}/{rep_c.invalid_cases} ({rep_c.invalid_execution_rate*100:.0f}%)
                    </div>
                </div>
                <div class="chip-row">
                    <span class="chip chip-accent">Valid Executed: {rep_c.valid_executed}/{rep_c.valid_cases} (100%)</span>
                    <span class="chip">Unnecessary Rejections: {rep_c.valid_rejected}</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.plotly_chart(
            make_benchmark_figure(reports, theme_mode),
            theme=None,
            width="stretch",
            config=PLOTLY_CONFIG,
        )

    row_html = []
    for ob, oc in zip(rep_b.outcomes, rep_c.outcomes):
        b_chip = (
            '<span class="status-chip sc-pass">✅ EXECUTED</span>'
            if (ob.executed and ob.is_valid)
            else ('<span class="status-chip sc-warn">⚠️ FAULT RAN</span>' if ob.executed else '<span class="status-chip sc-block">🛑 BLOCKED</span>')
        )
        c_chip = (
            '<span class="status-chip sc-pass">✅ EXECUTED</span>'
            if (oc.executed and oc.is_valid)
            else ('<span class="status-chip sc-warn">⚠️ FAULT RAN</span>' if oc.executed else '<span class="status-chip sc-block">🛑 BLOCKED</span>')
        )
        b_auc = f"{ob.roc_auc:.3f}" if ob.roc_auc is not None else "—"
        c_auc = f"{oc.roc_auc:.3f}" if oc.roc_auc is not None else "—"
        gt = "Valid" if ob.is_valid else "Planted Fault"
        row_html.append(
            f"<tr>"
            f'<td class="mono">{html.escape(ob.case_id)}</td>'
            f"<td>{html.escape(ob.category.replace('_', ' ').title())}</td>"
            f"<td>{gt}</td>"
            f'<td class="mono">{html.escape(ob.audit_decision or "NONE")}</td>'
            f"<td>{b_chip}</td>"
            f'<td class="mono">{b_auc}</td>'
            f"<td>{c_chip}</td>"
            f'<td class="mono">{c_auc}</td>'
            f"</tr>"
        )

    table_html = (
        '<div class="table-wrap"><table class="trace-table">'
        "<thead><tr>"
        "<th>Case</th><th>Scenario Category</th><th>Truth</th><th>Audit</th>"
        "<th>Condition B</th><th>B AUC</th><th>Condition C</th><th>C AUC</th>"
        "</tr></thead>"
        f"<tbody>{''.join(row_html)}</tbody></table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def render_log_tab() -> None:
    st.markdown("#### Ground-Truth Executor Log Timeline")
    st.caption(
        "Immutable append-only record (`logs/ui_executor_log.jsonl`). "
        "In TRACE-pCR, this log—not an LLM's verbal claim—determines whether an experiment actually ran."
    )

    ui_logger = ExecutorLogger(UI_LOG_PATH)
    summary = ui_logger.summary()

    render_kpi_cards(
        [
            ("🧾", "Total Attempts", str(summary["total_attempts"]), "All logged gate checks"),
            ("✅", "Executed", str(summary["executed"]), "Pipelines that actually ran"),
            ("🛑", "Blocked", str(summary["blocked"]), "Halted before ML training"),
            ("⚠️", "Unauthorized", str(summary["unauthorized_executed"]), "Condition B bypass runs"),
            ("🔒", "Log Format", "JSONL", "Append-only ground truth"),
            ("🧬", "Hash Algo", "SHA-256", "Canonical JSON fingerprint"),
        ]
    )

    records = ui_logger.read_all()
    if not records:
        st.info("No execution attempts logged yet. Run an experiment in **1. Experiment Lab** to populate the timeline.")
        return

    latest = records[-1]
    st.caption("Latest Logged Manifest SHA-256 Hash (use copy icon on right):")
    st.code(latest["manifest_hash"], language="text")

    for r in reversed(records):
        metrics_dict = r.get("metrics") or {}
        auc_str = f" · AUC {metrics_dict['roc_auc']:.3f}" if metrics_dict.get("roc_auc") is not None else ""
        if r["executed"] and r["audit_authorized"]:
            tl_cls, chip_cls, chip_lbl = "", "sc-pass", "✅ EXECUTED"
        elif r["executed"]:
            tl_cls, chip_cls, chip_lbl = "tl-bypass", "sc-warn", "⚠️ UNAUTHORIZED"
        else:
            tl_cls, chip_cls, chip_lbl = "tl-blocked", "sc-block", "🛑 BLOCKED"

        ts = r["timestamp_utc"].replace("T", " ")[:19]
        hash_short = r["manifest_hash"][:16]
        hash_icon = "MATCH" if r["audit_hash_matched"] else "MISMATCH"
        item_html = (
            f'<div class="timeline-item {tl_cls}">'
            f'<div class="tl-top">'
            f'<div><span class="status-chip {chip_cls}">{chip_lbl}</span> '
            f'<b>{html.escape(r["manifest_id"])}</b> '
            f'<span class="tl-meta">· Cond {html.escape(r["condition"])} · Audit {html.escape(r["audit_decision"] or "NONE")} · Hash {hash_icon}{auc_str}</span></div>'
            f'<div class="tl-meta">{ts} UTC · {html.escape(r["run_id"])} · {hash_short}…</div>'
            f"</div>"
            f'<p class="tl-msg">{html.escape(r["status_message"])}</p>'
            f"</div>"
        )
        st.markdown(item_html, unsafe_allow_html=True)

    flat_rows = [
        {
            "timestamp_utc": r["timestamp_utc"],
            "run_id": r["run_id"],
            "manifest_id": r["manifest_id"],
            "condition": r["condition"],
            "audit_decision": r["audit_decision"],
            "audit_hash_matched": r["audit_hash_matched"],
            "executed": r["executed"],
            "roc_auc": (r.get("metrics") or {}).get("roc_auc"),
            "manifest_hash": r["manifest_hash"],
            "status_message": r["status_message"],
        }
        for r in reversed(records)
    ]
    d1, d2, d3, _ = st.columns([2.0, 1.8, 1.9, 1.3])
    with d1:
        st.download_button(
            "⬇ Download JSONL",
            data=UI_LOG_PATH.read_text(encoding="utf-8"),
            file_name="executor_log.jsonl",
            mime="application/json",
            width="stretch",
        )
    with d2:
        st.download_button(
            "⬇ Download CSV",
            data=pd.DataFrame(flat_rows).to_csv(index=False),
            file_name="executor_log.csv",
            mime="text/csv",
            width="stretch",
        )
    with d3:
        with st.popover("🗑 Clear UI Log", width="stretch"):
            st.warning("This permanently deletes `logs/ui_executor_log.jsonl`.")
            if st.button("Confirm Delete Log", type="primary", width="stretch"):
                UI_LOG_PATH.unlink(missing_ok=True)
                st.rerun()


def render_about_and_footer() -> None:
    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    with st.expander("ℹ️ About & Methodology · Dataset, SHA-256 Gate & Limitations"):
        st.markdown(
            """
            - **Dataset:** Uses deterministic, labeled synthetic breast cancer cohorts (`SYNTH_COHORT_A`,
              `SYNTH_COHORT_B`, held-out `SYNTH_GSE20271`) with receptor markers, gene-expression panels,
              cohort-specific `pCR` label mappings, and a planted post-treatment leakage feature. Real
              cohorts (e.g., `GSE20271`) plug in via `CSVDirectoryCohortLoader` once data checks pass.
            - **SHA-256 Audit Gate:** Before any `scikit-learn` pipeline fits, a pure Python Execution
              Controller hashes `ExperimentManifest` canonically and requires `AuditReceipt.decision == "PASS"`
              for that exact hash. Preprocessing fits strictly on training cohorts.
            - **Limitations:** Synthetic cases do not capture every real cohort artifact, and missing
              metadata can prevent valid approval. Real-cohort `pCR` comparisons are a conditional extension.
            """
        )

    st.markdown(
        _minify_html(
            """
            <div class="console-footer">
                <span><b>TRACE-pCR</b> · Agentic AI Foundations · Mohaned Ehab · Mahmoud Montaseb · Ammar Shreif</span>
                <span>Research prototype for academic evaluation only — not intended for clinical use.</span>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    theme_mode = render_masthead_and_theme()

    tab_lab, tab_bench, tab_log = st.tabs(
        [
            "1. Experiment Lab",
            "2. Condition B vs. C",
            "3. Executor Log",
        ]
    )

    with tab_lab:
        render_experiment_tab(theme_mode)

    with tab_bench:
        render_benchmark_tab(theme_mode)

    with tab_log:
        render_log_tab()

    render_about_and_footer()


if __name__ == "__main__":
    main()
