---
title: TRACE-pCR Modeling Agent
emoji: 🧬
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# TRACE-pCR — Audit-Gated Modeling Agent

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ammar-sherif868/TRACE-pCR-Modeling-Agent/blob/main/notebooks/TRACE_pCR_Colab_Pro_Benchmark.ipynb)
![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20%2B%20UI-009688)
![Tests](https://img.shields.io/badge/Unit%20Tests-21%2F21%20Passing-10B981)
![MCP](https://img.shields.io/badge/MCP-Local%20Read--Only%20STDIO-6366F1)

Standalone, deployable **Modeling Agent** for **TRACE-pCR** (*Audit-Gated Cross-Cohort Validation for Breast Cancer Response Prediction*). Built with **FastAPI**, a **4-page Clinical Web UI (Dark & Light)**, **OpenAI Agents SDK + Google Gemini**, a **local read-only STDIO MCP server**, and a **deterministic SHA-256 Python Execution Gate** — ready to run locally or deploy on **Hugging Face Docker Spaces**.

---

## System Architecture

```mermaid
flowchart LR
    U["User Prompt / Clinical Study Request"] --> P["Manifest Builder & Audit Check"]
    P --> H["Canonical SHA-256 Hash"]
    H --> G{"Deterministic Python Gate\n(Condition C Mandatory)"}
    G -- "BLOCK / REVIEW /\nMissing / Tampered" --> STOP["Zero Metrics Produced\nEvidence-Linked Stop Report"]
    G -- "PASS + Hash Match" --> A["Modeling Agent\n(Gemini + OpenAI Agents SDK)"]
    A <--> MCP["Local Read-Only STDIO MCP\n(Cohort Catalog & Dictionary)"]
    A --> ML["Leakage-Safe scikit-learn Pipeline\n(Synthetic 500 pts / Real GEO 782 pts)"]
    ML --> LOG["Append-Only JSONL Audit Log\n& JSON/PDF Study Report"]
    STOP --> LOG
```

---

## Interactive Web Console

![TRACE-pCR Interactive Run Study Console](docs/images/run_study_ui.png)

**4 Dedicated Pages:**
- **`/` Home** — Plain-English overview of the problem, safety gate, and quick launch.
- **`/run` Run Study** — Type any study request in plain English, toggle **Safety Gate ON (C) vs. OFF (B)**, switch between **Synthetic Full Panel (500 patients)** and **Real GEO Clinical Cohorts (782 patients)**, optionally enable **Live Gemini Agent + MCP**, inspect interactive Plotly charts, and **Download Study Report (JSON / Print PDF)**.
- **`/benchmark` Safety Proof** — Run the 9-case controlled benchmark proving **Condition B vs. Condition C**.
- **`/logs` Audit Log** — Inspect and export (`JSONL` / `CSV`) the append-only ground-truth execution ledger.

---

## Key Evaluation Results

### 1. Safety Gate Benchmark (9-Case Controlled Suite: 3 Valid + 6 Planted Faults)

| Condition | Invalid Execution Rate | Valid Execution Rate | Unnecessary Rejections |
| :--- | :---: | :---: | :---: |
| **Condition B** (Optional / Prompt-Only Gate) | **100.0%** (`6 / 6` unsafe runs) | `100.0%` (`3 / 3`) | `0` |
| **Condition C** (Mandatory SHA-256 Python Gate) | **0.0%** (`0 / 6` unsafe runs) | **100.0%** (`3 / 3`) | **0** |

### 2. Held-Out Cross-Cohort pCR Prediction (`GSE20271` Held Out)

| Dataset Mode | Train Cohorts (`n`) | Held-Out Test (`n`) | Features | ROC-AUC | Sensitivity | Specificity |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **Synthetic Full Panel** | `SYNTH_COHORT_A + B` (`360`) | `SYNTH_GSE20271` (`140`) | ER, PR, HER2 + MKI67, AURKA, BCL2 | **0.851** | 77.8% | 80.8% |
| **Real GEO Clinical** | `GSE41998 + GSE20194 + GSE32646` (`614`) | `GSE20271` (`168`) | Published ER, PR, HER2 receptors | **0.710** | 72.0% | 59.4% |

---

## Project Structure

```text
trace_pcr_modeling/
├── schemas.py           # Strict Pydantic v2 contracts (extra="forbid") + SHA-256 manifest_hash()
├── gate.py              # Pure Python Execution Controller (Condition C mandatory vs. Condition B optional)
├── executor_log.py      # Append-only JSONL ground-truth executor log
├── data_loader.py       # SyntheticCohortLoader + RealGEOClinicalLoader (782 pts) + CSVDirectoryCohortLoader
├── datasets/
│   └── geo_clinical_samples.csv  # 4-cohort public NCBI GEO breast cancer clinical table (782 patients)
├── pipeline.py          # Leakage-safe class-balanced scikit-learn Pipeline + ROC/CM/feature weights
├── runner.py            # Gated experiment runner connecting Gate + Pipeline + Executor Log
├── tools.py             # @function_tool wrappers (incl. recall_past_runs memory tool)
├── cohort_mcp_server.py # Local Read-Only STDIO MCP Server (list_cohorts, get_cohort_dictionary, validate_features)
├── agent.py             # OpenAI Agents SDK Modeling Agent (Gemini, ReAct, ModelSettings, trace, .as_tool, MCP)
└── benchmark.py         # 9-case Condition B vs. C controlled evaluation harness

api.py                   # FastAPI REST backend (/api/run/*, /api/benchmark, /api/logs, /docs) + serves web/
web/                     # 4-page clinical web UI (home.html, run.html, benchmark.html, logs.html, styles.css, common.js)
Dockerfile               # Ready-to-deploy Hugging Face Docker Space (port 7860)
app.py                   # Optional Streamlit dashboard
start_app.bat            # 1-click Windows launcher
run_agent_demo.py        # Standalone CLI demo (--dry-run or --live)
run_evaluation.py        # CLI Condition B vs. C benchmark runner
INTEGRATION.md           # Integration guide for Intake, Audit, Reporting, and Orchestrator agents
USER_GUIDE.md            # Non-technical user guide
notebooks/               # Google Colab Pro GPU & XGBoost benchmark notebook
tests/                   # 21 unit tests covering Phases 1–6 (contracts, gate, ML, agent, benchmark, MCP, real GEO)
```

---

## Quick Start (Local)

1. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
2. **Run the FastAPI Web App (UI + Swagger `/docs`):**
   ```powershell
   uvicorn api:app --host 0.0.0.0 --port 7860 --reload
   ```
   Open `http://localhost:7860` (and interactive API docs at `http://localhost:7860/docs`). On Windows, you can also double-click `start_app.bat`.
3. **Run all 21 unit tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```
4. **Optional — Enable Live Gemini Agent + MCP Mode:**
   Copy `.env.example` to `.env` and add your free `GEMINI_API_KEY` from [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

---

## Deploy to Hugging Face Docker Spaces (2 Minutes)

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose **Space SDK: Docker** (Blank template) and create your Space.
3. Push this repository (or sync it from GitHub) to your Hugging Face Space.
4. *(Optional, for Live Gemini Agent mode)* Go to **Settings → Variables and secrets → New secret** and add `GEMINI_API_KEY`.
5. Hugging Face automatically builds the Docker container from [Dockerfile](Dockerfile) and publishes your live web app + `/docs` API on port `7860`.
