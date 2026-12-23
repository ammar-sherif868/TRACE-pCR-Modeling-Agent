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

Standalone, deployable **Modeling Agent** for **TRACE-pCR** (*Audit-Gated Cross-Cohort Validation for Breast Cancer Response Prediction*). Built with **FastAPI + bespoke Clinical Web UI** and **OpenAI Agents SDK** (`L5`, `L6`, `L9` course patterns, zero MCP servers touched), ready to deploy on **Hugging Face Docker Spaces**.

---

## Project Structure

```text
trace_pcr_modeling/
├── schemas.py        # Strict Pydantic contracts (ConfigDict extra="forbid") + SHA-256 manifest_hash()
├── gate.py           # Pure Python Execution Controller (Condition C mandatory vs. Condition B optional)
├── executor_log.py   # Append-only JSONL ground-truth executor log
├── data_loader.py    # SyntheticCohortLoader + CSVDirectoryCohortLoader (for real cohorts like GSE20271)
├── pipeline.py       # Leakage-safe class-balanced scikit-learn Pipeline + ROC/CM/feature weights
├── runner.py         # Gated experiment runner connecting Gate + Pipeline + Executor Log
├── tools.py          # @function_tool wrappers (incl. recall_past_runs memory tool)
├── agent.py          # OpenAI Agents SDK Modeling Agent (ReAct, ModelSettings, trace, .as_tool)
└── benchmark.py      # 9-case Condition B vs. C controlled evaluation harness

api.py                # FastAPI REST backend (/api/run/*, /api/benchmark, /api/logs, /docs) + serves web/
web/                  # Non-technical clinical frontend (index.html, styles.css, app.js — Dark & Light)
Dockerfile            # Ready-to-deploy Hugging Face Docker Space (port 7860)
app.py                # Optional Streamlit dashboard
run_agent_demo.py     # Standalone CLI demo (--dry-run or --live)
run_evaluation.py     # CLI Condition B vs. C benchmark runner
INTEGRATION.md        # 1-page integration guide for Intake, Audit, Reporting, and Orchestrator
notebooks/            # Google Colab Pro GPU & benchmark notebook
tests/                # 16 unit tests covering Phases 1–4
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
   Open `http://localhost:7860` (and interactive API docs at `http://localhost:7860/docs`).
3. **Run all unit tests:**
   ```powershell
   python -m unittest discover -s tests -v
   ```
4. **Optional — Live Gemini Agent Mode:**
   Copy `.env.example` to `.env` and add your free `GEMINI_API_KEY` from [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

---

## Deploy to Hugging Face Docker Spaces (2 Minutes)

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space).
2. Choose **Space SDK: Docker** (Blank template) and create your Space.
3. Push this repository (including `Dockerfile`, `README.md`, `api.py`, `requirements.txt`, `trace_pcr_modeling/`, and `web/`) to your Space Git repo.
4. *(Optional, for Live Gemini Agent mode)* Go to **Settings → Variables and secrets → New secret** and add `GEMINI_API_KEY`.
5. Hugging Face automatically builds the Docker container and publishes your live app + `/docs` API on port `7860`.
