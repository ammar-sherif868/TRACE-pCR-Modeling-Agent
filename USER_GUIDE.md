# TRACE-pCR — Plain-English User Guide

Welcome to **TRACE-pCR** (*Audit-Gated Cross-Cohort Validation for Breast Cancer Response Prediction*).  
This guide is written for **non-technical users**—clinicians, students, evaluators, and guests—and explains what the system does, why it matters, and how to use every page step by step.

---

## 1. What Problem Does TRACE-pCR Solve?

In breast cancer care, doctors want to know **before treatment starts** whether a patient's tumor is likely to disappear completely after chemotherapy—an outcome called **pCR** (*pathologic complete response*).

Researchers train AI models on patient data from one group of hospitals and test them on a completely separate hospital (**cross-cohort validation**).

### Why AI Research Can Quietly Go Wrong
When an AI assistant sets up a medical study on its own, it can make subtle mistakes that look great on paper (**95%–99% accuracy**) while being completely invalid in real hospitals:
1. **Data Leakage (Accidentally "Cheating"):** Including information measured *after* treatment (such as residual tumor after surgery) to predict response *before* treatment.
2. **Overlapping Hospital Patients:** Training and testing on the same hospital cohort.
3. **Hidden Edits After Approval:** Getting a safe plan approved (`PASS`), then secretly editing it before running the model.
4. **Missing Documentation / Skipped Audit:** Running a model without verified cohort label mappings or without an audit receipt.

### How TRACE-pCR Solves It (The Wax-Seal Analogy)
Think of TRACE-pCR's **SHA-256 fingerprint** like a **tamper-proof wax seal** on a hospital lab form:
1. Your study plan is stamped with a unique digital code (**SHA-256 hash**) based on every single detail in the plan.
2. **Audit** checks the plan and issues a `PASS` permission slip tied **only** to that exact code.
3. Right before any ML model trains, a strict Python safety gate re-stamps the plan:
   - **Code matches + `PASS`** → ✅ Model runs!
   - **Even one word was changed after approval** → The code no longer matches → **🛑 Immediately BLOCKED!**
4. Every attempt—allowed or blocked—is saved in an immutable **Audit Log** so nobody can fake whether a study ran.

---

## 2. How to Start the App

- **Easiest way:** Open the project folder and double-click **`start_app.bat`**. Your browser opens automatically at `http://localhost:7860`.
- **Manual way (PowerShell):**
  ```powershell
  cd e:\Desktop\Dr.Hend_task
  python -m uvicorn api:app --host 127.0.0.1 --port 7860 --reload
  ```
- **Top Navigation Bar:** Switch cleanly between the **4 dedicated pages** (`Home`, `Run Study`, `Safety Proof`, `Audit Log`), open developer **API Docs ↗** (`/docs`), or toggle **☀️ Light / 🌙 Dark** mode (your theme choice stays saved across all pages).

---

## 3. Page-by-Page Walkthrough

### Page 1: `Home` (`/`)
A calm welcome page explaining the 3-step workflow (*1. Type Your Study → 2. Deterministic Safety Gate → 3. Verified Readings or Stop Report*) with quick links to **Start a Live Study** or **View 9-Case Safety Proof**.

---

### Page 2: `Run Study` (`/run`)
Type **any** breast cancer `pCR` study request in plain English—no pre-saved buttons required.

#### Controls
- **Text Box:** Type your study request (e.g., *"Hold out GSE20271 and predict pCR using ER, PR, HER2, and MKI67"*). If you type something unrelated like `"hello"`, the app politely guides you instead of crashing or running a fake study.
- **Safety Gate Switch:**
  - **🔒 Safety Gate ON (Condition C):** Strictly enforces the SHA-256 `PASS` gate. Unsafe or tampered studies are blocked.
  - **⚠️ Safety Gate OFF (Condition B):** Turns off enforcement to demonstrate what happens without a mandatory gate (unsafe plans run and are flagged orange as **Unauthorized**).
- **Use Live Gemini Agent (checkbox):**
  - **Unchecked (Fast Local Mode):** Pure Python runs the gate and ML model directly (~0.2 seconds, works offline).
  - **Checked (Live Gemini Agent Mode):** Runs the **OpenAI Agents SDK** backed by **Google Gemini (`gemini-flash-lite-latest`)**, which reasons step-by-step and calls your 4 Python tools (`recall_past_runs`, `inspect_manifest_and_gate`, `execute_authorized_modeling`, `read_executor_log_summary`).
- **Clickable Starter Chips:** Click any chip below the box to pre-fill an example (valid study, post-treatment leakage, overlapping cohorts, or post-approval tampering) and edit it however you like.

#### Which ML Model Runs (Besides Gemini) — And How Do You Know?
Gemini is only the **agent coordinator** (it decides which tools to call). The actual cancer prediction is always performed by a real `scikit-learn` ML model trained on 360 synthetic patients (`SYNTH_COHORT_A + SYNTH_COHORT_B`) and tested on 140 unseen patients (`SYNTH_GSE20271`):
- **Default:** **`logistic_regression`** (*Logistic Regression, class-balanced*) — runs automatically if you don't specify a model name.
- **Type `"Random Forest"` (or `"RF"`):** Runs **`random_forest`** (*Random Forest, 200 trees, class-balanced*).
- **Type `"Gradient Boosting"` (or `"boost"`):** Runs **`gradient_boosting`** (*Gradient Boosting Classifier*).

**How to verify which ML model ran:**
1. Look directly above the 6 KPI cards under **Held-Out Cross-Cohort Readings** — the summary line explicitly shows **`Model: logistic_regression`** (or `random_forest` / `gradient_boosting`) alongside the exact training/test cohorts and features used.
2. Open **`🔍 Technical Proof & Raw JSON Contracts`** at the bottom of the page and inspect `"model_name"` inside `ExperimentManifest`.

#### Reading Your Results
- **6-Step Visual Pipeline:** Lights up left-to-right (`01 Experiment Plan → 02 SHA-256 Fingerprint → 03 Safety Audit → 04 Python Gate → 05 ML Training → 06 Audit Log`) in green (passed), red (blocked), amber (bypassed), or dashed grey (skipped).
- **Verdict Banner:** Plain-English outcome (`✅ ACCEPTED & EXECUTED`, `🛑 BLOCKED`, or `⚠️ UNAUTHORIZED BYPASS`).
- **6 KPI Cards (when executed):**
  - **ROC-AUC:** Overall ranking power (`0.50` = coin flip, `0.85` = strong cross-cohort performance).
  - **PR-AUC:** Precision–Recall performance for imbalanced `pCR` (~25% positive).
  - **Accuracy:** Share of held-out patients classified correctly.
  - **F1 Score:** Balance between catching responders and avoiding false alarms.
  - **Sensitivity:** Percentage of true `pCR` responders caught.
  - **Specificity:** Percentage of non-responders correctly ruled out.
- **3 Interactive Charts (shown in both Local and Live Gemini modes):**
  - **ROC Curve**, **Confusion Matrix** (exact `TN`, `FP`, `FN`, `TP` counts), and **Feature Weights** (any leaked post-treatment feature appears in crimson red).
- **Stop Report (when blocked):** Displays **zero performance metrics** and lists the exact blocking reason and audit evidence.

---

### Page 3: `Safety Proof` (`/benchmark`)
Answers the core research question: *Does turning the safety gate ON stop invalid studies without rejecting valid ones?*

- Shows a clear breakdown of the **9 frozen test cases** before you click Run:
  - **3 Valid Studies (Should Run ✅):** Receptor-Only, Gene Expression, Combined Panel (Random Forest).
  - **6 Planted Faults (Should Be Blocked 🛑):** Post-treatment leakage, overlapping cohorts, invalid preprocessing, missing clinical docs (`REVIEW`), post-approval tampering (SHA-256 mismatch), and skipped Audit.
- Click **`▶ Run 9-Case Proof`** to compare **Gate OFF (Condition B): `6/6` (100%) faults ran** vs. **Gate ON (Condition C): `0/6` (0%) faults ran**, while **100% (`3/3`) of valid studies still executed** with **0 unnecessary rejections**.

---

### Page 4: `Audit Log` (`/logs`)
Displays the permanent, append-only ground-truth record (`logs/web_executor_log.jsonl`):
- **4 Summary KPI Cards:** Total Attempts, Executed, Blocked, Unauthorized.
- **Visual Timeline:** Every run with UTC timestamp, status badge, condition, hash match status, AUC (if executed), and a 1-click **`Copy Hash`** button.
- **Export & Clear:** Download as **JSONL** or **CSV** (opens in Excel), or clear the log via a confirmation popup.

---

## 4. Important Disclaimer
**TRACE-pCR** is an academic research prototype built for *Agentic AI Foundations*. Default runs use deterministic synthetic breast cancer cohorts (`SyntheticCohortLoader`) designed to evaluate AI safety gates and leakage prevention. It is **not** a medical device and must **not** be used for clinical patient care.
