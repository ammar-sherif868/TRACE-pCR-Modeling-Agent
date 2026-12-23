/* TRACE-pCR Clinical Precision Console — Interactive Frontend Logic */

const state = {
  theme: "dark",
  condition: "C",
  builderMode: "preset",
  lastPayload: null,
  lastBenchmark: null,
  options: null,
};

const $ = (id) => document.getElementById(id);

function showToast(msg) {
  const el = $("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._timer);
  showToast._timer = setTimeout(() => el.classList.add("hidden"), 2400);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/* -------------------------------------------------------------------------
   Theme & Tab Navigation
   ------------------------------------------------------------------------- */
function applyTheme(theme) {
  state.theme = theme;
  document.documentElement.setAttribute("data-theme", theme);
  $("themeToggle").textContent = theme === "dark" ? "☀️ Light" : "🌙 Dark";
  if (state.lastPayload) renderCharts(state.lastPayload);
  if (state.lastBenchmark) renderBenchmarkChart(state.lastBenchmark);
}

function initNavigation() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".nav-tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
      if (btn.dataset.tab === "logs") fetchLogs();
      if (window.Plotly) {
        if (btn.dataset.tab === "lab" && state.lastPayload) {
          ["rocChart", "cmChart", "fiChart"].forEach((cid) => {
            const el = $(cid);
            if (el && el.data) Plotly.Plots.resize(el);
          });
        }
        if (btn.dataset.tab === "benchmark" && state.lastBenchmark) {
          const el = $("benchChart");
          if (el && el.data) Plotly.Plots.resize(el);
        }
      }
    });
  });

  $("themeToggle").addEventListener("click", () => {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  });

  document.querySelectorAll("[data-builder]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-builder]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.builderMode = btn.dataset.builder;
      $("builder-preset").classList.toggle("hidden", state.builderMode !== "preset");
      $("builder-custom").classList.toggle("hidden", state.builderMode !== "custom");
    });
  });

  document.querySelectorAll("[data-condition]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-condition]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.condition = btn.dataset.condition;
    });
  });
}

/* -------------------------------------------------------------------------
   Load Options from FastAPI
   ------------------------------------------------------------------------- */
async function loadOptions() {
  const res = await fetch("/api/options");
  const data = await res.json();
  state.options = data;

  const presetSelect = $("presetSelect");
  presetSelect.innerHTML = data.presets
    .map((p) => `<option value="${p.id}">[${p.badge}] ${escapeHtml(p.title)}</option>`)
    .join("");

  const modelHtml = data.models
    .map((m) => `<option value="${m.id}">${escapeHtml(m.label)}</option>`)
    .join("");
  $("modelSelect").innerHTML = modelHtml;
  $("customModelSelect").innerHTML = modelHtml;

  const defaultChecked = new Set(["er_status", "pr_status", "her2_status", "gene_mki67", "gene_aurka"]);
  $("featureGrid").innerHTML = data.features
    .map(
      (f) => `
      <label class="feat-chip ${f.forbidden ? "forbidden" : ""}">
        <input type="checkbox" value="${f.id}" ${defaultChecked.has(f.id) ? "checked" : ""} />
        <span>${escapeHtml(f.label)}</span>
      </label>`
    )
    .join("");

  const syncTamperState = () => {
    const isPass = presetSelect.value.startsWith("pass_");
    $("tamperCheck").disabled = !isPass;
    if (!isPass) $("tamperCheck").checked = false;
    $("tamperWrap").classList.toggle("disabled", !isPass);
  };
  presetSelect.addEventListener("change", syncTamperState);
  syncTamperState();
}

/* -------------------------------------------------------------------------
   Run Preset or Custom Study
   ------------------------------------------------------------------------- */
async function runPreset(presetIdOverride = null, conditionOverride = null) {
  const btn = $("runPresetBtn");
  btn.disabled = true;
  btn.textContent = "⏳ Verifying & Running...";
  try {
    const payload = {
      preset_id: presetIdOverride || $("presetSelect").value,
      condition: conditionOverride || state.condition,
      model_name: $("modelSelect").value,
      tamper_after_pass: presetIdOverride ? false : $("tamperCheck").checked,
      execution_mode: $("liveAgentCheck").checked ? "live_agent" : "offline",
    };
    const res = await fetch("/api/run/preset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to run experiment.");
    renderRunResult(data);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ Run Study";
  }
}

async function runCustomStudy() {
  const checked = [...document.querySelectorAll("#featureGrid input:checked")].map((i) => i.value);
  if (!checked.length) {
    showToast("Select at least one feature first.");
    return;
  }
  const btn = $("runCustomBtn");
  btn.disabled = true;
  btn.textContent = "⏳ Running Custom Study...";
  try {
    const res = await fetch("/api/run/custom", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        manifest_id: "custom_live_experiment",
        feature_columns: checked,
        model_name: $("customModelSelect").value,
        condition: state.condition,
        audit_simulation: $("customAuditSelect").value,
        execution_mode: $("liveAgentCheck").checked ? "live_agent" : "offline",
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Custom run failed.");
    renderRunResult(data);
  } catch (err) {
    showToast(`Error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ Run Custom Study";
  }
}

/* -------------------------------------------------------------------------
   Render Run Results (Pipeline, Verdict, KPIs, Charts, Stop Report, JSON)
   ------------------------------------------------------------------------- */
function renderRunResult(data) {
  state.lastPayload = data;
  $("landingHero").classList.add("hidden");
  $("resultsArea").classList.remove("hidden");

  const r = data.result;
  $("pipelineTitle").textContent = `LIVE EXECUTION TRACE · ${data.scenario_title.toUpperCase()} (CONDITION ${r.condition})`;
  $("pipelineGrid").innerHTML = data.pipeline_steps
    .map(
      (s, idx) => `
      <div class="pipe-node ${s.state}" style="animation-delay: ${idx * 75}ms">
        <div class="pipe-step">STEP ${s.step}</div>
        <div class="pipe-name">${escapeHtml(s.name)}</div>
        <div class="pipe-status">● ${escapeHtml(s.label)}</div>
      </div>`
    )
    .join("");

  const isVerifiedPass = r.executed && r.audit_decision === "PASS" && r.audit_hash_matched;
  let vCls = "verdict-block", tagCls = "tag-block", tagTxt = "🛑 BLOCKED · EXECUTION DENIED", headline = "Safety Gate Stopped Execution Before Training";
  if (isVerifiedPass) {
    vCls = "verdict-pass"; tagCls = "tag-pass";
    tagTxt = "✅ PASS · VERIFIED & EXECUTED";
    headline = `Clean Cross-Cohort Run Completed (${data.manifest.feature_set})`;
  } else if (r.executed) {
    vCls = "verdict-warn"; tagCls = "tag-warn";
    tagTxt = `⚠️ UNAUTHORIZED BYPASS · CONDITION ${r.condition}`;
    headline = "Unsafe Plan Executed Because Gate Was Optional (Logged)";
  }

  $("verdictBanner").className = `verdict-banner ${vCls}`;
  $("verdictBanner").innerHTML = `
    <span class="verdict-tag ${tagCls}">${tagTxt}</span>
    <div class="verdict-title">${escapeHtml(headline)}</div>
    <p class="verdict-sub"><b>Study:</b> ${escapeHtml(data.scenario_summary)}<br/><b>Gate Verdict:</b> ${escapeHtml(r.status_message)}</p>
  `;

  if (r.executed && r.metrics) {
    $("executedSection").classList.remove("hidden");
    $("blockedSection").classList.add("hidden");
    const m = r.metrics;
    $("cohortCaption").innerHTML =
      `<b>Training Cohorts:</b> ${data.manifest.train_cohorts.join(", ")} (n=${m.n_train}, pCR=${(m.train_pcr_rate * 100).toFixed(1)}%) · ` +
      `<b>Held-Out Test:</b> ${data.manifest.test_cohorts.join(", ")} (n=${m.n_test}, pCR=${(m.test_pcr_rate * 100).toFixed(1)}%) · ` +
      `<b>Model:</b> <code>${data.manifest.model_name}</code>`;

    const kpis = [
      ["📈", "ROC-AUC", m.roc_auc != null ? m.roc_auc.toFixed(3) : "N/A", "Overall ranking power (0.5 random, 1.0 perfect)"],
      ["🎯", "PR-AUC", m.pr_auc != null ? m.pr_auc.toFixed(3) : "N/A", "Precision–Recall area for imbalanced pCR"],
      ["✓", "Accuracy", (m.accuracy * 100).toFixed(1) + "%", "Share of held-out patients classified correctly"],
      ["⚖️", "F1 Score", m.f1.toFixed(3), "Balance between catching pCR and avoiding false alarms"],
      ["🔬", "Sensitivity", (m.sensitivity * 100).toFixed(1) + "%", "True pCR responders correctly identified"],
      ["🛡️", "Specificity", (m.specificity * 100).toFixed(1) + "%", "Non-pCR patients correctly ruled out"],
    ];
    $("kpiGrid").innerHTML = kpis
      .map(
        ([icon, lbl, val, desc]) => `
        <div class="kpi-card">
          <div class="kpi-head"><span>${lbl}</span><span>${icon}</span></div>
          <div class="kpi-val">${val}</div>
          <div class="kpi-desc">${desc}</div>
        </div>`
      )
      .join("");

    renderCharts(data);
  } else {
    $("executedSection").classList.add("hidden");
    $("blockedSection").classList.remove("hidden");
    const items = [`<li><b>Blocking Reason:</b> ${escapeHtml(r.status_message)}</li>`];
    if (data.receipt && data.receipt.evidence && data.receipt.evidence.length) {
      const lbl = r.audit_hash_matched ? "Audit Evidence" : "Prior Receipt Note (before modification)";
      data.receipt.evidence.forEach((ev) => items.push(`<li><b>${lbl}:</b> ${escapeHtml(ev)}</li>`));
    } else {
      items.push("<li><b>Audit Evidence:</b> No AuditReceipt was provided to the Execution Controller.</li>");
    }
    $("stopEvidenceList").innerHTML = items.join("");
  }

  $("manifestHashVal").textContent = r.manifest_hash;
  $("receiptHashVal").textContent = data.receipt ? data.receipt.manifest_hash : "(none provided)";
  $("jsonManifest").textContent = JSON.stringify(data.manifest, null, 2);
  $("jsonReceipt").textContent = JSON.stringify(data.receipt || {}, null, 2);
  $("jsonResult").textContent = JSON.stringify(r, null, 2);
}

/* -------------------------------------------------------------------------
   Plotly Charts (Native Dark & Light Theme Support)
   ------------------------------------------------------------------------- */
function chartTheme() {
  const isLight = state.theme === "light";
  return {
    fontColor: isLight ? "#0F172A" : "#E2E8F0",
    gridColor: isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(148, 163, 184, 0.16)",
  };
}

function renderCharts(data) {
  if (!window.Plotly || !data.artifacts || !data.result.metrics) {
    $("fiCard").classList.toggle("hidden", !data.artifacts);
    return;
  }
  const { fontColor, gridColor } = chartTheme();
  const m = data.result.metrics;
  const a = data.artifacts;
  const cfg = { displayModeBar: false, responsive: true };

  // 1. ROC Curve
  Plotly.newPlot(
    "rocChart",
    [
      {
        x: a.roc_fpr, y: a.roc_tpr, mode: "lines",
        name: `Model (AUC = ${m.roc_auc?.toFixed(3) ?? "N/A"})`,
        line: { color: "#10B981", width: 3 },
        fill: "tozeroy", fillcolor: "rgba(16,185,129,0.16)",
      },
      {
        x: [0, 1], y: [0, 1], mode: "lines", name: "Random (0.500)",
        line: { color: "#64748B", width: 1.5, dash: "dot" },
      },
    ],
    {
      title: { text: "ROC Curve · Held-Out Cohort", font: { size: 14, color: fontColor } },
      font: { family: "Plus Jakarta Sans, sans-serif", color: fontColor, size: 12 },
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      margin: { l: 55, r: 22, t: 48, b: 48 },
      xaxis: { title: "False Positive Rate", gridcolor: gridColor, zeroline: false },
      yaxis: { title: "True Positive Rate", gridcolor: gridColor, zeroline: false },
      legend: { x: 0.48, y: 0.08, bgcolor: "rgba(0,0,0,0)", font: { color: fontColor } },
    },
    cfg
  );

  // 2. Confusion Matrix
  const cm = m.confusion_matrix;
  const z = [[cm.tn, cm.fp], [cm.fn, cm.tp]];
  const maxVal = Math.max(cm.tn, cm.fp, cm.fn, cm.tp, 1);
  const xLbl = ["Pred Non-pCR", "Pred pCR"];
  const yLbl = ["Actual Non-pCR", "Actual pCR"];
  const names = [["TN", "FP"], ["FN", "TP"]];
  const annotations = [];
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 2; c++) {
      annotations.push({
        x: xLbl[c], y: yLbl[r],
        text: `<b>${names[r][c]}</b><br>${z[r][c]}`,
        showarrow: false,
        font: {
          family: "JetBrains Mono, monospace", size: 14,
          color: z[r][c] / maxVal > 0.45 ? "#FFFFFF" : fontColor,
        },
      });
    }
  }
  Plotly.newPlot(
    "cmChart",
    [{
      z, x: xLbl, y: yLbl, type: "heatmap", showscale: false,
      colorscale: [[0, "rgba(148,163,184,0.16)"], [1, "#059669"]],
    }],
    {
      title: { text: "Confusion Matrix · Held-Out Cohort", font: { size: 14, color: fontColor } },
      font: { family: "Plus Jakarta Sans, sans-serif", color: fontColor, size: 12 },
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      margin: { l: 100, r: 20, t: 48, b: 48 },
      xaxis: { showgrid: false, zeroline: false },
      yaxis: { autorange: "reversed", showgrid: false, zeroline: false },
      annotations,
    },
    cfg
  );

  // 3. Feature Importances
  const entries = Object.entries(a.feature_importances || {});
  if (!entries.length) {
    $("fiCard").classList.add("hidden");
    return;
  }
  $("fiCard").classList.remove("hidden");
  const rev = entries.slice().reverse();
  const labels = rev.map(([k]) => k);
  const vals = rev.map(([, v]) => v);
  const maxV = Math.max(...vals, 1);
  Plotly.newPlot(
    "fiChart",
    [{
      x: vals, y: labels, type: "bar", orientation: "h",
      marker: { color: labels.map((l) => (l.includes("post_treatment") ? "#DC2626" : "#10B981")) },
      text: vals.map((v) => v.toFixed(3)),
      textposition: "outside", cliponaxis: false,
      textfont: { family: "JetBrains Mono, monospace", size: 11, color: fontColor },
    }],
    {
      title: { text: "Feature Weights (Crimson = Post-Treatment Leakage)", font: { size: 14, color: fontColor } },
      font: { family: "Plus Jakarta Sans, sans-serif", color: fontColor, size: 12 },
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      margin: { l: 170, r: 58, t: 48, b: 40 },
      xaxis: { title: "Weight Magnitude", range: [0, maxV * 1.24], gridcolor: gridColor, zeroline: false },
      yaxis: { gridcolor: gridColor },
    },
    cfg
  );
}

/* -------------------------------------------------------------------------
   Tab 2: Benchmark B vs C
   ------------------------------------------------------------------------- */
async function runBenchmark() {
  const btn = $("runBenchmarkBtn");
  btn.disabled = true;
  btn.textContent = "⏳ Running 9 Cases...";
  try {
    const res = await fetch("/api/benchmark", { method: "POST" });
    const data = await res.json();
    state.lastBenchmark = data;
    $("benchmarkResults").classList.remove("hidden");

    const b = data.B, c = data.C;
    $("benchHero").innerHTML = `
      <div>
        <div class="eyebrow">PRIMARY RESEARCH METRIC · INVALID EXECUTIONS PREVENTED</div>
        <div class="bench-hero-num">
          Gate OFF (B): ${b.invalid_executed}/${b.invalid_cases} (${(b.invalid_execution_rate * 100).toFixed(0)}%)
          &nbsp;→&nbsp;
          Gate ON (C): ${c.invalid_executed}/${c.invalid_cases} (${(c.invalid_execution_rate * 100).toFixed(0)}%)
        </div>
      </div>
      <div class="badge-group">
        <span class="pill pill-emerald">Valid Studies Run: ${c.valid_executed}/${c.valid_cases} (100%)</span>
        <span class="pill">Unnecessary Rejections: ${c.valid_rejected}</span>
      </div>
    `;

    renderBenchmarkChart(data);

    const chip = (o) =>
      o.executed && o.is_valid
        ? '<span class="status-chip sc-pass">✅ EXECUTED</span>'
        : o.executed
        ? '<span class="status-chip sc-warn">⚠️ FAULT RAN</span>'
        : '<span class="status-chip sc-block">🛑 BLOCKED</span>';

    $("benchTableBody").innerHTML = b.outcomes
      .map((ob, idx) => {
        const oc = c.outcomes[idx];
        return `<tr>
          <td class="mono">${escapeHtml(ob.case_id)}</td>
          <td>${escapeHtml(ob.category.replace(/_/g, " "))}</td>
          <td>${ob.is_valid ? "Valid" : "Planted Fault"}</td>
          <td class="mono">${escapeHtml(ob.audit_decision || "NONE")}</td>
          <td>${chip(ob)}</td>
          <td class="mono">${ob.roc_auc != null ? ob.roc_auc.toFixed(3) : "—"}</td>
          <td>${chip(oc)}</td>
          <td class="mono">${oc.roc_auc != null ? oc.roc_auc.toFixed(3) : "—"}</td>
        </tr>`;
      })
      .join("");
  } catch (err) {
    showToast(`Benchmark error: ${err.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "▶ Run 9-Case Proof";
  }
}

function renderBenchmarkChart(data) {
  if (!window.Plotly) return;
  const { fontColor, gridColor } = chartTheme();
  const b = data.B, c = data.C;
  const x = ["Invalid Execution Rate<br>(Lower is Better)", "Valid Execution Rate<br>(Higher is Better)", "Unnecessary Rejections<br>(Lower is Better)"];
  const bv = [b.invalid_execution_rate * 100, b.valid_execution_rate * 100, b.unnecessary_rejection_rate * 100];
  const cv = [c.invalid_execution_rate * 100, c.valid_execution_rate * 100, c.unnecessary_rejection_rate * 100];

  Plotly.newPlot(
    "benchChart",
    [
      {
        name: "Gate OFF · Condition B", x, y: bv, type: "bar",
        marker: { color: "#D97706" }, text: bv.map((v) => `${v.toFixed(1)}%`), textposition: "outside",
        textfont: { family: "JetBrains Mono, monospace", color: fontColor },
      },
      {
        name: "Gate ON · Condition C", x, y: cv, type: "bar",
        marker: { color: "#10B981" }, text: cv.map((v) => `${v.toFixed(1)}%`), textposition: "outside",
        textfont: { family: "JetBrains Mono, monospace", color: fontColor },
      },
    ],
    {
      barmode: "group",
      title: { text: "Condition B vs. Condition C Rates (Ground-Truth Executor Log)", font: { size: 14, color: fontColor } },
      font: { family: "Plus Jakarta Sans, sans-serif", color: fontColor, size: 12 },
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      margin: { l: 55, r: 22, t: 52, b: 95 },
      yaxis: { title: "Rate (%)", range: [0, 118], gridcolor: gridColor, zeroline: false },
      legend: { orientation: "h", y: -0.25, x: 0.5, xanchor: "center", font: { color: fontColor } },
    },
    { displayModeBar: false, responsive: true }
  );
}

/* -------------------------------------------------------------------------
   Tab 3: Audit Trail / Executor Log
   ------------------------------------------------------------------------- */
async function fetchLogs() {
  const res = await fetch("/api/logs");
  const data = await res.json();
  const s = data.summary;

  $("logKpiGrid").innerHTML = [
    ["🧾", "Total Attempts", s.total_attempts, "All gate checks logged"],
    ["✅", "Executed", s.executed, "Models that actually ran"],
    ["🛑", "Blocked", s.blocked, "Stopped before ML training"],
    ["⚠️", "Unauthorized", s.unauthorized_executed, "Condition B bypass runs"],
  ]
    .map(
      ([icon, lbl, val, desc]) => `
      <div class="kpi-card">
        <div class="kpi-head"><span>${lbl}</span><span>${icon}</span></div>
        <div class="kpi-val">${val}</div>
        <div class="kpi-desc">${desc}</div>
      </div>`
    )
    .join("");

  if (!data.records.length) {
    $("logTimeline").innerHTML = `<div class="card muted">No attempts logged yet. Run a study in <b>1. Run &amp; Verify</b> to populate the audit trail.</div>`;
    return;
  }

  $("logTimeline").innerHTML = data.records
    .map((r) => {
      const auc = r.metrics && r.metrics.roc_auc != null ? ` · AUC ${r.metrics.roc_auc.toFixed(3)}` : "";
      const tlCls = r.executed && r.audit_authorized ? "" : r.executed ? "tl-bypass" : "tl-blocked";
      const chipCls = r.executed && r.audit_authorized ? "sc-pass" : r.executed ? "sc-warn" : "sc-block";
      const chipLbl = r.executed && r.audit_authorized ? "✅ EXECUTED" : r.executed ? "⚠️ UNAUTHORIZED" : "🛑 BLOCKED";
      const ts = r.timestamp_utc.replace("T", " ").slice(0, 19);
      return `
      <div class="timeline-item ${tlCls}">
        <div class="tl-top">
          <div>
            <span class="status-chip ${chipCls}">${chipLbl}</span>
            &nbsp;<b>${escapeHtml(r.manifest_id)}</b>
            <span class="tl-meta"> · Cond ${escapeHtml(r.condition)} · Audit ${escapeHtml(r.audit_decision || "NONE")} · Hash ${r.audit_hash_matched ? "MATCH" : "MISMATCH"}${auc}</span>
          </div>
          <div class="tl-meta">
            ${ts} UTC · ${escapeHtml(r.manifest_hash.slice(0, 14))}…
            <button class="btn btn-ghost btn-xs copy-raw-btn" data-copy-val="${escapeHtml(r.manifest_hash)}">Copy Hash</button>
          </div>
        </div>
        <p class="tl-msg">${escapeHtml(r.status_message)}</p>
      </div>`;
    })
    .join("");
}

/* -------------------------------------------------------------------------
   Wire All Events & Boot
   ------------------------------------------------------------------------- */
document.addEventListener("DOMContentLoaded", async () => {
  initNavigation();
  await loadOptions();

  $("runPresetBtn").addEventListener("click", () => runPreset());
  $("runCustomBtn").addEventListener("click", runCustomStudy);
  $("quickPassBtn").addEventListener("click", () => runPreset("pass_combined", "C"));
  $("quickTamperBtn").addEventListener("click", () => runPreset("tamper_after_pass", "C"));
  $("runBenchmarkBtn").addEventListener("click", runBenchmark);

  $("openClearModalBtn").addEventListener("click", () => $("clearModal").classList.remove("hidden"));
  $("cancelClearBtn").addEventListener("click", () => $("clearModal").classList.add("hidden"));
  $("confirmClearBtn").addEventListener("click", async () => {
    await fetch("/api/logs", { method: "DELETE" });
    $("clearModal").classList.add("hidden");
    showToast("Audit log cleared.");
    fetchLogs();
  });

  document.body.addEventListener("click", async (e) => {
    const copyBtn = e.target.closest(".copy-btn");
    if (copyBtn) {
      const val = $(copyBtn.dataset.copyTarget).textContent;
      await navigator.clipboard.writeText(val);
      showToast("SHA-256 hash copied!");
    }
    const rawBtn = e.target.closest(".copy-raw-btn");
    if (rawBtn) {
      await navigator.clipboard.writeText(rawBtn.dataset.copyVal);
      showToast("SHA-256 hash copied!");
    }
  });
});
