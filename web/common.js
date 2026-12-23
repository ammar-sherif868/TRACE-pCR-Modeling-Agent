/* Shared navigation, theme persistence, toast, and helper utilities */

window.TraceUI = (() => {
  function getTheme() {
    return localStorage.getItem("trace_pcr_theme") || "dark";
  }

  function applyTheme(theme) {
    localStorage.setItem("trace_pcr_theme", theme);
    document.documentElement.setAttribute("data-theme", theme);
    const btn = document.getElementById("themeToggle");
    if (btn) btn.textContent = theme === "dark" ? "☀️ Light" : "🌙 Dark";
    window.dispatchEvent(new CustomEvent("trace-theme-change", { detail: { theme } }));
  }

  function initShell(activePage) {
    applyTheme(getTheme());
    const btn = document.getElementById("themeToggle");
    if (btn) {
      btn.addEventListener("click", () => {
        applyTheme(getTheme() === "dark" ? "light" : "dark");
      });
    }
    document.querySelectorAll(".nav-link").forEach((a) => {
      if (a.dataset.page === activePage) a.classList.add("active");
    });
  }

  function showToast(msg) {
    const el = document.getElementById("toast");
    if (!el) return;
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

  function chartTheme() {
    const isLight = getTheme() === "light";
    return {
      fontColor: isLight ? "#0F172A" : "#E2E8F0",
      gridColor: isLight ? "rgba(15, 23, 42, 0.08)" : "rgba(148, 163, 184, 0.16)",
    };
  }

  return { getTheme, applyTheme, initShell, showToast, escapeHtml, chartTheme };
})();
