// TRDL dashboard client glue. No inline scripts (CSP script-src 'self').
// Adds the per-server CSRF token to every HTMX request (double submit with the cookie).
// Rule editor: line-number gutter synced with the textarea, error/warning marks from
// the diagnostics fragment, and clicking a diagnostic moves the caret to its 1-based line/col.
(function () {
  "use strict";
  function csrfToken() {
    var m = document.querySelector('meta[name="csrf-token"]');
    return m ? m.getAttribute("content") : "";
  }
  document.addEventListener("htmx:configRequest", function (evt) {
    evt.detail.headers["X-CSRF-Token"] = csrfToken();
  });

  function lineSet(attr) {
    var r = document.querySelector("#diagnostics .check-result");
    var out = {};
    ((r && r.getAttribute(attr)) || "").split(",").forEach(function (s) {
      if (s) out[s] = true;
    });
    return out;
  }

  function renderGutter() {
    var ta = document.getElementById("rule-text");
    var g = document.getElementById("gutter");
    if (!ta || !g) return;
    var n = ta.value.split("\n").length;
    var errs = lineSet("data-error-lines");
    var warns = lineSet("data-warning-lines");
    var frag = document.createDocumentFragment();
    for (var i = 1; i <= n; i++) {
      var d = document.createElement("div");
      d.textContent = String(i);
      if (errs[i]) d.className = "gutter-error";
      else if (warns[i]) d.className = "gutter-warning";
      frag.appendChild(d);
    }
    g.replaceChildren(frag);
    g.scrollTop = ta.scrollTop;
  }

  // 1-based (line, col) -> textarea offset. Columns count code points (as the Python lexer).
  function offsetOf(text, line, col) {
    var lines = text.split("\n");
    var off = 0;
    for (var i = 0; i < Math.min(line - 1, lines.length); i++) off += lines[i].length + 1;
    var cur = Array.from(lines[Math.min(line, lines.length) - 1] || "");
    return off + cur.slice(0, Math.max(col - 1, 0)).join("").length;
  }

  function jumpTo(btn) {
    var ta = document.getElementById("rule-text");
    if (!ta) return;
    var line = parseInt(btn.getAttribute("data-line"), 10);
    var col = parseInt(btn.getAttribute("data-col"), 10);
    var endLine = parseInt(btn.getAttribute("data-end-line"), 10) || line;
    var endCol = parseInt(btn.getAttribute("data-end-col"), 10) || col;
    var start = offsetOf(ta.value, line, col);
    var end = endLine === line ? offsetOf(ta.value, line, endCol) : start;
    ta.focus();
    ta.setSelectionRange(start, Math.max(end, start));
    var lh = parseFloat(getComputedStyle(ta).lineHeight) || 18;
    ta.scrollTop = Math.max(0, (line - 3) * lh);
    renderGutter();
  }

  document.addEventListener("click", function (evt) {
    var btn = evt.target.closest && evt.target.closest(".diag-jump");
    if (btn) jumpTo(btn);
  });
  document.addEventListener("input", function (evt) {
    if (evt.target.id === "rule-text") renderGutter();
  });
  document.addEventListener("scroll", function (evt) {
    if (evt.target.id === "rule-text") {
      var g = document.getElementById("gutter");
      if (g) g.scrollTop = evt.target.scrollTop;
    }
  }, true);
  document.addEventListener("htmx:afterSwap", renderGutter);
  document.addEventListener("DOMContentLoaded", renderGutter);
})();
