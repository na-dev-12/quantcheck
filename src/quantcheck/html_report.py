"""Self-contained interactive HTML report generator (no external scripts or styles; values are HTML-escaped)."""

from __future__ import annotations

import html
import json
import shlex
from pathlib import Path
from typing import Any

from . import __version__

_MAX_EMBEDDED_ANOMALY_ROWS = 2000
_ANOMALY_KINDS: tuple[str, ...] = ("nonfinite", "invalid", "zero", "subnormal", "constant")


def _repro_cmd(subcmd: str, target: str) -> str:
    """Build a shell-safe CLI command string for copy-to-clipboard buttons."""
    quoted = shlex.quote(target)
    if target.startswith("-"):
        return f"quantcheck {subcmd} -- {quoted}"
    return f"quantcheck {subcmd} {quoted}"


def _fmt_skip_pct(
    bytes_dl: int | None,
    total_bytes: int | None,
    frac: float | None = None,
    *,
    decimals: int = 2,
) -> str | None:
    """Format clamped [0, 100]% byte-skip percentage, using '>99.99%' when <100% with bytes_dl > 0 rounds up."""
    if frac is None:
        if bytes_dl is None or not total_bytes or total_bytes <= 0:
            return None
        frac = bytes_dl / total_bytes
    skip = max(0.0, min(100.0, (1.0 - frac) * 100.0))
    rendered = f"{skip:.{decimals}f}%"
    full = f"{100.0:.{decimals}f}%"
    downloaded_nonzero = (bytes_dl is not None and bytes_dl > 0) or frac > 0.0
    if downloaded_nonzero and rendered == full:
        cap = 100.0 - (10.0 ** (-decimals))
        return f">{cap:.{decimals}f}%"
    return rendered


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _safe_json_embed(obj: Any) -> str:
    """Serialize JSON safely for embedding inside a <script type='application/json'> element."""
    raw = json.dumps(obj, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _fmt_bytes(n: int | None) -> str:
    if n is None:
        return "—"
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f} GB"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f} MB"
    if n >= 1_000:
        return f"{n / 1_000:.1f} KB"
    return f"{n:,} B"


def _fmt_int(n: Any) -> str:
    if n is None:
        return "—"
    if isinstance(n, bool):
        return "yes" if n else "no"
    if isinstance(n, (int, float)):
        return f"{int(n):,}"
    return str(n)


def _status_cls(status: str | None) -> str:
    s = str(status or "ERROR").upper()
    if s == "PASS":
        return "st-pass"
    if s == "PASS_PARTIAL":
        return "st-partial"
    if s == "WARN":
        return "st-warn"
    if s in ("FAIL", "ERROR", "UNSUPPORTED"):
        return "st-fail"
    return "st-neutral"


def _badge(status: str | None) -> str:
    s = str(status or "UNKNOWN")
    return f'<span class="badge {_status_cls(s)}">{_esc(s)}</span>'


def _short_target(target: str) -> str:
    if target.startswith(("hf://", "http://", "https://")):
        return target
    return Path(target).name or target


def _quant_family_label(report: dict[str, Any]) -> str:
    fmt = str(report.get("format") or "")
    qc = report.get("quant_config_detected") or {}
    detected = qc.get("detected") if isinstance(qc, dict) else []
    s = report.get("summary") or {}
    dtypes = s.get("dtype_counts") or {}
    if isinstance(detected, list) and "nvfp4_ue4m3" in detected:
        return "NVFP4"
    if isinstance(detected, list) and "mxfp4_e8m0" in detected:
        return "MXFP4"
    if fmt == "gguf_remote":
        return "GGUF Remote"
    if fmt == "gguf":
        if "NVFP4" in dtypes:
            return "GGUF NVFP4"
        if "MXFP4" in dtypes:
            return "GGUF MXFP4"
        return "GGUF"
    if "F8_E4M3" in dtypes or "F8_E5M2" in dtypes:
        return "FP8"
    if "U32" in dtypes and (s.get("scale_elements") or 0) > 0:
        bits = qc.get("bits") if isinstance(qc, dict) else None
        if isinstance(bits, int) and not isinstance(bits, bool) and bits > 0:
            return f"MLX {bits}-bit"
        if (s.get("checked_4bit_groups") or 0) > 0:
            return "MLX 4-bit"
        return "MLX affine"
    return fmt or "checkpoint"


def _select_embedded_anomalies(
    rows: list[dict[str, Any]],
    limit: int = _MAX_EMBEDDED_ANOMALY_ROWS,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Select up to `limit` anomaly rows using fair water-filling per category so no category is starved."""
    by_kind: dict[str, list[dict[str, Any]]] = {k: [] for k in _ANOMALY_KINDS}
    for r in rows:
        k = r.get("kind", "")
        if k in by_kind:
            by_kind[k].append(r)

    if len(rows) <= limit:
        return list(rows), {k: len(by_kind[k]) for k in _ANOMALY_KINDS}

    alloc: dict[str, int] = {k: 0 for k in _ANOMALY_KINDS}
    pending = [k for k in _ANOMALY_KINDS if by_kind[k]]
    remaining = limit
    while pending and remaining > 0:
        share = max(1, remaining // len(pending))
        fit = [k for k in pending if len(by_kind[k]) <= share]
        if not fit:
            base, rem = divmod(remaining, len(pending))
            for idx, k in enumerate(pending):
                alloc[k] = min(len(by_kind[k]), base + (1 if idx < rem else 0))
            remaining = 0
            break
        for k in fit:
            alloc[k] = len(by_kind[k])
            remaining -= alloc[k]
        pending = [k for k in pending if k not in fit]

    selected: list[dict[str, Any]] = []
    for k in _ANOMALY_KINDS:
        selected.extend(by_kind[k][: alloc[k]])
    return selected, alloc


def _collect_anomalies(weights_report: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    counts = {
        "nonfinite": 0,
        "invalid": 0,
        "zero": 0,
        "subnormal": 0,
        "constant": 0,
    }

    for name, d in (weights_report.get("nonfinite_detail") or {}).items():
        counts["nonfinite"] += 1
        cnt = int(d.get("nonfinite", 0))
        sz = int(d.get("size", 0))
        detail = f"nan={d.get('nan', 0):,}, +inf={d.get('pos_inf', 0):,}, -inf={d.get('neg_inf', 0):,}"
        if d.get("ggml_type"):
            detail += f" ({d['ggml_type']})"
        rows.append({"kind": "nonfinite", "tensor": name, "count": cnt, "size": sz, "detail": detail})

    for name, d in (weights_report.get("invalid_scale_detail") or {}).items():
        counts["invalid"] += 1
        cnt = int(d.get("invalid_sign_scales", 0))
        sz = int(d.get("size", 0))
        fmt = d.get("format") or d.get("ggml_type") or "UE4M3"
        rows.append({"kind": "invalid", "tensor": name, "count": cnt, "size": sz, "detail": f"sign-bit set ({fmt})"})

    for name, d in (weights_report.get("zero_scale_detail") or {}).items():
        counts["zero"] += 1
        cnt = int(d.get("zero", 0))
        sz = int(d.get("size", 0))
        detail = "exact-zero scale" + (f" ({d['ggml_type']})" if d.get("ggml_type") else "")
        rows.append({"kind": "zero", "tensor": name, "count": cnt, "size": sz, "detail": detail})

    for name, d in (weights_report.get("subnormal_scale_detail") or {}).items():
        counts["subnormal"] += 1
        cnt = int(d.get("subnormal", 0))
        sz = int(d.get("size", 0))
        detail = "finite subnormal scale" + (f" ({d['ggml_type']})" if d.get("ggml_type") else "")
        rows.append({"kind": "subnormal", "tensor": name, "count": cnt, "size": sz, "detail": detail})

    for name, d in (weights_report.get("constant_group_detail") or {}).items():
        counts["constant"] += 1
        nz = int(d.get("nonzero_constant_groups", 0))
        az = int(d.get("all_zero_groups", 0))
        tg = int(d.get("total_groups", 0))
        rows.append(
            {
                "kind": "constant",
                "tensor": name,
                "count": nz + az,
                "size": tg,
                "detail": f"nonzero_dead={nz:,}, all_zero={az:,}",
            }
        )

    severity_rank = {"nonfinite": 0, "invalid": 1, "zero": 2, "subnormal": 3, "constant": 4}
    rows.sort(key=lambda r: (severity_rank.get(r["kind"], 9), -r["count"], r["tensor"]))
    return rows, counts


_CSS = """
:root {
  --bg: #f8fafc;
  --surface: #ffffff;
  --surface-alt: #f1f5f9;
  --border: #e2e8f0;
  --border-strong: #cbd5e1;
  --text: #0f172a;
  --muted: #475569;
  --accent: #0f766e;
  --accent-soft: #ccfbf1;
  --bar-bg: #e2e8f0;
  --bar-fill: #0f766e;
  --pass-fg: #065f46; --pass-bg: #d1fae5; --pass-bd: #a7f3d0;
  --part-fg: #075985; --part-bg: #e0f2fe; --part-bd: #bae6fd;
  --warn-fg: #92400e; --warn-bg: #fef3c7; --warn-bd: #fde68a;
  --fail-fg: #991b1b; --fail-bg: #fee2e2; --fail-bd: #fecaca;
  --neut-fg: #334155; --neut-bg: #e2e8f0; --neut-bd: #cbd5e1;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace;
  --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #0b1120;
    --surface: #111827;
    --surface-alt: #1e293b;
    --border: #1f2937;
    --border-strong: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #2dd4bf;
    --accent-soft: #134e4a;
    --bar-bg: #1f2937;
    --bar-fill: #14b8a6;
    --pass-fg: #6ee7b7; --pass-bg: #064e3b; --pass-bd: #065f46;
    --part-fg: #7dd3fc; --part-bg: #0c4a6e; --part-bd: #075985;
    --warn-fg: #fcd34d; --warn-bg: #78350f; --warn-bd: #92400e;
    --fail-fg: #fca5a5; --fail-bg: #7f1d1d; --fail-bd: #991b1b;
    --neut-fg: #cbd5e1; --neut-bg: #1e293b; --neut-bd: #334155;
  }
}
:root[data-theme="dark"] {
  --bg: #0b1120;
  --surface: #111827;
  --surface-alt: #1e293b;
  --border: #1f2937;
  --border-strong: #334155;
  --text: #f1f5f9;
  --muted: #94a3b8;
  --accent: #2dd4bf;
  --accent-soft: #134e4a;
  --bar-bg: #1f2937;
  --bar-fill: #14b8a6;
  --pass-fg: #6ee7b7; --pass-bg: #064e3b; --pass-bd: #065f46;
  --part-fg: #7dd3fc; --part-bg: #0c4a6e; --part-bd: #075985;
  --warn-fg: #fcd34d; --warn-bg: #78350f; --warn-bd: #92400e;
  --fail-fg: #fca5a5; --fail-bg: #7f1d1d; --fail-bd: #991b1b;
  --neut-fg: #cbd5e1; --neut-bg: #1e293b; --neut-bd: #334155;
}
*, *::before, *::after { box-sizing: border-box; }
html, body { margin: 0; padding: 0; max-width: 100%; overflow-x: clip; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  font-size: 14px;
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
}
.page { max-width: 1280px; margin: 0 auto; padding: 20px 16px 48px; }
@media (min-width: 768px) { .page { padding: 28px 28px 56px; } }
.topbar {
  display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between;
  gap: 12px; padding-bottom: 18px; border-bottom: 1px solid var(--border); margin-bottom: 20px;
}
.brand { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.brand-name { font-family: var(--mono); font-weight: 700; font-size: 16px; letter-spacing: -0.02em; }
.ver-pill {
  font-family: var(--mono); font-size: 11px; padding: 2px 7px; border-radius: 4px;
  background: var(--surface-alt); border: 1px solid var(--border); color: var(--muted);
}
.title { margin: 6px 0 4px; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; word-break: break-word; }
.subtitle { margin: 0; color: var(--muted); font-family: var(--mono); font-size: 12px; word-break: break-all; }
.top-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.btn {
  appearance: none; background: var(--surface); color: var(--text); border: 1px solid var(--border-strong);
  border-radius: 6px; padding: 6px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
  font-family: var(--sans);
}
.btn:hover { background: var(--surface-alt); }
.badge {
  display: inline-block; font-family: var(--mono); font-size: 11px; font-weight: 700;
  padding: 3px 8px; border-radius: 4px; border: 1px solid transparent; letter-spacing: 0.02em; white-space: nowrap;
}
.badge-lg { font-size: 13px; padding: 5px 11px; }
.st-pass { color: var(--pass-fg); background: var(--pass-bg); border-color: var(--pass-bd); }
.st-partial { color: var(--part-fg); background: var(--part-bg); border-color: var(--part-bd); }
.st-warn { color: var(--warn-fg); background: var(--warn-bg); border-color: var(--warn-bd); }
.st-fail { color: var(--fail-fg); background: var(--fail-bg); border-color: var(--fail-bd); }
.st-neutral { color: var(--neut-fg); background: var(--neut-bg); border-color: var(--neut-bd); }

.kpi-grid {
  display: grid; gap: 12px; margin-bottom: 20px;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
}
.kpi {
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 14px 16px; min-width: 0;
}
.kpi-label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.kpi-val {
  font-family: var(--mono); font-size: 20px; font-weight: 700; margin-top: 4px;
  font-variant-numeric: tabular-nums; word-break: break-word;
}
.kpi-sub { font-size: 11px; color: var(--muted); margin-top: 2px; font-family: var(--mono); word-break: break-word; }

.card {
  background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
  padding: 16px 18px; margin-bottom: 18px; max-width: 100%;
}
.card h2 {
  margin: 0 0 12px; font-size: 14px; font-weight: 700; letter-spacing: -0.01em;
  display: flex; align-items: center; justify-content: space-between; gap: 8px; flex-wrap: wrap;
}
.savings-head { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; align-items: baseline; margin-bottom: 8px; }
.savings-big { font-family: var(--mono); font-size: 18px; font-weight: 700; color: var(--accent); }
.savings-meta { font-family: var(--mono); font-size: 12px; color: var(--muted); }
.bar-track { height: 10px; background: var(--bar-bg); border-radius: 999px; overflow: hidden; }
.bar-fill { height: 100%; background: var(--bar-fill); border-radius: 999px; min-width: 2px; }

.pill-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
.pill {
  font-family: var(--mono); font-size: 12px; padding: 4px 10px; border-radius: 999px;
  border: 1px solid var(--border-strong); background: var(--surface); color: var(--text); cursor: pointer;
}
.pill.active { background: var(--text); color: var(--surface); border-color: var(--text); }
.pill-static {
  font-family: var(--mono); font-size: 11px; padding: 3px 8px; border-radius: 4px;
  border: 1px solid var(--border); background: var(--surface-alt); color: var(--text);
}

.toolbar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; margin-bottom: 12px; }
.search-input {
  flex: 1 1 220px; max-width: 100%; min-width: 0; padding: 7px 11px; font-size: 13px;
  border: 1px solid var(--border-strong); border-radius: 6px; background: var(--surface); color: var(--text);
  font-family: var(--mono);
}
.table-wrap { width: 100%; max-width: 100%; overflow-x: auto; -webkit-overflow-scrolling: touch; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }
th {
  font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
  color: var(--muted); background: var(--surface-alt); white-space: nowrap;
}
th.sortable { cursor: pointer; user-select: none; }
th.sortable:hover { color: var(--text); }
td.num, th.num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; white-space: nowrap; }
td.mono { font-family: var(--mono); font-size: 12px; word-break: break-word; }
tr.expandable { cursor: pointer; }
tr.expandable:hover td { background: var(--surface-alt); }
tr.detail-row td { background: var(--surface-alt); padding: 12px 14px; }
.detail-grid { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); }
.cmd-box {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  background: var(--bg); border: 1px solid var(--border-strong); border-radius: 6px;
  padding: 8px 10px; font-family: var(--mono); font-size: 12px; overflow-x: auto;
}
.cmd-box code { white-space: pre-wrap; word-break: break-all; }
.reasons { margin: 0; padding-left: 18px; }
.reasons li { margin-bottom: 4px; word-break: break-word; }
.muted { color: var(--muted); }
.empty-note { color: var(--muted); font-style: italic; padding: 8px 0; }
.footer { margin-top: 28px; padding-top: 14px; border-top: 1px solid var(--border); font-size: 12px; color: var(--muted); font-family: var(--mono); display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; }
"""


_COMMON_JS = """
(function() {
  var root = document.documentElement;
  var themeBtn = document.getElementById("qc-theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", function() {
      var cur = root.getAttribute("data-theme");
      if (!cur) {
        var darkPref = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
        cur = darkPref ? "dark" : "light";
      }
      var next = cur === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      themeBtn.textContent = next === "dark" ? "Light mode" : "Dark mode";
    });
  }

  function markCopied(btn) {
    var old = btn.textContent;
    btn.textContent = "Copied";
    setTimeout(function() { btn.textContent = old; }, 1400);
  }

  function fallbackCopy(text, btn) {
    var ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.top = "-9999px";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.focus();
    ta.select();
    try {
      if (document.execCommand && document.execCommand("copy")) {
        markCopied(btn);
      }
    } catch (e) {
      // Ignore clipboard permission errors in restricted contexts
    } finally {
      document.body.removeChild(ta);
    }
  }

  function copyText(text, btn) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      try {
        var p = navigator.clipboard.writeText(text);
        if (p && typeof p.then === "function") {
          p.then(function() { markCopied(btn); }).catch(function() { fallbackCopy(text, btn); });
          return;
        }
      } catch (e) {
        // Fall through to execCommand fallback
      }
    }
    fallbackCopy(text, btn);
  }

  document.querySelectorAll("[data-copy]").forEach(function(btn) {
    btn.addEventListener("click", function(ev) {
      ev.stopPropagation();
      copyText(btn.getAttribute("data-copy") || "", btn);
    });
  });

  var dataEl = document.getElementById("qc-report-data");
  if (!dataEl) return;
  var payload;
  try { payload = JSON.parse(dataEl.textContent || "{}"); } catch (e) { return; }

  // Interactive anomaly table (weights / gate)
  var anomBody = document.getElementById("qc-anom-tbody");
  if (anomBody && Array.isArray(payload.anomalies)) {
    var allRows = payload.anomalies;
    var activeKind = "all";
    var searchQuery = "";
    var sortKey = "default";
    var sortAsc = true;
    var pageLimit = 100;
    var countEl = document.getElementById("qc-anom-count");
    var moreBtn = document.getElementById("qc-anom-more");
    var searchEl = document.getElementById("qc-anom-search");

    function renderAnom() {
      var q = searchQuery.toLowerCase();
      var filtered = allRows.filter(function(r) {
        if (activeKind !== "all" && r.kind !== activeKind) return false;
        if (q && r.tensor.toLowerCase().indexOf(q) === -1 && r.detail.toLowerCase().indexOf(q) === -1 && r.kind.indexOf(q) === -1) return false;
        return true;
      });
      if (sortKey !== "default") {
        filtered.sort(function(a, b) {
          var va = a[sortKey], vb = b[sortKey];
          var cmp = (typeof va === "number" && typeof vb === "number") ? (va - vb) : String(va).localeCompare(String(vb));
          return sortAsc ? cmp : -cmp;
        });
      }
      while (anomBody.firstChild) anomBody.removeChild(anomBody.firstChild);
      var shown = filtered.slice(0, pageLimit);
      if (shown.length === 0) {
        var tr = document.createElement("tr");
        var td = document.createElement("td");
        td.colSpan = 5;
        td.className = "empty-note";
        td.textContent = "No matching anomaly rows.";
        tr.appendChild(td);
        anomBody.appendChild(tr);
      } else {
        shown.forEach(function(r) {
          var tr = document.createElement("tr");
          var tdK = document.createElement("td");
          var b = document.createElement("span");
          b.className = "badge " + (r.kind === "nonfinite" || r.kind === "invalid" ? "st-fail" : "st-warn");
          b.textContent = r.kind;
          tdK.appendChild(b);

          var tdT = document.createElement("td");
          tdT.className = "mono";
          tdT.textContent = r.tensor;

          var tdC = document.createElement("td");
          tdC.className = "num";
          tdC.textContent = Number(r.count).toLocaleString();

          var tdS = document.createElement("td");
          tdS.className = "num";
          tdS.textContent = Number(r.size).toLocaleString();

          var tdD = document.createElement("td");
          tdD.className = "mono";
          tdD.textContent = r.detail;

          tr.appendChild(tdK); tr.appendChild(tdT); tr.appendChild(tdC); tr.appendChild(tdS); tr.appendChild(tdD);
          anomBody.appendChild(tr);
        });
      }
      if (countEl) {
        countEl.textContent = "Showing " + shown.length.toLocaleString() + " of " + filtered.length.toLocaleString() + " matching rows";
      }
      if (moreBtn) {
        moreBtn.style.display = filtered.length > pageLimit ? "inline-block" : "none";
      }
    }

    document.querySelectorAll("[data-anom-kind]").forEach(function(btn) {
      btn.addEventListener("click", function() {
        document.querySelectorAll("[data-anom-kind]").forEach(function(b) { b.classList.remove("active"); });
        btn.classList.add("active");
        activeKind = btn.getAttribute("data-anom-kind") || "all";
        pageLimit = 100;
        renderAnom();
      });
    });
    if (searchEl) {
      searchEl.addEventListener("input", function() {
        searchQuery = searchEl.value || "";
        pageLimit = 100;
        renderAnom();
      });
    }
    if (moreBtn) {
      moreBtn.addEventListener("click", function() {
        pageLimit += 100;
        renderAnom();
      });
    }
    document.querySelectorAll("[data-anom-sort]").forEach(function(th) {
      th.addEventListener("click", function() {
        var k = th.getAttribute("data-anom-sort") || "count";
        if (sortKey === k) { sortAsc = !sortAsc; } else { sortKey = k; sortAsc = (k === "tensor" || k === "kind"); }
        renderAnom();
      });
    });
    renderAnom();
  }

  // Interactive sweep table
  var sweepBody = document.getElementById("qc-sweep-tbody");
  if (sweepBody && Array.isArray(payload.sweep_rows)) {
    var sRows = payload.sweep_rows;
    var activeStatus = "ALL";
    var activeFamily = "ALL";
    var sQuery = "";
    var sSortKey = "index";
    var sSortAsc = true;
    var expandedIdx = {};
    var sSearchEl = document.getElementById("qc-sweep-search");
    var sCountEl = document.getElementById("qc-sweep-count");

    function badgeClass(st) {
      if (st === "PASS") return "st-pass";
      if (st === "PASS_PARTIAL") return "st-partial";
      if (st === "WARN") return "st-warn";
      if (st === "FAIL" || st === "ERROR" || st === "UNSUPPORTED") return "st-fail";
      return "st-neutral";
    }

    function renderSweep() {
      var q = sQuery.toLowerCase();
      var filtered = sRows.filter(function(r) {
        if (activeStatus !== "ALL" && r.status !== activeStatus) return false;
        if (activeFamily !== "ALL" && r.family !== activeFamily) return false;
        if (q) {
          var hay = (r.target + " " + r.status + " " + r.family + " " + r.findings).toLowerCase();
          if (hay.indexOf(q) === -1) return false;
        }
        return true;
      });
      filtered.sort(function(a, b) {
        var va = a[sSortKey], vb = b[sSortKey];
        if (va === null || va === undefined) va = -1;
        if (vb === null || vb === undefined) vb = -1;
        var cmp = (typeof va === "number" && typeof vb === "number") ? (va - vb) : String(va).localeCompare(String(vb));
        return sSortAsc ? cmp : -cmp;
      });

      while (sweepBody.firstChild) sweepBody.removeChild(sweepBody.firstChild);
      if (filtered.length === 0) {
        var tr0 = document.createElement("tr");
        var td0 = document.createElement("td");
        td0.colSpan = 8;
        td0.className = "empty-note";
        td0.textContent = "No models match the active filters.";
        tr0.appendChild(td0);
        sweepBody.appendChild(tr0);
      } else {
        filtered.forEach(function(r) {
          var tr = document.createElement("tr");
          tr.className = "expandable";
          var isOpen = !!expandedIdx[r.index];

          var tdM = document.createElement("td");
          tdM.className = "mono";
          tdM.textContent = (isOpen ? "▾ " : "▸ ") + r.label;

          var tdSt = document.createElement("td");
          var b = document.createElement("span");
          b.className = "badge " + badgeClass(r.status);
          b.textContent = r.status;
          tdSt.appendChild(b);

          var tdF = document.createElement("td");
          var fp = document.createElement("span");
          fp.className = "pill-static";
          fp.textContent = r.family;
          tdF.appendChild(fp);

          var tdSh = document.createElement("td");
          tdSh.className = "num";
          tdSh.textContent = String(r.shards);

          var tdT = document.createElement("td");
          tdT.className = "num";
          tdT.textContent = Number(r.tensors).toLocaleString();

          var tdX = document.createElement("td");
          tdX.className = "mono";
          tdX.textContent = r.transfer_label;

          var tdFind = document.createElement("td");
          tdFind.className = "mono";
          tdFind.textContent = r.findings;

          var tdEl = document.createElement("td");
          tdEl.className = "num";
          tdEl.textContent = r.elapsed_sec.toFixed(2) + "s";

          tr.appendChild(tdM); tr.appendChild(tdSt); tr.appendChild(tdF); tr.appendChild(tdSh);
          tr.appendChild(tdT); tr.appendChild(tdX); tr.appendChild(tdFind); tr.appendChild(tdEl);
          tr.addEventListener("click", function() {
            expandedIdx[r.index] = !expandedIdx[r.index];
            renderSweep();
          });
          sweepBody.appendChild(tr);

          if (isOpen) {
            var dtr = document.createElement("tr");
            dtr.className = "detail-row";
            var dtd = document.createElement("td");
            dtd.colSpan = 8;

            var grid = document.createElement("div");
            grid.className = "detail-grid";

            var left = document.createElement("div");
            var hLeft = document.createElement("div");
            hLeft.className = "kpi-label";
            hLeft.textContent = "Findings & Provenance";
            left.appendChild(hLeft);

            var ul = document.createElement("ul");
            ul.className = "reasons";
            (r.reasons || []).forEach(function(msg) {
              var li = document.createElement("li");
              li.textContent = msg;
              ul.appendChild(li);
            });
            left.appendChild(ul);

            if (r.meta_line) {
              var metaP = document.createElement("div");
              metaP.className = "kpi-sub";
              metaP.textContent = r.meta_line;
              left.appendChild(metaP);
            }

            var right = document.createElement("div");
            var hRight = document.createElement("div");
            hRight.className = "kpi-label";
            hRight.textContent = "Pinned Repro Command";
            right.appendChild(hRight);

            var cmdWrap = document.createElement("div");
            cmdWrap.className = "cmd-box";
            cmdWrap.style.marginTop = "6px";
            var codeEl = document.createElement("code");
            codeEl.textContent = r.repro_cmd;
            var cBtn = document.createElement("button");
            cBtn.type = "button";
            cBtn.className = "btn";
            cBtn.textContent = "Copy";
            cBtn.addEventListener("click", function(ev) {
              ev.stopPropagation();
              copyText(r.repro_cmd, cBtn);
            });
            cmdWrap.appendChild(codeEl);
            cmdWrap.appendChild(cBtn);
            right.appendChild(cmdWrap);

            if (r.top_tensors && r.top_tensors.length > 0) {
              var hTop = document.createElement("div");
              hTop.className = "kpi-label";
              hTop.style.marginTop = "10px";
              hTop.textContent = "Top Affected Tensors";
              right.appendChild(hTop);
              var tul = document.createElement("ul");
              tul.className = "reasons";
              r.top_tensors.forEach(function(tmsg) {
                var li = document.createElement("li");
                li.className = "mono";
                li.textContent = tmsg;
                tul.appendChild(li);
              });
              right.appendChild(tul);
            }

            grid.appendChild(left);
            grid.appendChild(right);
            dtd.appendChild(grid);
            dtr.appendChild(dtd);
            sweepBody.appendChild(dtr);
          }
        });
      }
      if (sCountEl) {
        sCountEl.textContent = "Showing " + filtered.length + " of " + sRows.length + " targets";
      }
    }

    document.querySelectorAll("[data-sweep-status]").forEach(function(btn) {
      btn.addEventListener("click", function() {
        document.querySelectorAll("[data-sweep-status]").forEach(function(b) { b.classList.remove("active"); });
        btn.classList.add("active");
        activeStatus = btn.getAttribute("data-sweep-status") || "ALL";
        renderSweep();
      });
    });
    document.querySelectorAll("[data-sweep-family]").forEach(function(btn) {
      btn.addEventListener("click", function() {
        document.querySelectorAll("[data-sweep-family]").forEach(function(b) { b.classList.remove("active"); });
        btn.classList.add("active");
        activeFamily = btn.getAttribute("data-sweep-family") || "ALL";
        renderSweep();
      });
    });
    if (sSearchEl) {
      sSearchEl.addEventListener("input", function() {
        sQuery = sSearchEl.value || "";
        renderSweep();
      });
    }
    document.querySelectorAll("[data-sweep-sort]").forEach(function(th) {
      th.addEventListener("click", function() {
        var k = th.getAttribute("data-sweep-sort") || "index";
        if (sSortKey === k) { sSortAsc = !sSortAsc; } else { sSortKey = k; sSortAsc = (k === "label" || k === "status" || k === "family"); }
        renderSweep();
      });
    });
    renderSweep();
  }
})();
"""


def _render_shell(title: str, subtitle: str, status: str, body_html: str, embedded_data: dict[str, Any], *, repro_cmd: str | None = None) -> str:
    copy_btn = ""
    if repro_cmd:
        copy_btn = f'<button type="button" class="btn" data-copy="{_esc(repro_cmd)}">Copy CLI</button>'
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)} — quantcheck</title>
<style>{_CSS}</style>
</head>
<body>
<div class="page">
  <header class="topbar">
    <div>
      <div class="brand">
        <span class="brand-name">quantcheck</span>
        <span class="ver-pill">v{_esc(__version__)}</span>
        <span class="badge badge-lg {_status_cls(status)}">{_esc(status)}</span>
      </div>
      <h1 class="title">{_esc(title)}</h1>
      <p class="subtitle">{_esc(subtitle)}</p>
    </div>
    <div class="top-actions">
      {copy_btn}
      <button type="button" class="btn" id="qc-theme-toggle">Toggle theme</button>
    </div>
  </header>
  {body_html}
  <footer class="footer">
    <span>quantcheck v{_esc(__version__)} — self-contained offline integrity report</span>
    <span>zero external assets</span>
  </footer>
</div>
<script type="application/json" id="qc-report-data">{_safe_json_embed(embedded_data)}</script>
<script>{_COMMON_JS}</script>
</body>
</html>
"""


def _render_savings_bar(bytes_dl: int | None, total_bytes: int | None, reqs: int | None, label: str = "HTTP 206 Range Transfer Savings") -> str:
    if bytes_dl is None or not total_bytes or total_bytes <= 0:
        return ""
    raw_frac = bytes_dl / total_bytes
    frac = min(1.0, max(0.0, raw_frac))
    skip_str = _fmt_skip_pct(bytes_dl, total_bytes, raw_frac) or "0.00%"
    read_pct = frac * 100.0
    read_str = "<0.01%" if (bytes_dl > 0 and f"{read_pct:.2f}%" == "0.00%") else f"{read_pct:.2f}%"
    req_txt = f" across {reqs:,} HTTP 206 Range requests" if reqs else ""
    return f"""
  <section class="card">
    <h2>{_esc(label)}</h2>
    <div class="savings-head">
      <span class="savings-big">{_esc(skip_str)} bytes skipped</span>
      <span class="savings-meta">{_esc(_fmt_bytes(bytes_dl))} downloaded of {_esc(_fmt_bytes(total_bytes))} total ({_esc(read_str)} read){_esc(req_txt)}</span>
    </div>
    <div class="bar-track" aria-label="Downloaded fraction">
      <div class="bar-fill" style="width:{max(read_pct, 0.5):.2f}%"></div>
    </div>
  </section>"""


def _render_zero_scale_card(zsf: dict[str, Any]) -> str:
    """Render the row-structured dead-neuron vs. quantizer-corruption MoE card."""
    diag = str(zsf.get("diagnosis") or "UNKNOWN")
    diag_cls = (
        "st-fail"
        if "SUSPICIOUS" in diag
        else ("st-warn" if "MIXED" in diag else "st-partial")
    )
    struct_share = float(zsf.get("structured_zero_share") or 0.0) * 100.0
    partial_share = float(zsf.get("partial_zero_block_share") or 0.0) * 100.0
    fkpis = [
        ("Whole Zero Rows", _fmt_int(zsf.get("whole_zero_rows", 0)), f"{_fmt_int(zsf.get('whole_zero_row_scales', 0))} scales"),
        ("Whole Zero Cols", _fmt_int(zsf.get("whole_zero_cols", 0)), f"{_fmt_int(zsf.get('whole_zero_col_scales', 0))} scales"),
        ("Partial Zero Blocks", _fmt_int(zsf.get("partial_zero_blocks", 0)), f"{partial_share:.2f}% ({_fmt_int(zsf.get('partial_zero_rows', 0))} partial rows)"),
        ("Structured Share", f"{struct_share:.2f}%", f"{_fmt_int(zsf.get('tensors_structured_only', 0))} structured-only tensor(s)"),
    ]
    moe = zsf.get("moe_summary")
    if isinstance(moe, dict):
        fkpis.append(
            (
                "MoE Pairs (gate/up)",
                _fmt_int(moe.get("symmetric_gate_up_pairs", 0)),
                f"exact row-idx match={_fmt_int(moe.get('symmetric_gate_up_exact_index_pairs', 0))}, asym={_fmt_int(moe.get('asymmetric_gate_up_pairs', 0))}",
            )
        )
        runs = moe.get("cross_layer_shift_runs") or []
        id_grps = moe.get("identical_cross_layer_groups") or []
        if runs:
            r0 = runs[0]
            run_txt = (
                f"L{r0['source_layers'][0]}..{r0['source_layers'][1]} == "
                f"L{r0['target_layers'][0]}..{r0['target_layers'][1]} (+{r0['layer_shift']})"
            )
        else:
            run_txt = f"{len(id_grps)} identical layer group(s)"
        fkpis.append(("Cross-Layer Fingerprints", _fmt_int(len(id_grps)), run_txt))

    fkpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{_esc(a)}</div><div class="kpi-val">{_esc(b)}</div><div class="kpi-sub">{_esc(c)}</div></div>'
        for a, b, c in fkpis
    )

    moe_table_html = ""
    if isinstance(moe, dict):
        top_exp = moe.get("top_experts") or []
        if top_exp:
            erows = []
            for ex in top_exp[:15]:
                frac_pct = float(ex.get("dead_row_fraction") or 0.0) * 100.0
                sym_lbl = (
                    "exact idx"
                    if ex.get("exact_row_index_match")
                    else ("count match" if ex.get("symmetric_gate_up") else "—")
                )
                erows.append(
                    f'<tr><td class="num">L{int(ex["layer"])}</td><td class="num">E{int(ex["expert"])}</td>'
                    f'<td class="num">{int(ex["whole_zero_rows"]):,} / {int(ex["total_rows"]):,} ({frac_pct:.2f}%)</td>'
                    f'<td class="num">{int(ex.get("down_proj_whole_zero_cols", 0)):,}</td>'
                    f'<td class="num">{int(ex.get("partial_zero_blocks", 0)):,}</td>'
                    f'<td class="mono">{_esc(sym_lbl)}</td>'
                    f'<td class="num">{int(ex.get("zero_scales", 0)):,}</td></tr>'
                )
            moe_table_html = (
                '<div class="table-wrap" style="margin-top:12px"><table><thead>'
                '<tr><th class="num">Layer</th><th class="num">Expert</th>'
                '<th class="num">Whole Zero Rows</th><th class="num">down_proj Zero Cols</th>'
                '<th class="num">Partial Blocks</th><th>gate/up Symmetry</th><th class="num">Zero Scales</th></tr>'
                f'</thead><tbody>{"".join(erows)}</tbody></table></div>'
            )

    return f"""
  <section class="card">
    <h2>Row-Structured Zero-Scale &amp; MoE Pattern <span class="badge {diag_cls}">{_esc(diag)}</span></h2>
    <div class="kpi-grid" style="margin-bottom:8px">{fkpi_html}</div>
    {moe_table_html}
  </section>"""


def _render_contract_card(issues: list[dict[str, Any]]) -> str:
    rows = []
    for item in issues[:100]:
        sev = str(item.get("severity") or "WARN")
        rows.append(
            f'<tr><td>{_badge(sev)}</td><td class="mono">{_esc(item.get("kind", ""))}</td>'
            f'<td class="mono">{_esc(item.get("module", ""))}</td>'
            f'<td class="mono">{_esc(item.get("message", ""))}</td></tr>'
        )
    return (
        f'<section class="card"><h2>config.json &harr; Safetensors Quantization Contract Issues ({len(issues):,})</h2>'
        '<div class="table-wrap"><table><thead>'
        '<tr><th>Severity</th><th>Rule</th><th>Module</th><th>Detail</th></tr>'
        f'</thead><tbody>{"".join(rows)}</tbody></table></div></section>'
    )


def _render_weights_sections(w: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    s = w.get("summary") or {}
    fmt = str(w.get("format") or "safetensors")
    is_remote = fmt in ("safetensors_remote", "gguf_remote")
    parts: list[str] = []

    # KPI cards
    if fmt == "gguf_remote":
        shard_sub = f"arch={s.get('architecture') or '—'} vocab={_fmt_int(s.get('vocab_size'))}"
    elif is_remote:
        shard_sub = f"index_verified={w.get('index_verified')}"
    else:
        shard_sub = _fmt_bytes(s.get("file_bytes"))

    kpis: list[tuple[str, str, str]] = [
        ("Format", _quant_family_label(w), fmt),
        ("Shards", _fmt_int(s.get("shards", len(w.get("shards") or []))), shard_sub),
        ("Tensors", f"{s.get('scanned_tensors', s.get('tensor_count', 0)):,} / {s.get('tensor_count', 0):,}" if is_remote else _fmt_int(s.get("tensor_count")), f"scales={_fmt_int(s.get('scale_elements'))} elems"),
        ("Nonfinite", _fmt_int(s.get("nonfinite_total", 0)), f"nan={s.get('nan_total', 0):,} +inf={s.get('pos_inf_total', 0):,} -inf={s.get('neg_inf_total', 0):,}"),
        ("Invalid Scales", _fmt_int(s.get("invalid_scales", 0)), f"{s.get('invalid_scale_tensors', 0):,} tensor(s)"),
        ("Zero Scales", _fmt_int(s.get("zero_scales", 0)), f"{s.get('zero_scale_tensors', 0):,} tensor(s)"),
        ("Subnormal Scales", _fmt_int(s.get("subnormal_scales", 0)), f"{s.get('subnormal_scale_tensors', 0):,} tensor(s)"),
    ]
    if fmt == "gguf_remote":
        cb = int(s.get("checked_quant_blocks") or 0)
        tb = int(s.get("total_quant_blocks") or 0)
        cov_pct = float(s.get("block_coverage_fraction") or 0.0) * 100.0
        kpis.append(("Quant Blocks", f"{cb:,} / {tb:,}", f"{cov_pct:.2f}% strided+full block coverage"))
    elif fmt == "gguf":
        if s.get("checked_quant_blocks") is not None:
            kpis.append(("Quant Blocks", _fmt_int(s.get("checked_quant_blocks")), f"scales={_fmt_int(s.get('scale_elements'))}"))
    elif s.get("checked_4bit_groups"):
        kpis.append(("4-bit Groups", _fmt_int(s.get("checked_4bit_groups")), f"dead={s.get('nonzero_constant_groups', 0):,} zero={s.get('all_zero_groups', 0):,}"))
    if s.get("config_contract_issues"):
        kpis.append(("Contract Issues", _fmt_int(s.get("config_contract_issues")), "config.json vs safetensors"))

    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{_esc(lbl)}</div><div class="kpi-val">{_esc(val)}</div><div class="kpi-sub">{_esc(sub)}</div></div>'
        for lbl, val, sub in kpis
    )
    parts.append(f'<section class="kpi-grid">{kpi_html}</section>')

    if is_remote:
        parts.append(_render_savings_bar(s.get("bytes_downloaded"), s.get("total_file_bytes"), s.get("http_range_requests")))

    zsf = w.get("zero_scale_forensics")
    if isinstance(zsf, dict) and (zsf.get("structured_zero_scales", 0) > 0 or zsf.get("partial_zero_blocks", 0) > 0):
        parts.append(_render_zero_scale_card(zsf))

    cc_issues = w.get("config_contract_issues") or []
    if cc_issues:
        parts.append(_render_contract_card(cc_issues))

    # Detected quant config & dtype pills
    dtypes = s.get("dtype_counts") or {}
    inferred = s.get("inferred_scale_formats") or {}
    qc_list = s.get("quant_config_detected") or []
    pill_items: list[str] = []
    for k in qc_list:
        pill_items.append(f'<span class="pill-static">config:{_esc(k)}</span>')
    for src_dt, dst_dt in inferred.items():
        pill_items.append(f'<span class="pill-static">scale:{_esc(src_dt)}&rarr;{_esc(dst_dt)}</span>')
    for dt, cnt in sorted(dtypes.items()):
        pill_items.append(f'<span class="pill-static">{_esc(dt)}: {cnt:,}</span>')
    if pill_items:
        parts.append(f'<section class="card"><h2>Tensor Dtypes &amp; Scale Format Detection</h2><div class="pill-row">{"".join(pill_items)}</div></section>')

    # Reasons & layout errors
    reasons = list(w.get("reasons") or []) + list(w.get("info_notes") or [])
    layout_errors = list(w.get("layout_errors") or [])
    if reasons or layout_errors:
        items_html = "".join(f"<li>{_esc(r)}</li>" for r in reasons)
        err_html = "".join(f'<li class="mono">{_esc(e)}</li>' for e in layout_errors[:50])
        parts.append(f'<section class="card"><h2>Verdict Reasons &amp; Diagnostics</h2><ul class="reasons">{items_html}{err_html}</ul></section>')

    # Shard provenance table
    shards = w.get("shards") or []
    if shards:
        s_rows = []
        for sh in shards:
            fname = sh.get("file", "—")
            fbytes = _fmt_bytes(sh.get("file_bytes"))
            tcnt = _fmt_int(sh.get("tensor_count"))
            if is_remote:
                dl_b = _fmt_bytes(sh.get("bytes_downloaded"))
                frac = sh.get("downloaded_fraction")
                if frac is not None:
                    pct_val = max(0.0, frac * 100.0)
                    pct_s = "<0.01%" if (frac > 0.0 and f"{pct_val:.2f}%" == "0.00%") else f"{pct_val:.2f}%"
                    dl_s = f"{dl_b} ({pct_s})"
                else:
                    dl_s = dl_b
                reqs = _fmt_int(sh.get("http_range_requests"))
                digest = (sh.get("header_sha256") or "—")[:16]
                ident = "verified" if sh.get("object_identity_verified") else "unverified"
                s_rows.append(
                    f'<tr><td class="mono">{_esc(fname)}</td><td class="num">{_esc(fbytes)}</td>'
                    f'<td class="mono">{_esc(dl_s)}</td><td class="num">{_esc(reqs)}</td>'
                    f'<td class="num">{_esc(tcnt)}</td><td class="mono">{_esc(digest)}</td>'
                    f'<td class="mono">{_esc(ident)}</td></tr>'
                )
            else:
                digest = (sh.get("file_sha256") or sh.get("header_sha256") or "—")[:16]
                s_rows.append(
                    f'<tr><td class="mono">{_esc(fname)}</td><td class="num">{_esc(fbytes)}</td>'
                    f'<td class="num">{_esc(tcnt)}</td><td class="mono">{_esc(digest)}</td></tr>'
                )
        if is_remote:
            hdr = "<tr><th>Shard</th><th class='num'>File Size</th><th>Downloaded</th><th class='num'>Range Reqs</th><th class='num'>Tensors</th><th>Header SHA-256</th><th>ETag / Size</th></tr>"
        else:
            hdr = "<tr><th>Shard</th><th class='num'>File Size</th><th class='num'>Tensors</th><th>SHA-256 (prefix)</th></tr>"
        parts.append(
            f'<section class="card"><h2>Shard Provenance ({len(shards)})</h2>'
            f'<div class="table-wrap"><table><thead>{hdr}</thead><tbody>{"".join(s_rows)}</tbody></table></div></section>'
        )

    # Interactive anomalies table
    anomalies, acounts = _collect_anomalies(w)
    total_anom = len(anomalies)
    embedded_anom, embedded_counts = _select_embedded_anomalies(anomalies, _MAX_EMBEDDED_ANOMALY_ROWS)
    trunc_note = (
        f" ({len(embedded_anom):,} of {total_anom:,} tensors embedded across categories)"
        if total_anom > len(embedded_anom)
        else ""
    )

    def _pill_lbl(label: str, kind: str) -> str:
        tot = acounts[kind]
        emb = embedded_counts[kind]
        if emb < tot:
            return f"{label} ({emb:,}/{tot:,})"
        return f"{label} ({tot:,})"

    all_pill_lbl = (
        f"All ({len(embedded_anom):,}/{total_anom:,})"
        if len(embedded_anom) < total_anom
        else f"All ({total_anom:,})"
    )
    static_rows = []
    for r in embedded_anom[:50]:
        bcls = "st-fail" if r["kind"] in ("nonfinite", "invalid") else "st-warn"
        static_rows.append(
            f'<tr><td><span class="badge {bcls}">{_esc(r["kind"])}</span></td>'
            f'<td class="mono">{_esc(r["tensor"])}</td>'
            f'<td class="num">{r["count"]:,}</td>'
            f'<td class="num">{r["size"]:,}</td>'
            f'<td class="mono">{_esc(r["detail"])}</td></tr>'
        )
    if not static_rows:
        static_rows.append('<tr><td colspan="5" class="empty-note">Zero nonfinite, invalid, zero-scale, subnormal-scale, or dead-group anomalies detected.</td></tr>')

    parts.append(f"""
  <section class="card">
    <h2>Anomalies &amp; Scale Findings ({total_anom:,} tensors{_esc(trunc_note)})</h2>
    <div class="toolbar">
      <div class="pill-row" style="margin:0">
        <button type="button" class="pill active" data-anom-kind="all">{_esc(all_pill_lbl)}</button>
        <button type="button" class="pill" data-anom-kind="nonfinite">{_esc(_pill_lbl("Nonfinite", "nonfinite"))}</button>
        <button type="button" class="pill" data-anom-kind="invalid">{_esc(_pill_lbl("Invalid", "invalid"))}</button>
        <button type="button" class="pill" data-anom-kind="zero">{_esc(_pill_lbl("Zero", "zero"))}</button>
        <button type="button" class="pill" data-anom-kind="subnormal">{_esc(_pill_lbl("Subnormal", "subnormal"))}</button>
        <button type="button" class="pill" data-anom-kind="constant">{_esc(_pill_lbl("Constant", "constant"))}</button>
      </div>
      <input type="search" id="qc-anom-search" class="search-input" placeholder="Filter tensor name or detail...">
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="sortable" data-anom-sort="kind">Category</th>
            <th class="sortable" data-anom-sort="tensor">Tensor</th>
            <th class="num sortable" data-anom-sort="count">Count</th>
            <th class="num sortable" data-anom-sort="size">Elements</th>
            <th>Detail</th>
          </tr>
        </thead>
        <tbody id="qc-anom-tbody">{"".join(static_rows)}</tbody>
      </table>
    </div>
    <div class="toolbar" style="margin:10px 0 0">
      <span id="qc-anom-count" class="muted">{min(50, len(embedded_anom)):,} of {len(embedded_anom):,} rows</span>
      <button type="button" class="btn" id="qc-anom-more" style="display:none">Show 100 more</button>
    </div>
  </section>""")
    return "\n".join(parts), embedded_anom


def _render_diff_section(diff: dict[str, Any]) -> str:
    s = diff.get("summary") or {}
    kpis = [
        ("Matrices Changed", f"{s.get('changed_matrices', 0):,} / {s.get('matrices', 0):,}"),
        ("Quantized Positions", f"{s.get('positions', 0):,}"),
        ("Changed Codes", f"{s.get('changed_codes', 0):,}"),
        ("Changed Decoded F32", f"{s.get('changed_decoded_f32', 0):,}"),
        ("Same-Code Value Shifts", f"{s.get('changed_value_same_code', 0):,}"),
        ("Changed-Code Same Value", f"{s.get('changed_code_same_value', 0):,}"),
        ("Other Tensors Changed", f"{s.get('changed_float_tensors', 0):,}"),
    ]
    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-label">{_esc(lbl)}</div><div class="kpi-val">{_esc(val)}</div></div>'
        for lbl, val in kpis
    )
    shard_rows = []
    for side in ("a", "b"):
        for rec in diff.get(f"shards_{side}") or []:
            shard_rows.append(
                f'<tr><td>{_esc(side.upper())}</td><td class="mono">{_esc(Path(rec.get("path", "")).name)}</td>'
                f'<td class="mono">{_esc((rec.get("file_sha256") or "")[:24])}</td></tr>'
            )
    sh_table = ""
    if shard_rows:
        sh_table = (
            '<div class="table-wrap" style="margin-top:12px"><table><thead>'
            "<tr><th>Side</th><th>Shard</th><th>File SHA-256 (prefix)</th></tr>"
            f'</thead><tbody>{"".join(shard_rows)}</tbody></table></div>'
        )
    return f'<section class="card"><h2>Multi-Shard Decoded-Weight Diff</h2><div class="kpi-grid">{kpi_html}</div>{sh_table}</section>'


def _render_weights_html(report: dict[str, Any]) -> str:
    target = str(report.get("target") or "")
    body, embedded_anom = _render_weights_sections(report)
    repro = _repro_cmd("weights", target)
    return _render_shell(
        f"Weight Integrity Audit — {_short_target(target)}",
        target,
        str(report.get("status") or "ERROR"),
        body,
        {"kind": "weights", "anomalies": embedded_anom},
        repro_cmd=repro,
    )


def _render_fingerprint_html(report: dict[str, Any]) -> str:
    target = str(report.get("target") or "")
    parts: list[str] = []
    shards = report.get("shards") or []
    env = report.get("environment") or {}
    kpis = [
        ("Shards Hashed", str(len(shards)), _fmt_bytes(sum(int(s.get("file_bytes") or 0) for s in shards))),
        ("Python / NumPy", f"{env.get('python', '—')} / {env.get('numpy', '—')}", str(env.get("machine", ""))),
    ]
    probe = report.get("mlx_tiebreak_probe")
    if probe:
        kpis.append(("CPU vs GPU Tie-Break", "DIVERGES" if probe.get("cpu_vs_gpu_diverges") else "MATCHES", f"MLX {probe.get('mlx_version', '')}"))
    parts.append(
        '<section class="kpi-grid">'
        + "".join(
            f'<div class="kpi"><div class="kpi-label">{_esc(a)}</div><div class="kpi-val">{_esc(b)}</div><div class="kpi-sub">{_esc(c)}</div></div>'
            for a, b, c in kpis
        )
        + "</section>"
    )
    if report.get("reasons"):
        parts.append(
            '<section class="card"><h2>Findings</h2><ul class="reasons">'
            + "".join(f"<li>{_esc(r)}</li>" for r in report["reasons"])
            + "</ul></section>"
        )
    if shards:
        rows = "".join(
            f'<tr><td class="mono">{_esc(s.get("file"))}</td><td class="num">{_esc(_fmt_bytes(s.get("file_bytes")))}</td>'
            f'<td class="num">{_esc(_fmt_int(s.get("tensor_count")))}</td><td class="mono">{_esc((s.get("file_sha256") or "")[:24])}</td></tr>'
            for s in shards
        )
        parts.append(
            '<section class="card"><h2>Shard SHA-256 Provenance</h2><div class="table-wrap"><table><thead>'
            '<tr><th>File</th><th class="num">Bytes</th><th class="num">Tensors</th><th>File SHA-256 (prefix)</th></tr>'
            f"</thead><tbody>{rows}</tbody></table></div></section>"
        )
    if report.get("diff"):
        parts.append(_render_diff_section(report["diff"]))
    return _render_shell(
        f"Fingerprint Provenance — {_short_target(target)}",
        target,
        str(report.get("status") or "PASS"),
        "\n".join(parts),
        {"kind": "fingerprint"},
        repro_cmd=_repro_cmd("fingerprint", target),
    )


def _render_gate_html(report: dict[str, Any]) -> str:
    target = str(report.get("target") or "")
    parts: list[str] = []
    kpis = [
        ("Overall Status", str(report.get("overall_status") or "ERROR"), f"mode={report.get('mode', 'fast')}"),
        ("Checkpoint Verdict", str(report.get("checkpoint_verdict") or "—"), f"live_mlx={report.get('live_mlx')}"),
        ("Deployment Verdict", str(report.get("deployment_verdict") or "N/A"), f"elapsed={report.get('elapsed_sec', 0):.2f}s"),
        ("Blocking Failures", str(len(report.get("blocking_failures") or [])), f"warnings={len(report.get('warnings') or [])}"),
    ]
    parts.append(
        '<section class="kpi-grid">'
        + "".join(
            f'<div class="kpi"><div class="kpi-label">{_esc(a)}</div><div class="kpi-val">{_esc(b)}</div><div class="kpi-sub">{_esc(c)}</div></div>'
            for a, b, c in kpis
        )
        + "</section>"
    )

    # Gate matrix table
    g_rows = []
    cov = report.get("coverage") or {}
    art = report.get("artifact_gates") or {}
    for gname in ("weights", "kl", "order", "chat"):
        if gname in art:
            g = art[gname]
            meas = g.get("error") or "; ".join(g.get("reasons") or []) or "passed"
            g_rows.append(
                f'<tr><td class="mono">{_esc(gname)}</td><td>Artifact Gate</td><td>{_badge(g.get("status"))}</td>'
                f'<td class="mono">{_esc(meas)}</td><td class="num">{g.get("elapsed_sec", 0):.2f}s</td></tr>'
            )
        else:
            st = cov.get(gname, {}).get("state", "skipped")
            g_rows.append(
                f'<tr><td class="mono">{_esc(gname)}</td><td>Artifact Gate</td><td>{_badge("SKIPPED")}</td>'
                f'<td class="mono">{_esc(st)}</td><td class="num">—</td></tr>'
            )
    for dname, dg in (report.get("deployment_checks") or {}).items():
        meas = dg.get("error") or "; ".join(dg.get("reasons") or []) or "passed"
        g_rows.append(
            f'<tr><td class="mono">{_esc(dname)}</td><td>Deployment Check</td><td>{_badge(dg.get("status"))}</td>'
            f'<td class="mono">{_esc(meas)}</td><td class="num">{dg.get("elapsed_sec", 0):.2f}s</td></tr>'
        )
    for rname, rg in (report.get("runtime_diagnostics") or {}).items():
        meas = rg.get("error") or "; ".join(rg.get("reasons") or []) or "ok"
        g_rows.append(
            f'<tr><td class="mono">{_esc(rname)}</td><td>Runtime Advisory</td><td>{_badge(rg.get("status"))}</td>'
            f'<td class="mono">{_esc(meas)}</td><td class="num">{rg.get("elapsed_sec", 0):.2f}s</td></tr>'
        )
    parts.append(
        '<section class="card"><h2>Pre-Release Gate Summary</h2><div class="table-wrap"><table><thead>'
        '<tr><th>Gate</th><th>Layer</th><th>Status</th><th>Details</th><th class="num">Elapsed</th></tr>'
        f'</thead><tbody>{"".join(g_rows)}</tbody></table></div></section>'
    )

    embedded_anom: list[dict[str, Any]] = []
    if "weights" in art and art["weights"].get("status") != "ERROR":
        w_html, embedded_anom = _render_weights_sections(art["weights"])
        parts.append(w_html)

    fp = (report.get("runtime_diagnostics") or {}).get("fingerprint") or {}
    if isinstance(fp, dict) and fp.get("diff"):
        parts.append(_render_diff_section(fp["diff"]))

    return _render_shell(
        f"Pre-Release Gate — {_short_target(target)}",
        target,
        str(report.get("overall_status") or "ERROR"),
        "\n".join(parts),
        {"kind": "gate", "anomalies": embedded_anom},
        repro_cmd=_repro_cmd("gate", target),
    )


def _render_sweep_html(report: dict[str, Any]) -> str:
    s = report.get("summary") or {}
    results = report.get("results") or []
    parts: list[str] = []

    if s.get("remote_targets", 0) > 0 and s.get("remote_total_file_bytes", 0) > 0:
        parts.append(
            _render_savings_bar(
                s.get("remote_known_bytes_downloaded", s.get("remote_bytes_downloaded")),
                s.get("remote_total_file_bytes"),
                s.get("total_http_range_requests"),
                label="Hub Sweep Bandwidth Savings (HTTP 206 Range)",
            )
        )

    sc = s.get("status_counts") or {}
    kpis = [
        ("Models Scanned", _fmt_int(s.get("total_targets", len(results))), f"{s.get('total_shards', 0):,} shard(s)"),
        ("Pass / Partial", _fmt_int(sc.get("PASS", 0) + sc.get("PASS_PARTIAL", 0)), f"PASS={sc.get('PASS', 0)} PARTIAL={sc.get('PASS_PARTIAL', 0)}"),
        ("Warnings", _fmt_int(sc.get("WARN", 0)), "zero/subnormal scales or tied head"),
        ("Fail / Error", _fmt_int(sc.get("FAIL", 0) + sc.get("ERROR", 0) + sc.get("UNSUPPORTED", 0)), f"nonfinite={s.get('total_nonfinite', 0):,} inv={s.get('total_invalid_scales', 0):,}"),
        ("Total Tensors", _fmt_int(s.get("total_tensors", 0)), f"scanned={s.get('total_scanned_tensors', 0):,}"),
        ("Scale Elements", _fmt_int(s.get("total_scale_elements", 0)), f"zero={s.get('total_zero_scales', 0):,} sub={s.get('total_subnormal_scales', 0):,}"),
        ("Total Elapsed", f"{report.get('elapsed_sec', 0):.2f}s", f"workers={report.get('workers', 1)}"),
    ]
    parts.append(
        '<section class="kpi-grid">'
        + "".join(
            f'<div class="kpi"><div class="kpi-label">{_esc(a)}</div><div class="kpi-val">{_esc(b)}</div><div class="kpi-sub">{_esc(c)}</div></div>'
            for a, b, c in kpis
        )
        + "</section>"
    )

    sweep_rows_js: list[dict[str, Any]] = []
    static_trs: list[str] = []
    families: dict[str, int] = {}

    for idx, item in enumerate(results):
        rep = item.get("report") or {}
        rs = rep.get("summary") or {}
        target = str(item.get("target") or "")
        label = target[len("hf://") :] if target.startswith("hf://") else _short_target(target)
        status = str(item.get("status") or "ERROR")
        fam = _quant_family_label(rep) if status != "ERROR" else "ERROR"
        families[fam] = families.get(fam, 0) + 1
        shards = int(rs.get("shards") or 0)
        tensors = int(rs.get("tensor_count") or 0)
        fmt = str(rep.get("format") or item.get("format") or "")

        if fmt in ("safetensors_remote", "gguf_remote"):
            fb = rs.get("total_file_bytes")
            bd = rs.get("bytes_downloaded")
            frac = rs.get("downloaded_fraction")
            skip_pct_s = _fmt_skip_pct(bd, fb, frac)
            xfer = f"{_fmt_bytes(bd)} / {_fmt_bytes(fb)}" + (f" ({skip_pct_s} skip)" if skip_pct_s is not None else "")
            bytes_sort = fb if isinstance(fb, int) else -1
        else:
            fb = rs.get("file_bytes")
            xfer = _fmt_bytes(fb)
            bytes_sort = fb if isinstance(fb, int) else -1

        findings_parts: list[str] = []
        if item.get("error"):
            findings_parts.append(str(item["error"]))
        else:
            nf = int(rs.get("nonfinite_total") or 0)
            inv = int(rs.get("invalid_scales") or 0)
            zs = int(rs.get("zero_scales") or 0)
            sub = int(rs.get("subnormal_scales") or 0)
            nz = int(rs.get("nonzero_constant_groups") or 0)
            unk = int(rs.get("unknown_tensor_count") or 0)
            cci = int(rs.get("config_contract_issues") or 0)
            zsf = rep.get("zero_scale_forensics")
            if nf:
                findings_parts.append(f"{nf:,} nonfinite")
            if inv:
                findings_parts.append(f"{inv:,} invalid UE4M3")
            if cci:
                findings_parts.append(f"{cci:,} contract issue(s)")
            if zs:
                if isinstance(zsf, dict) and zsf.get("diagnosis"):
                    findings_parts.append(
                        f"{zs:,} zero scales ({zsf['whole_zero_rows']:,} whole rows, "
                        f"{zsf['partial_zero_blocks']:,} partial)"
                    )
                else:
                    findings_parts.append(f"{zs:,} zero scales")
            if sub:
                findings_parts.append(f"{sub:,} subnormal scales")
            if nz:
                findings_parts.append(f"{nz:,} dead 4-bit groups")
            if unk:
                findings_parts.append(f"{unk:,} unscanned GGUF tensor(s)")
            if rs.get("tie_word_embeddings") is True and rs.get("has_lm_head_tensor"):
                findings_parts.append("tied lm_head present")
            if rep.get("layout_errors"):
                findings_parts.append(f"{len(rep['layout_errors'])} layout error(s)")
            if not findings_parts:
                if status in ("PASS", "PASS_PARTIAL"):
                    if fmt == "gguf_remote":
                        cb = int(rs.get("checked_quant_blocks") or 0)
                        tb = int(rs.get("total_quant_blocks") or 0)
                        findings_parts.append(f"clean ({cb:,}/{tb:,} quant blocks)")
                    else:
                        findings_parts.append("clean")
                else:
                    fallback = rep.get("reasons") or [status.lower()]
                    findings_parts.append("; ".join(str(r) for r in fallback))
        findings_str = "; ".join(findings_parts)

        # Top affected tensors for expand drawer
        anom_list, _ = _collect_anomalies(rep)
        top_t = [f"[{a['kind']}] {a['tensor']}: {a['count']:,}/{a['size']:,} ({a['detail']})" for a in anom_list[:8]]

        inferred = rs.get("inferred_scale_formats") or {}
        inf_txt = ", ".join(f"{k}->{v}" for k, v in inferred.items())
        meta_bits = []
        if rs.get("scale_elements"):
            meta_bits.append(f"scale_elements={rs['scale_elements']:,}")
        if rs.get("http_range_requests"):
            meta_bits.append(f"range_reqs={rs['http_range_requests']:,}")
        if rep.get("format") == "safetensors_remote":
            meta_bits.append(f"index_verified={rep.get('index_verified')}")
            meta_bits.append(f"etag_verified={rep.get('object_identity_verified')}")
        elif rep.get("format") == "gguf_remote":
            meta_bits.append(f"arch={rs.get('architecture') or 'unknown'}")
            meta_bits.append(f"blocks={rs.get('checked_quant_blocks', 0):,}/{rs.get('total_quant_blocks', 0):,}")
            meta_bits.append(f"etag_verified={rep.get('object_identity_verified')}")
        if inf_txt:
            meta_bits.append(f"inferred_scales=[{inf_txt}]")
        if isinstance(rep.get("zero_scale_forensics"), dict):
            zsf_m = rep["zero_scale_forensics"]
            meta_bits.append(f"zero_scale_pattern={zsf_m.get('diagnosis')}")

        sweep_rows_js.append(
            {
                "index": idx,
                "target": target,
                "label": label,
                "status": status,
                "family": fam,
                "shards": shards,
                "tensors": tensors,
                "total_bytes": bytes_sort,
                "transfer_label": xfer,
                "findings": findings_str,
                "elapsed_sec": float(item.get("elapsed_sec") or 0.0),
                "reasons": list(rep.get("reasons") or []),
                "meta_line": " | ".join(meta_bits),
                "repro_cmd": _repro_cmd("weights", target),
                "top_tensors": top_t,
            }
        )
        static_trs.append(
            f'<tr class="expandable"><td class="mono">{_esc(label)}</td><td>{_badge(status)}</td>'
            f'<td><span class="pill-static">{_esc(fam)}</span></td><td class="num">{shards}</td>'
            f'<td class="num">{tensors:,}</td><td class="mono">{_esc(xfer)}</td>'
            f'<td class="mono">{_esc(findings_str)}</td><td class="num">{float(item.get("elapsed_sec") or 0.0):.2f}s</td></tr>'
        )

    status_pills = ['<button type="button" class="pill active" data-sweep-status="ALL">ALL (' + str(len(results)) + ")</button>"]
    for st in ("PASS", "PASS_PARTIAL", "WARN", "FAIL", "ERROR", "UNSUPPORTED"):
        if sc.get(st, 0) > 0:
            status_pills.append(f'<button type="button" class="pill" data-sweep-status="{st}">{st} ({sc[st]})</button>')

    family_pills = ['<button type="button" class="pill active" data-sweep-family="ALL">All Formats</button>']
    for fam, cnt in sorted(families.items()):
        family_pills.append(f'<button type="button" class="pill" data-sweep-family="{_esc(fam)}">{_esc(fam)} ({cnt})</button>')

    parts.append(f"""
  <section class="card">
    <h2>Scanned Checkpoints <span id="qc-sweep-count" class="muted" style="font-weight:400;font-size:12px">Showing {len(results)} of {len(results)} targets</span></h2>
    <div class="toolbar">
      <div class="pill-row" style="margin:0">{"".join(status_pills)}</div>
      <input type="search" id="qc-sweep-search" class="search-input" placeholder="Search repo, format, or finding...">
    </div>
    <div class="pill-row">{"".join(family_pills)}</div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="sortable" data-sweep-sort="label">Model / Target</th>
            <th class="sortable" data-sweep-sort="status">Verdict</th>
            <th class="sortable" data-sweep-sort="family">Format</th>
            <th class="num sortable" data-sweep-sort="shards">Shards</th>
            <th class="num sortable" data-sweep-sort="tensors">Tensors</th>
            <th class="sortable" data-sweep-sort="total_bytes">Read / Total</th>
            <th>Findings</th>
            <th class="num sortable" data-sweep-sort="elapsed_sec">Elapsed</th>
          </tr>
        </thead>
        <tbody id="qc-sweep-tbody">{"".join(static_trs)}</tbody>
      </table>
    </div>
  </section>""")

    # Say how much was read, not only how big the files are: a remote sweep reads a small part of each file.
    read_bytes = s.get("total_bytes_downloaded")
    if isinstance(read_bytes, int) and s.get("total_file_bytes"):
        size_label = f"{_fmt_bytes(read_bytes)} read of {_fmt_bytes(s.get('total_file_bytes'))}"
    else:
        size_label = f"{_fmt_bytes(s.get('total_file_bytes'))} in files"
    return _render_shell(
        f"Hugging Face Hub Integrity Sweep ({len(results)} Checkpoints)",
        f"{size_label} | {s.get('total_tensors', 0):,} tensors | {s.get('total_scale_elements', 0):,} scale elements",
        str(report.get("overall_status") or report.get("status") or "ERROR"),
        "\n".join(parts),
        {"kind": "sweep", "sweep_rows": sweep_rows_js},
    )


def render_html_report(payload: dict[str, Any]) -> str:
    """Render a self-contained interactive HTML report for weights, gate, fingerprint, or sweep payloads."""
    if not isinstance(payload, dict):
        raise ValueError("HTML report payload must be a dict")
    if payload.get("gate") == "sweep":
        return _render_sweep_html(payload)
    if "overall_status" in payload and "artifact_gates" in payload:
        return _render_gate_html(payload)
    if payload.get("gate") == "fingerprint":
        return _render_fingerprint_html(payload)
    if payload.get("gate") == "weights":
        return _render_weights_html(payload)
    raise ValueError(f"Unsupported report payload for HTML rendering: gate={payload.get('gate')!r}")
