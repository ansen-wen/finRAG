"""Render the static self-contained interactive replay HTML page for finRAG."""

from __future__ import annotations

import json
from typing import Any

CSS = """
:root {
  --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #475569;
  --border: #cbd5e1; --accent: #2563eb; --accent-soft: #dbeafe;
  --ok: #166534; --ok-bg: #dcfce7; --warn: #92400e; --warn-bg: #fef3c7;
  --bad: #991b1b; --bad-bg: #fee2e2; --code: #f1f5f9;
}
[data-theme="dark"] {
  --bg: #0f172a; --card: #1e293b; --text: #f1f5f9; --muted: #94a3b8;
  --border: #334155; --accent: #60a5fa; --accent-soft: #1e3a8a;
  --ok: #86efac; --ok-bg: #14532d; --warn: #fcd34d; --warn-bg: #78350f;
  --bad: #fca5a5; --bad-bg: #7f1d1d; --code: #0b1220;
}
* { box-sizing: border-box; }
body {
  margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  background: var(--bg); color: var(--text); line-height: 1.5;
}
.wrap { max-width: 1140px; margin: 0 auto; padding: 20px 16px 48px; }
header {
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
  gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px;
}
h1 { margin: 0; font-size: 1.45rem; }
.sub { color: var(--muted); font-size: 0.9rem; margin-top: 2px; }
.btn {
  border: 1px solid var(--border); background: var(--card); color: var(--text);
  padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 0.85rem;
}
.btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
.tabs { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 16px; }
.grid { display: grid; grid-template-columns: 310px 1fr; gap: 16px; }
@media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
.card {
  background: var(--card); border: 1px solid var(--border); border-radius: 8px;
  padding: 14px; margin-bottom: 14px;
}
.list-item {
  width: 100%; text-align: left; border: 1px solid var(--border); background: var(--card);
  color: var(--text); padding: 10px; border-radius: 6px; margin-bottom: 8px; cursor: pointer;
}
.list-item.active { border-color: var(--accent); background: var(--accent-soft); }
.badge {
  display: inline-block; font-size: 0.75rem; padding: 2px 8px; border-radius: 999px;
  font-weight: 600; background: var(--code); color: var(--muted);
}
.badge.ok { background: var(--ok-bg); color: var(--ok); }
.badge.warn { background: var(--warn-bg); color: var(--warn); }
.badge.bad { background: var(--bad-bg); color: var(--bad); }
pre, code {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem;
  background: var(--code); border-radius: 6px;
}
pre { padding: 10px; overflow-x: auto; white-space: pre-wrap; margin: 6px 0; }
table { width: 100%; border-collapse: collapse; font-size: 0.86rem; margin-top: 8px; }
th, td { border-bottom: 1px solid var(--border); padding: 7px 8px; text-align: left; }
th { color: var(--muted); font-weight: 600; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; }
.kpi {
  background: var(--card); border: 1px solid var(--border);
  border-radius: 8px; padding: 10px;
}
.kpi .val { font-size: 1.3rem; font-weight: 700; }
.kpi .lbl { font-size: 0.78rem; color: var(--muted); }
.controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }
select, input[type="text"] {
  padding: 6px 10px; border: 1px solid var(--border); border-radius: 6px;
  background: var(--card); color: var(--text); font-size: 0.85rem;
}
.hidden { display: none; }
""".strip()

JS = """
const DATA = __PAYLOAD__;
let activeTab = "governance";
let activeScenarioId = DATA.scenarios[0].id;
let activeRole = "analyst";

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function badgeClass(status) {
  const s = String(status || "").toLowerCase();
  if (s.includes("pass") || s === "correct") return "ok";
  if (s.includes("flag") || s.includes("partial")) return "warn";
  if (s.includes("refus") || s.includes("block") || s === "incorrect" || s === "error") {
    return "bad";
  }
  return "";
}

function setTab(tab) {
  activeTab = tab;
  document.querySelectorAll("[data-tab]").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tab);
  });
  document.querySelectorAll("[data-panel]").forEach((p) => {
    p.classList.toggle("hidden", p.dataset.panel !== tab);
  });
}

function renderRoleInfo() {
  const rules = {
    admin: "Full read across all 32 companies + review_queue write "
      + "(finrag_app RLS bypassed only via admin principal).",
    analyst: "Read access across all 32 companies via finrag_app RLS; "
      + "review_queue and audit_log write restricted.",
    restricted: "Allowlisted to PepsiCo only: SET LOCAL ROLE finrag_app; "
      + "app.allowed_companies = 'PepsiCo'. Other companies return 0 rows.",
  };
  document.getElementById("role-summary").textContent = rules[activeRole] || "";
}

function renderGovernance() {
  const listEl = document.getElementById("scenario-list");
  listEl.innerHTML = DATA.scenarios.map((sc) =>
    `<button class="list-item ${sc.id === activeScenarioId ? "active" : ""}" `
    + `onclick="selectScenario('${esc(sc.id)}')">
      <div><strong>${esc(sc.title)}</strong></div>
      <div class="sub">${esc(sc.badge)}</div>
    </button>`
  ).join("");
  const sc = DATA.scenarios.find((x) => x.id === activeScenarioId) || DATA.scenarios[0];
  const toolsHtml = sc.tool_calls.length
    ? sc.tool_calls.map((t) =>
        `<div class="card"><strong>${esc(t.tool)}</strong>
         <pre>${esc(JSON.stringify(t.input, null, 2))}</pre>
         <div class="sub">${esc(t.summary)}</div></div>`
      ).join("")
    : `<div class="sub">No tool calls executed (blocked pre-flight).</div>`;
  const reasons = (sc.guardrail.reasons || []).map((r) => `<li>${esc(r)}</li>`).join("");
  document.getElementById("scenario-detail").innerHTML = `
    <div class="card">
      <span class="badge ${badgeClass(sc.guardrail.status)}">${esc(sc.guardrail.status)}</span>
      <span class="badge">${esc(sc.model_calls)} LLM calls</span>
      <span class="badge">${esc(sc.latency_ms)} ms</span>
      <h3 style="margin:8px 0 4px">${esc(sc.prompt)}</h3>
      <div class="sub">Principal role: <code>${esc(sc.role)}</code></div>
    </div>
    <div class="card"><strong>Answer &amp; Citations</strong><p>${esc(sc.answer)}</p>
      ${reasons ? `<strong>Guardrail reasons</strong><ul>${reasons}</ul>` : ""}
      ${sc.guardrail.queue_status
        ? `<div class="sub">Review queue: ${esc(sc.guardrail.queue_status)}</div>` : ""}
    </div>
    <div><strong>Tool Calls &amp; Audit Trail</strong>${toolsHtml}</div>`;
}

function selectScenario(id) { activeScenarioId = id; renderGovernance(); }

function renderTables() {
  document.getElementById("retrieval-tbody").innerHTML = DATA.retrieval_rows.map((r) =>
    `<tr><td>${esc(r.label)}</td><td>${r.r1.toFixed(3)}</td><td>${r.r5.toFixed(3)}</td>
     <td>${r.r20.toFixed(3)}</td><td>${r.mrr.toFixed(3)}</td><td>${r.doc_r5.toFixed(3)}</td>
     <td>${r.cpu_s.toFixed(2)}s</td></tr>`
  ).join("");
  document.getElementById("answer-tbody").innerHTML = DATA.answer_rows.map((r) =>
    `<tr><td>${esc(r.label)}</td><td>${r.judge_acc.toFixed(3)}</td>
     <td>${r.human_acc !== null ? r.human_acc.toFixed(3) : "-"}</td>
     <td>${r.correct_or_partial.toFixed(3)}</td><td>${r.refusal.toFixed(3)}</td>
     <td>${r.evidence_hit.toFixed(3)}</td><td>${r.median_s.toFixed(1)}s</td>
     <td>$${r.agent_usd.toFixed(4)}</td></tr>`
  ).join("");
  document.getElementById("negatives-box").innerHTML = DATA.notes.negative_results.map((n) =>
    `<div class="card"><strong>${esc(n.title)}</strong>`
    + `<div class="sub">${esc(n.detail)}</div></div>`
  ).join("");
}

function renderTraces() {
  const cat = document.getElementById("trace-cat").value;
  const q = document.getElementById("trace-search").value.trim().toLowerCase();
  const filtered = DATA.traces.filter((t) => {
    if (cat !== "all" && t.category !== cat) return false;
    if (q && !(`${t.question_id} ${t.company}`.toLowerCase().includes(q))) return false;
    return true;
  });
  document.getElementById("trace-list").innerHTML = filtered.map((t) =>
    `<div class="card">
      <div class="controls" style="justify-content:space-between;margin-bottom:4px">
        <strong>${esc(t.question_id)} (${esc(t.company)} | ${esc(t.question_type)})</strong>
        <div>
          <span class="badge">${esc(t.category)}</span>
          <span class="badge ${badgeClass(t.baseline_verdict)}">`
            + `base: ${esc(t.baseline_verdict)}</span>
          <span class="badge ${badgeClass(t.rerank_verdict)}">`
            + `rerank: ${esc(t.rerank_verdict)}</span>
        </div>
      </div>
      <div class="sub">Evidence hit: ${esc(t.evidence_hit)} | `
        + `Calls: ${esc(t.model_calls)} | Latency: ${esc(t.seconds)}s</div>
      <p style="margin:8px 0">${esc(t.answer)}</p>
      ${t.disputed_reason
        ? `<div class="sub"><strong>Disputed:</strong> ${esc(t.disputed_reason)}</div>` : ""}
      <div class="sub"><strong>Judge note:</strong> ${esc(t.judge_reason)}</div>
      <pre>${esc(JSON.stringify(t.tool_calls, null, 2))}</pre>
    </div>`
  ).join("") || `<div class="card">No matching traces.</div>`;
}

function renderLimitations() {
  document.getElementById("limitations-list").innerHTML = DATA.notes.limitations
    .map((l) => `<li>${esc(l)}</li>`).join("");
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme");
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
}

window.addEventListener("DOMContentLoaded", () => {
  renderRoleInfo();
  renderGovernance();
  renderTables();
  renderTraces();
  renderLimitations();
});
""".strip()


def render_demo_html(payload: dict[str, Any]) -> str:
    """Render the self-contained static HTML demo page from a payload dict."""
    meta = payload["meta"]
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    script = JS.replace("__PAYLOAD__", safe_json)
    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="en" data-theme="light">',
            "<head>",
            '<meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            "<title>finRAG Interactive Replay &amp; Evaluation Explorer</title>",
            f"<style>{CSS}</style>",
            "</head>",
            "<body>",
            '<div class="wrap">',
            _header_html(meta),
            _kpis_html(meta),
            _tabs_html(),
            _governance_panel_html(),
            _eval_panel_html(),
            _arch_panel_html(),
            "</div>",
            f"<script>{script}</script>",
            "</body>",
            "</html>",
            "",
        ]
    )


def _header_html(meta: dict[str, Any]) -> str:
    return (
        "<header><div>"
        "<h1>finRAG Interactive Replay &amp; 150-Question Explorer</h1>"
        f'<div class="sub">Single PostgreSQL + pgvector | {meta["filings"]} SEC 10-K filings | '
        f"{meta['companies']} companies | {meta['questions']} FinanceBench questions</div>"
        '</div><button class="btn" onclick="toggleTheme()">Toggle Theme</button></header>'
    )


def _kpis_html(meta: dict[str, Any]) -> str:
    cards = [
        ("90.0%", "Best 150q Accuracy (human-reviewed)"),
        ("0.593", "Reranked Page R@5 (+0.120)"),
        (f"{meta['chunks']:,}", "PostgreSQL Vector Chunks"),
        (f"{meta['xbrl_facts']:,}", "SEC XBRL Facts"),
        (str(meta["disputed_count"]), "Disputed Gold Answers"),
    ]
    inner = "".join(
        f'<div class="kpi"><div class="val">{v}</div><div class="lbl">{k}</div></div>'
        for v, k in cards
    )
    return f'<div class="kpis" style="margin-bottom:16px">{inner}</div>'


def _tabs_html() -> str:
    return (
        '<div class="tabs">'
        '<button class="btn active" data-tab="governance" '
        "onclick=\"setTab('governance')\">Governance &amp; Replay Traces</button>"
        '<button class="btn" data-tab="eval" '
        "onclick=\"setTab('eval')\">150-Question Results &amp; Real Traces</button>"
        '<button class="btn" data-tab="arch" '
        "onclick=\"setTab('arch')\">Architecture &amp; Limitations</button>"
        "</div>"
    )


def _governance_panel_html() -> str:
    return (
        '<section data-panel="governance">'
        '<div class="card"><div class="controls">'
        "<strong>Interactive RBAC + RLS Simulator:</strong>"
        '<select onchange="activeRole=this.value;renderRoleInfo()">'
        '<option value="analyst" selected>analyst (all 32 companies, read-only)</option>'
        '<option value="restricted">restricted (allowed_companies=[PepsiCo])</option>'
        '<option value="admin">admin (full access + review_queue write)</option>'
        "</select></div>"
        '<div id="role-summary" class="sub"></div></div>'
        '<div class="grid"><div id="scenario-list"></div><div id="scenario-detail"></div></div>'
        "</section>"
    )


def _eval_panel_html() -> str:
    return (
        '<section data-panel="eval" class="hidden">'
        '<div class="card"><strong>150-Question Retrieval &amp; Reranking (parsed scope)</strong>'
        "<table><thead><tr><th>Mode / Reranker</th><th>R@1</th><th>R@5</th><th>R@20</th>"
        "<th>MRR</th><th>Doc R@5</th><th>CPU/q</th></tr></thead>"
        '<tbody id="retrieval-tbody"></tbody></table></div>'
        '<div class="card"><strong>150-Question End-to-End Answers (azure:gpt-6-luna)</strong>'
        "<table><thead><tr><th>Configuration</th><th>Judge Acc</th><th>Human Acc</th>"
        "<th>Correct/Part</th><th>Refusal</th><th>Evid Hit</th><th>Median</th>"
        "<th>Agent Cost</th></tr></thead>"
        '<tbody id="answer-tbody"></tbody></table></div>'
        '<div id="negatives-box"></div>'
        '<div class="card"><div class="controls">'
        "<strong>Representative 150q Traces (No FinanceBench verbatim questions):</strong>"
        '<select id="trace-cat" onchange="renderTraces()">'
        '<option value="all">All categories</option>'
        '<option value="rerank-rescue">Rerank rescues (4)</option>'
        '<option value="disputed-reference">Disputed references</option>'
        '<option value="refusal-or-error">Refusal / Error</option>'
        '<option value="verified-correct">Verified correct</option></select>'
        '<input id="trace-search" type="text" placeholder="Filter by ID or company..." '
        'oninput="renderTraces()"></div>'
        '<div id="trace-list"></div></div></section>'
    )


def _arch_panel_html() -> str:
    return (
        '<section data-panel="arch" class="hidden">'
        '<div class="card"><strong>Single-PostgreSQL Pipeline &amp; Isolation</strong>'
        "<pre>PDFs (pypdfium2) + SEC XBRL --&gt; Neon PostgreSQL "
        "(filings, chunks, facts, audit_log, review_queue)\n"
        "  --&gt; Two-Layer RBAC + finrag_app RLS --&gt; "
        "Agent (search_filings + get_fact + opt-in v2-m3-int8)\n"
        "  --&gt; Pre-Flight &amp; Post-Gen Guardrails --&gt; "
        "Human Review Queue (CLI + HTML sheet)</pre></div>"
        '<div class="card"><strong>Sample Limitations &amp; License</strong>'
        '<ul id="limitations-list"></ul></div></section>'
    )
