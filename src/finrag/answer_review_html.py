"""Self-contained HTML review pages for answer audits and error categories (pure).

A page lists items, each with the question, the gold answer, the evidence, the model answer
and the reasons of every judge. The reviewer picks one option per item and may add a note;
choices are kept in the browser (localStorage, under a key unique to the page) and a button
produces them as text and as a CSV file. Nothing is preselected, except the proposed
category on an error page, which the reviewer can change.
"""

import html
import json
from collections.abc import Mapping, Sequence
from typing import Any

from .answer_review import AUDIT_COLUMNS, ERROR_COLUMNS
from .answer_stats import ERROR_CATEGORIES

VERDICT_LABELS = {
    "correct": "correct",
    "partially_correct": "partially correct",
    "incorrect": "incorrect",
    "refused": "refused",
}
_STYLE = """
body{font:15px/1.6 -apple-system,system-ui,sans-serif;max-width:900px;margin:0 auto;padding:16px}
section{border:1px solid #d0d0d5;border-radius:10px;padding:14px 18px;margin:18px 0}
pre{white-space:pre-wrap;background:#f5f5f7;padding:10px;border-radius:6px;font:13px/1.5 monospace}
.opts label{margin-right:14px;white-space:nowrap;display:inline-block}
.note{display:block;width:95%;margin-top:6px;padding:4px}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd;z-index:5}
button{padding:6px 12px;margin-right:8px} textarea{width:100%;height:120px;font:12px monospace}
.proposal{background:#fff8e1;padding:4px 8px;border-radius:4px}
""".strip()
_SCRIPT = """
const K=__KEY__, COLS=__COLS__, PRE=__PRE__;
let S={};try{S=JSON.parse(localStorage.getItem(K)||"{}")}catch(e){}
function save(){try{localStorage.setItem(K,JSON.stringify(S))}catch(e){}}
function count(){document.getElementById("n").textContent=rows().length}
document.querySelectorAll("input[type=radio]").forEach(r=>{
 const v=(S[r.name]||{}).v||(S[r.name]===undefined?PRE[r.name]:undefined);
 if(v===r.value)r.checked=true;
 r.onchange=()=>{S[r.name]=Object.assign(S[r.name]||{},{v:r.value});save();count()}});
document.querySelectorAll(".note").forEach(n=>{const k=n.dataset.note;n.value=(S[k]||{}).t||"";
 n.oninput=()=>{S[k]=Object.assign(S[k]||{},{t:n.value});save()}});
function rows(){return Array.from(document.querySelectorAll("section")).map(s=>{
 const c=s.querySelector("input[type=radio]:checked");
 return c?[s.dataset.id,c.value,s.querySelector(".note").value]:null}).filter(Boolean)}
function out(){document.getElementById("o").value=rows().map(r=>r.join(" | ")).join("\\n")}
const q=c=>'"'+c.replace(/"/g,'""')+'"';
function dl(){const t=COLS.join(",")+"\\n"+rows().map(r=>r.map(q).join(",")).join("\\n");
 const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([t],{type:"text/csv"}));
 a.download=K+".csv";a.click()}
count();
""".strip()


def _e(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _card(item: Mapping[str, Any], options: Sequence[tuple[str, str]]) -> str:
    qid = _e(item["id"])
    evidence = "".join(
        f"<details><summary>Evidence {i + 1} ({_e(x.get('label'))})</summary>"
        f"<pre>{_e(x.get('text'))}</pre></details>"
        for i, x in enumerate(item.get("evidence") or [])
    )
    judges = "".join(
        f"<p><b>{_e(j['name'])}: {_e(j.get('verdict'))}.</b> {_e(j.get('reason'))}</p>"
        for j in item.get("judges") or []
    )
    radios = "".join(
        f'<label><input type="radio" name="{qid}" value="{_e(v)}"> {_e(t)}</label>'
        for v, t in options
    )
    proposal = item.get("proposal")
    proposed = (
        f'<p class="proposal">Proposed: <b>{_e(proposal["category"])}</b>. '
        f"{_e(proposal.get('reason'))}</p>"
        if proposal
        else ""
    )
    return (
        f'<section data-id="{qid}"><h2>{qid[-5:]} · {_e(item.get("company"))}</h2>'
        f"<p><b>Question:</b> {_e(item.get('question'))}</p>"
        f"<p><b>Gold answer:</b> {_e(item.get('gold_answer'))}</p>{evidence}"
        f"<details open><summary>Model answer</summary>"
        f"<pre>{_e(item.get('answer'))}</pre></details>"
        f"<details><summary>Judge reasons</summary>{judges}</details>{proposed}"
        f'<div class="opts">{radios}'
        f'<input class="note" placeholder="Note (optional)" data-note="{qid}"></div></section>'
    )


def render_page(
    title: str,
    storage_key: str,
    items: Sequence[Mapping[str, Any]],
    options: Sequence[tuple[str, str]],
    columns: Sequence[str],
) -> str:
    """Render one review page; options are (value, label) pairs, columns the CSV header."""
    preselected = {i["id"]: i["proposal"]["category"] for i in items if i.get("proposal")}
    script = (
        _SCRIPT.replace("__KEY__", json.dumps(storage_key))
        .replace("__COLS__", json.dumps(list(columns)))
        .replace("__PRE__", json.dumps(preselected))
    )
    cards = "".join(_card(item, options) for item in items)
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{_e(title)}</title>'
        f"<style>{_STYLE}</style></head><body>"
        f'<div id="bar"><b>{_e(title)}</b>: {len(items)} items. Decided <span id="n">0</span>. '
        '<button onclick="out()">Show decisions</button>'
        '<button onclick="dl()">Download CSV</button></div>'
        "<p>Choose one option per item. Choices are kept in this browser. When done, click "
        "Show decisions and copy the text, or download the CSV.</p>"
        f'{cards}<h3>Decisions</h3><textarea id="o" readonly></textarea>'
        f"<script>{script}</script></body></html>"
    )


def render_audit_page(items: Sequence[Mapping[str, Any]], storage_key: str) -> str:
    """Render the audit page: verdict choices, CSV columns question_id, human_verdict, note."""
    return render_page(
        "Audit of answers on which both judges agree",
        storage_key,
        items,
        list(VERDICT_LABELS.items()),
        AUDIT_COLUMNS,
    )


def render_error_page(items: Sequence[Mapping[str, Any]], storage_key: str) -> str:
    """Render the error-category page; items may carry a preselected proposal."""
    return render_page(
        "Error categories of answers not judged correct",
        storage_key,
        items,
        [(c, c) for c in ERROR_CATEGORIES],
        ERROR_COLUMNS,
    )
