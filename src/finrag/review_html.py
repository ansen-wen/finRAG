"""Self-contained local HTML review page and decision parser for review_queue.

Pure string transformations with no database or file I/O.
"""

import csv
import html
import io
import json
from collections.abc import Mapping, Sequence
from typing import Any

DECISION_STATUSES: tuple[str, ...] = ("approved", "rejected", "edited")

_STYLE = """
body{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:2rem auto;
padding:0 1rem;background:#f7f6f2;color:#1b1b1b;line-height:1.5}
.bar{display:flex;gap:.75rem;flex-wrap:wrap;margin:1rem 0 1.5rem;align-items:center}
button{padding:.5rem .9rem;border:1px solid #222;background:#222;color:#fff;cursor:pointer}
button.sec{background:#fff;color:#222}
.card{background:#fff;border:1px solid #d4cfc7;padding:1.25rem;margin-bottom:1.25rem}
.meta{font-size:.85rem;color:#555;margin-bottom:.5rem}
.badge{display:inline-block;background:#f5e3de;color:#9b2410;padding:.1rem .45rem;
font-size:.8rem;margin-right:.35rem;border:1px solid #e0b9b0}
pre{background:#f3f1ec;padding:.75rem;overflow-x:auto;white-space:pre-wrap;font-size:.9rem}
.opts{display:flex;gap:1rem;margin:.75rem 0}
textarea,input[type=text]{width:100%;box-sizing:border-box;padding:.45rem;margin-top:.3rem;
font:inherit}
""".strip()

_SCRIPT = """
const KEY='finrag_review_queue_v1';
const load=()=>{try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch{return {}}};
const save=s=>localStorage.setItem(KEY,JSON.stringify(s));
function init(){
  const s=load();
  document.querySelectorAll('.card').forEach(c=>{
    const id=c.dataset.id, st=s[id]||{};
    if(st.status){const r=c.querySelector(`input[value="${st.status}"]`);if(r)r.checked=true;}
    if(st.corrected_answer)c.querySelector('.corr').value=st.corrected_answer;
    if(st.note)c.querySelector('.note').value=st.note;
    c.addEventListener('input',()=>{
      const cur=load(), chk=c.querySelector('input[type=radio]:checked');
      cur[id]={status:chk?chk.value:'',corrected_answer:c.querySelector('.corr').value,
        note:c.querySelector('.note').value};
      save(cur);
    });
  });
}
function collect(){
  return Array.from(document.querySelectorAll('.card')).map(c=>{
    const chk=c.querySelector('input[type=radio]:checked');
    return {review_id:Number(c.dataset.id),status:chk?chk.value:'',
      corrected_answer:c.querySelector('.corr').value.trim(),
      note:c.querySelector('.note').value.trim()};
  }).filter(d=>d.status);
}
function copyJson(){navigator.clipboard.writeText(JSON.stringify(collect(),null,2));}
function dl(name,text,type){
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click();
}
function downloadJson(){
  dl('review_decisions.json',JSON.stringify(collect(),null,2),'application/json');
}
function escCsv(v){const s=String(v??'');return /[",\\n]/.test(s)?`"${s.replace(/"/g,'""')}"`:s;}
function downloadCsv(){
  const rows=[['review_id','status','corrected_answer','note']];
  collect().forEach(d=>rows.push([d.review_id,d.status,d.corrected_answer,d.note]));
  dl('review_decisions.csv',rows.map(r=>r.map(escCsv).join(',')).join('\\n'),'text/csv');
}
init();
""".strip()


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _render_evidence(item: Mapping[str, Any]) -> str:
    parts: list[str] = []
    ungrounded = item.get("ungrounded") or []
    if ungrounded:
        parts.append(f"<p><strong>Ungrounded:</strong> {_esc(', '.join(map(str, ungrounded)))}</p>")
    for fact in item.get("facts") or []:
        parts.append(
            f"<pre>FACT [{_esc(fact.get('filing_id'))}] {_esc(fact.get('concept'))}="
            f"{_esc(fact.get('value'))} {_esc(fact.get('unit'))}</pre>"
        )
    for chunk in item.get("passages") or []:
        parts.append(
            f"<pre>CHUNK #{_esc(chunk.get('chunk_id'))} [{_esc(chunk.get('filing_id'))} "
            f"p.{_esc(chunk.get('page'))}]\n{_esc(chunk.get('text'))}</pre>"
        )
    return "\n".join(parts) or "<p><em>No tool evidence retrieved.</em></p>"


def _render_card(item: Mapping[str, Any]) -> str:
    rid = _esc(item["review_id"])
    reasons = "".join(f'<span class="badge">{_esc(r)}</span>' for r in item.get("reasons") or [])
    radios = "".join(
        f'<label><input type="radio" name="st-{rid}" value="{s}"> {s}</label>'
        for s in DECISION_STATUSES
    )
    return (
        f'<div class="card" data-id="{rid}">'
        f'<div class="meta">#{rid} | {_esc(item.get("created_at"))} | '
        f"{_esc(item.get('principal'))} ({_esc(item.get('role'))})</div>"
        f"<div>{reasons}</div>"
        f"<p><strong>Question:</strong> {_esc(item.get('question'))}</p>"
        f"<p><strong>Model answer:</strong></p><pre>{_esc(item.get('answer'))}</pre>"
        f"<details><summary>Evidence</summary>{_render_evidence(item)}</details>"
        f'<div class="opts">{radios}</div>'
        f'<label>Corrected answer (required if edited)<textarea class="corr" rows="2">'
        f"</textarea></label>"
        f'<label>Note<input type="text" class="note"></label>'
        f"</div>"
    )


def render_review_page(items: Sequence[Mapping[str, Any]]) -> str:
    """Render a self-contained local HTML review page for pending review_queue items."""
    cards = "\n".join(_render_card(item) for item in items)
    body = cards or "<p>No pending items in review_queue.</p>"
    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<title>finRAG Human Review Queue</title>"
        f"<style>{_STYLE}</style></head><body>"
        "<h1>finRAG Human Review Queue</h1>"
        f"<p>{len(items)} pending item(s). Choices persist in browser localStorage.</p>"
        '<div class="bar">'
        '<button onclick="downloadJson()">Download JSON</button>'
        '<button class="sec" onclick="downloadCsv()">Download CSV</button>'
        '<button class="sec" onclick="copyJson()">Copy JSON</button>'
        "</div>"
        f"{body}<script>{_SCRIPT}</script></body></html>"
    )


def _normalize_decision(row: Mapping[str, Any]) -> dict[str, Any] | None:
    status = str(row.get("status", "")).strip().lower()
    if not status:
        return None
    if status not in DECISION_STATUSES:
        raise ValueError(f"Invalid review status {status!r}; expected {DECISION_STATUSES}")
    raw_id = row.get("review_id")
    if raw_id is None or str(raw_id).strip() == "":
        raise ValueError("Decision row is missing review_id.")
    review_id = int(raw_id)
    corrected = str(row.get("corrected_answer") or "").strip() or None
    if status == "edited" and not corrected:
        raise ValueError(f"Review #{review_id} marked 'edited' requires corrected_answer.")
    note = str(row.get("note") or "").strip() or None
    return {
        "review_id": review_id,
        "status": status,
        "corrected_answer": corrected,
        "note": note,
    }


def parse_review_decisions(content: str) -> list[dict[str, Any]]:
    """Parse human review decisions from JSON or CSV text (BOM-tolerant)."""
    cleaned = content.lstrip("\ufeff").strip()
    if not cleaned:
        raise ValueError("Decision file is empty.")
    rows: list[Mapping[str, Any]]
    if cleaned.startswith(("{", "[")):
        loaded = json.loads(cleaned)
        if isinstance(loaded, dict) and "decisions" in loaded:
            loaded = loaded["decisions"]
        if not isinstance(loaded, list):
            raise ValueError("JSON decisions must be a list or {'decisions': [...]}.")
        rows = loaded
    else:
        rows = list(csv.DictReader(io.StringIO(cleaned)))
    decisions = [d for row in rows if (d := _normalize_decision(row)) is not None]
    if not decisions:
        raise ValueError("No non-empty review decisions found.")
    return decisions
