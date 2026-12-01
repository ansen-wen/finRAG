"""Tests for audit sampling, proposals, review CSV application and the review pages."""

import copy
import json
import sys
from pathlib import Path

import pytest

from finrag.answer_review import (
    apply_audit_review,
    apply_error_review,
    audit_candidates,
    error_records,
    parse_review_csv,
    sample_audit,
    validate_proposals,
)
from finrag.answer_review_html import render_audit_page, render_error_page

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import answer_report  # noqa: E402


def _rec(qid, first, second=None, human=None, error=None):
    rec = {"question_id": qid, "question_type": "t", "company": "Co", "answer": f"ans {qid}"}
    if error:
        rec["error"] = error
        return rec
    rec["judge"] = {"verdict": first, "reason": f"r1 {qid}"}
    if second:
        rec["second_judge"] = {"verdict": second, "reason": f"r2 {qid}"}
    if human:
        rec["human_verdict"] = human
    return rec


def _records():
    rows = [_rec(f"q{i:02d}", "correct", "correct") for i in range(30)]
    rows += [
        _rec("q30", "correct", "incorrect"),  # judges disagree
        _rec("q31", "correct", "correct", human="partially_correct"),  # already reviewed
        _rec("q32", None, error="RuntimeError"),
        _rec("q33", "incorrect", "incorrect"),
    ]
    return rows


def test_audit_candidates_need_agreement_and_no_human_verdict():
    ids = audit_candidates(_records())
    assert "q30" not in ids and "q31" not in ids and "q32" not in ids
    assert "q33" in ids and len(ids) == 31 and ids == sorted(ids)


def test_audit_sampling_is_deterministic_and_seeded():
    a = sample_audit(_records(), 20, 20261130)
    assert a == sample_audit(list(reversed(_records())), 20, 20261130)
    assert len(set(a)) == 20 and set(a) <= set(audit_candidates(_records()))
    assert a != sample_audit(_records(), 20, 1)
    with pytest.raises(ValueError):
        sample_audit(_records(), 99, 1)


def test_error_records_are_the_not_correct_ones():
    assert [r["question_id"] for r in error_records(_records())] == ["q31", "q32", "q33"]


def test_proposal_validation():
    records = _records()
    ok = {"q33": {"category": "incomplete", "reason": "x"}}
    assert validate_proposals(ok, records)["q33"]["category"] == "incomplete"
    with pytest.raises(ValueError, match="unknown category"):
        validate_proposals({"q33": {"category": "nonsense"}}, records)
    with pytest.raises(ValueError, match="not among"):
        validate_proposals({"q00": {"category": "other"}}, records)
    with pytest.raises(ValueError, match="unknown category"):
        validate_proposals({"q33": "other"}, records)


def test_parse_review_csv_tolerates_bom_and_rejects_bad_files():
    text = "﻿question_id,human_verdict,human_note\nq01,correct,ok\n"
    assert (
        parse_review_csv(text, ("question_id", "human_verdict"))["q01"]["human_verdict"]
        == "correct"
    )
    with pytest.raises(ValueError, match="missing columns"):
        parse_review_csv("question_id,x\nq01,1\n", ("question_id", "human_verdict"))
    with pytest.raises(ValueError, match="duplicate"):
        parse_review_csv(
            "question_id,human_verdict\nq01,a\nq01,b\n", ("question_id", "human_verdict")
        )
    with pytest.raises(ValueError, match="no rows"):
        parse_review_csv("question_id,human_verdict\n", ("question_id", "human_verdict"))


def _data():
    data = {
        "run": {"audit_sample": {"ids": ["q01", "q02"], "seed": 1, "n": 2}},
        "records": _records(),
    }
    return copy.deepcopy(data)


def test_apply_audit_review_writes_verdict_note_and_flag():
    data = _data()
    rows = {"q01": {"human_verdict": "correct", "human_note": "fine"}}
    assert apply_audit_review(data, rows, "entered through page") == ["q01"]
    rec = next(r for r in data["records"] if r["question_id"] == "q01")
    assert rec["human_verdict"] == "correct" and rec["audit"] is True
    assert rec["human_note"] == "entered through page: fine"
    other = next(r for r in data["records"] if r["question_id"] == "q02")
    assert "human_verdict" not in other


def test_apply_audit_review_refusals_write_nothing():
    data = _data()
    before = copy.deepcopy(data)
    with pytest.raises(ValueError, match="not in the audit sample"):
        apply_audit_review(data, {"q05": {"human_verdict": "correct"}}, "x")
    with pytest.raises(ValueError, match="verdict"):
        apply_audit_review(data, {"q01": {"human_verdict": "maybe"}}, "x")
    with pytest.raises(ValueError, match="verdict"):
        apply_audit_review(
            data, {"q01": {"human_verdict": ""}, "q02": {"human_verdict": "correct"}}, "x"
        )
    assert data == before
    no_sample = {"run": {}, "records": _records()}
    with pytest.raises(ValueError, match="no audit_sample"):
        apply_audit_review(no_sample, {"q01": {"human_verdict": "correct"}}, "x")


def test_apply_error_review():
    data = _data()
    rows = {"q33": {"error_category": "incomplete", "error_note": "missing part"}}
    assert apply_error_review(data, rows, "via page") == ["q33"]
    rec = next(r for r in data["records"] if r["question_id"] == "q33")
    assert rec["error_category"] == "incomplete" and rec["error_note"] == "via page: missing part"
    assert all("error_category" not in r for r in data["records"] if r["question_id"] != "q33")
    with pytest.raises(ValueError, match="not-correct"):
        apply_error_review(data, {"q00": {"error_category": "other"}}, "x")
    with pytest.raises(ValueError, match="category"):
        apply_error_review(data, {"q33": {"error_category": "made_up"}}, "x")


def _item(qid, proposal=None):
    return {
        "id": qid,
        "company": "Co",
        "question": f"Question <{qid}>?",
        "gold_answer": "gold",
        "evidence": [{"label": "DOC, page 3", "text": "evidence text"}],
        "answer": "model answer",
        "judges": [{"name": "first judge", "verdict": "correct", "reason": "because"}],
        "proposal": proposal,
    }


def test_audit_page_has_every_item_key_and_escaped_text():
    page = render_audit_page([_item("q01"), _item("q02")], "audit-key-1")
    assert 'data-id="q01"' in page and 'data-id="q02"' in page
    assert '"audit-key-1"' in page and "Question &lt;q01&gt;?" in page
    assert "partially correct" in page and "gold" in page and "evidence text" in page
    assert "because" in page and "Download CSV" in page and "question_id" in page
    assert " checked" not in page  # no radio is preselected in the markup
    assert "PRE={}" in page.replace(" ", "")  # no preselected choices


def test_error_page_lists_categories_and_preselects_only_the_proposal_in_data():
    page = render_error_page([_item("q33", {"category": "incomplete", "reason": "why"})], "err-key")
    assert 'value="retrieval_miss"' in page and 'value="reference_disputed"' in page
    assert "Proposed: <b>incomplete</b>" in page and '"err-key"' in page
    assert json.dumps({"q33": "incomplete"}) in page


def test_cli_end_to_end_on_a_small_result(tmp_path, monkeypatch):
    result = tmp_path / "res.json"
    result.write_text(json.dumps({"run": {"model": "m"}, "records": _records()}), encoding="utf-8")
    question = {
        "question": "Q?",
        "answer": "A",
        "evidence": [{"doc_name": "D", "evidence_page_num": 1}],
    }
    monkeypatch.setattr(
        answer_report, "load_questions", lambda: {f"q{i:02d}": question for i in range(40)}
    )
    monkeypatch.setattr(answer_report, "REVIEW", tmp_path)
    args = answer_report.build_parser().parse_args(
        ["audit-sample", str(result), "--n", "5", "--seed", "7"]
    )
    answer_report.audit_sample(args)
    stored = json.loads(result.read_text(encoding="utf-8"))["run"]["audit_sample"]
    assert stored["seed"] == 7 and len(stored["ids"]) == 5
    assert (tmp_path / "audit-res.html").exists()
    csv = tmp_path / "audit.csv"
    outside = next(f"q{i:02d}" for i in range(30) if f"q{i:02d}" not in stored["ids"])
    csv.write_text(f"question_id,human_verdict,human_note\n{outside},correct,\n", encoding="utf-8")
    apply = answer_report.build_parser().parse_args(
        ["apply-review", str(result), str(csv), "--kind", "audit", "--note", "n"]
    )
    with pytest.raises(SystemExit, match="not in the audit sample"):
        answer_report.apply_review(apply)


def test_evidence_label_shows_the_one_based_pdf_page():
    question = {
        "question": "Q?",
        "answer": "A",
        "evidence": [
            {"doc_name": "JPMORGAN_2021Q1_10Q", "evidence_page_num": 18, "evidence_text": "t"}
        ],
    }
    item = answer_report.item_for({"question_id": "q1", "answer": "x"}, question)
    assert item["evidence"][0]["label"] == "JPMORGAN_2021Q1_10Q, page 19"


def test_stats_json_stores_repository_relative_paths(tmp_path, monkeypatch):
    root = answer_report.ROOT
    result = tmp_path / "res.json"
    result.write_text(json.dumps({"run": {}, "records": _records()}), encoding="utf-8")
    out = tmp_path / "stats.json"
    args = answer_report.build_parser().parse_args(["stats", str(result), "--out", str(out)])
    monkeypatch.setattr(answer_report, "disputed_ids", lambda path: [])
    answer_report.stats(args)
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["disputed_manifest"] == "manifests/financebench_disputed_answers.json"
    assert report["result"] == str(result)  # outside the repository: kept as given
    assert answer_report.repo_relative(root / "results" / "a.json") == "results/a.json"
    assert answer_report.repo_relative(Path("results/a.json")) == "results/a.json"
