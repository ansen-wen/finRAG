"""Tests for SEC snapshot helpers: manifests, the newest snapshot and changed companies."""

import json

import pytest

from finrag import sec_facts_pipeline
from finrag.sec_facts_pipeline import (
    MANIFEST_NAME,
    changed_companies,
    latest_snapshot,
    read_manifest,
    take_snapshot,
)
from tests.sec_fixture import SAMPLE_SEC_COMPANY, companyfacts


def manifest(**hashes):
    return {"companies": [{"company": c, "sha256": h} for c, h in hashes.items()]}


def test_changed_companies_lists_new_and_changed_hashes():
    baseline = manifest(A="1", B="2")
    snapshot = manifest(A="1", B="3", C="4")
    assert changed_companies(baseline, snapshot) == ["B", "C"]


def test_latest_snapshot_ignores_folders_without_manifest(tmp_path):
    for name in ("2099-01-01", "2099-01-08"):
        (tmp_path / name).mkdir()
        (tmp_path / name / MANIFEST_NAME).write_text("{}", encoding="utf-8")
    (tmp_path / "2099-01-15").mkdir()  # an interrupted download writes no manifest
    assert latest_snapshot(tmp_path).name == "2099-01-08"


def test_latest_snapshot_raises_when_none(tmp_path):
    with pytest.raises(FileNotFoundError):
        latest_snapshot(tmp_path / "missing")


def test_read_manifest_rejects_other_json(tmp_path):
    path = tmp_path / "m.json"
    path.write_text(json.dumps({"documents": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="companies"):
        read_manifest(path)


def test_take_snapshot_writes_files_then_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(sec_facts_pipeline, "COMPANIES", [SAMPLE_SEC_COMPANY])
    data = json.dumps(companyfacts()).encode()
    lines = []
    result = take_snapshot(
        tmp_path / MANIFEST_NAME, tmp_path, "2099-01-01", lambda url: data, lines.append
    )
    assert (tmp_path / SAMPLE_SEC_COMPANY.file_name).read_bytes() == data
    assert read_manifest(tmp_path / MANIFEST_NAME) == result
    assert result["source"]["retrieved"] == "2099-01-01"
    assert len(lines) == 2
