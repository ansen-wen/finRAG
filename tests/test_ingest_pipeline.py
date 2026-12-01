"""Tests for the manifest reader in the ingest pipeline."""

import json

import pytest

from finrag.ingest_pipeline import load_documents


def test_load_documents_returns_the_document_list(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": [{"id": "TEST-1"}]}), encoding="utf-8")
    assert load_documents(manifest) == [{"id": "TEST-1"}]


def test_load_documents_rejects_a_non_list(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"documents": {"id": "TEST-1"}}), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a list"):
        load_documents(manifest)
