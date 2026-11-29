"""Tests for settings helpers. No database or network needed."""

import pytest

from finrag.config import describe_database

NEON = "postgresql://owner:s3cret@ep-dawn-pond-123-pooler.c-9.us-east-2.aws.neon.tech/neondb?sslmode=require"


def test_neon_url_is_named_by_endpoint_and_pool():
    assert describe_database(NEON) == "ep-dawn-pond-123 (pooled), database neondb"


def test_direct_neon_url_is_not_marked_pooled():
    direct = NEON.replace("-pooler", "")
    assert describe_database(direct) == "ep-dawn-pond-123, database neondb"


def test_user_name_and_password_are_not_shown():
    text = describe_database(NEON)
    assert "owner" not in text
    assert "s3cret" not in text
    assert "sslmode" not in text


def test_local_url_shows_host():
    url = "postgresql://finrag:pw@localhost:5432/finrag_test"
    assert describe_database(url) == "localhost, database finrag_test"


def test_embedding_dimension_follows_the_model(monkeypatch):
    import importlib

    import finrag.config as config

    try:
        monkeypatch.setenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")
        assert importlib.reload(config).EMBED_DIM == 1024
        monkeypatch.delenv("EMBED_MODEL")
        assert importlib.reload(config).EMBED_DIM == 384
        monkeypatch.setenv("EMBED_MODEL", "unknown/model")
        with pytest.raises(ValueError, match="Unknown EMBED_MODEL"):
            importlib.reload(config)
    finally:
        monkeypatch.delenv("EMBED_MODEL", raising=False)
        importlib.reload(config)
