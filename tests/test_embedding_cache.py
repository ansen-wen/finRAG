"""Tests for the embedding cache (fake embedder, temporary folder)."""

import numpy as np
import pytest

from finrag.embedding_cache import embed_with_cache, load_cache, text_key


def fake_embed(texts):
    return [np.full(4, float(len(t)), dtype=np.float32) for t in texts]


def test_embeds_each_distinct_text_once_and_returns_input_order(tmp_path):
    calls = []

    def embed(texts):
        calls.append(list(texts))
        return fake_embed(texts)

    vectors, embedded = embed_with_cache(["aa", "b", "aa"], tmp_path, embed, {})
    assert embedded == 2
    assert [float(v[0]) for v in vectors] == [2.0, 1.0, 2.0]
    assert sum(len(c) for c in calls) == 2


def test_second_run_reads_the_folder_without_embedding(tmp_path):
    embed_with_cache(["aa", "b"], tmp_path, fake_embed, {})

    def forbidden(texts):
        raise AssertionError("must not embed")

    cache = load_cache(tmp_path)
    assert set(cache) == {text_key("aa"), text_key("b")}
    vectors, embedded = embed_with_cache(["b", "aa"], tmp_path, forbidden, cache)
    assert embedded == 0
    assert [float(v[0]) for v in vectors] == [1.0, 2.0]


def test_shards_are_written_per_batch(tmp_path):
    embed_with_cache(["a", "bb", "ccc"], tmp_path, fake_embed, {}, shard_size=2)
    assert len(list(tmp_path.glob("shard-*.npz"))) == 2
    assert len(load_cache(tmp_path)) == 3


def test_wrong_vector_count_raises(tmp_path):
    with pytest.raises(ValueError, match="1 vectors for 2 texts"):
        embed_with_cache(["a", "b"], tmp_path, lambda texts: fake_embed(texts[:1]), {})


def test_load_cache_of_missing_folder_is_empty(tmp_path):
    assert load_cache(tmp_path / "none") == {}
