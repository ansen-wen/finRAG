"""Tests for offline embedding evaluation logic. Synthetic data only, no network or DB."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from finrag.embedding_eval import (
    EVALUATION_MODELS,
    QWEN_QUERY_INSTRUCTION,
    Chunk,
    ModelSpec,
    compare_to_baseline,
    estimate_storage,
    evaluate_embeddings,
    filter_indices,
    model_slug,
    normalize_rows,
    paired_mrr_bootstrap,
    rank_chunks,
    rank_wins_ties_losses,
    scope_metadata,
    strip_chunks_for_upload,
    strip_questions_for_upload,
    truncation_stats,
    validate_baseline_metrics,
    validate_gpu_vs_cpu,
)
from finrag.embedding_report import format_report_markdown


def _sample_chunks() -> list[Chunk]:
    return [
        Chunk(
            10, "SAMPLECO_2099_10K", "SampleCo", 2099, 1, "SampleCo | 10-K | FY2099 | page 1", "a"
        ),
        Chunk(
            11, "SAMPLECO_2099_10K", "SampleCo", 2099, 2, "SampleCo | 10-K | FY2099 | page 2", "b"
        ),
        Chunk(12, "SAMPLECO_2098_10K", "SampleCo", 2098, 2, None, "c"),
        Chunk(
            13, "BETACORP_2099_10K", "BetaCorp", 2099, 1, "BetaCorp | 10-K | FY2099 | page 1", "d"
        ),
    ]


def test_chunk_embedding_input_and_serialization():
    chunk = _sample_chunks()[0]
    assert chunk.embedding_input() == "SampleCo | 10-K | FY2099 | page 1\na"
    assert Chunk.from_dict(chunk.to_dict()) == chunk

    no_context = _sample_chunks()[2]
    assert no_context.embedding_input() == "c"
    assert Chunk.from_dict(no_context.to_dict()) == no_context


def test_model_spec_formats_prefixes():
    spec = ModelSpec(
        "fake/model", query_prefix="search_query: ", passage_prefix="search_document: "
    )
    assert spec.format_query("revenue") == "search_query: revenue"
    assert spec.format_passage("body") == "search_document: body"


def test_scope_metadata_marks_label_usage():
    meta = scope_metadata(("corpus", "parsed", "oracle"))
    assert meta["corpus"]["uses_labels"] is False
    assert meta["parsed"]["uses_labels"] is False
    assert meta["oracle"]["uses_labels"] is True
    with pytest.raises(ValueError, match="Unknown scope"):
        scope_metadata(("invalid",))


def test_normalize_rows_handles_unnormalized_and_zero_vectors():
    matrix = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    norm = normalize_rows(matrix)
    assert np.allclose(norm[0], [0.6, 0.8])
    assert np.allclose(norm[1], [0.0, 0.0])

    with pytest.raises(ValueError, match="2D"):
        normalize_rows(np.array([1.0, 2.0]))


def test_filter_indices_matches_company_substring_and_year():
    chunks = _sample_chunks()
    assert list(filter_indices(chunks, None, None)) == [0, 1, 2, 3]
    assert list(filter_indices(chunks, "sample", None)) == [0, 1, 2]
    assert list(filter_indices(chunks, "SampleCo", 2099)) == [0, 1]
    assert list(filter_indices(chunks, "MissingCo", 2099)) == []


def test_rank_chunks_exact_cosine_and_chunk_id_tiebreak():
    chunks = _sample_chunks()
    # Chunk 10 and 11 tie on cosine similarity (both identical vectors); chunk_id 10 must win.
    # Chunk 13 has larger magnitude but smaller cosine angle (0.6 vs 1.0) to verify normalization.
    vectors = normalize_rows(
        np.array(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
                [60.0, 80.0],
            ],
            dtype=np.float32,
        )
    )
    ranked = rank_chunks(chunks, vectors, np.array([2.0, 0.0], dtype=np.float32), k=3)
    assert [c.chunk_id for c in ranked] == [10, 11, 13]

    filtered = rank_chunks(
        chunks,
        vectors,
        np.array([1.0, 0.0], dtype=np.float32),
        company="BetaCorp",
        fiscal_year=2099,
    )
    assert [c.chunk_id for c in filtered] == [13]

    empty = rank_chunks(chunks, vectors, np.array([1.0, 0.0], dtype=np.float32), company="NoMatch")
    assert empty == []


def test_rank_chunks_validates_inputs():
    chunks = _sample_chunks()
    vectors = normalize_rows(np.ones((4, 2), dtype=np.float32))
    with pytest.raises(ValueError, match="k must be"):
        rank_chunks(chunks, vectors, np.ones(2, dtype=np.float32), k=0)
    with pytest.raises(ValueError, match="Chunk count"):
        rank_chunks(chunks[:2], vectors, np.ones(2, dtype=np.float32))
    with pytest.raises(ValueError, match="Query dim"):
        rank_chunks(chunks, vectors, np.ones(3, dtype=np.float32))


def test_evaluate_embeddings_with_fake_vectors_and_scopes():
    # Use synthetic company/question names; note parse_filters returns (None, 2099) for unknown
    # companies, which exercises the parsed year filter without leaking labels.
    chunks = _sample_chunks()
    chunk_vectors = np.array(
        [
            [1.0, 0.0, 0.0],  # SampleCo 2099 p1
            [0.0, 1.0, 0.0],  # SampleCo 2099 p2 (evidence for q2)
            [0.0, 1.0, 0.0],  # SampleCo 2098 p2 (distractor in corpus, excluded by year=2099)
            [0.0, 0.0, 1.0],  # BetaCorp 2099 p1 (evidence for q1)
        ],
        dtype=np.float32,
    )
    questions = [
        {
            "financebench_id": "fb_2",
            "company": "SampleCo",
            "doc_name": "SAMPLECO_2099_10K",
            "question_type": "metrics-generated",
            "question": "What was revenue in FY2099?",
            "evidence": [{"doc_name": "SAMPLECO_2099_10K", "evidence_page_num": 1}],  # page 2
        },
        {
            "financebench_id": "fb_1",
            "company": "BetaCorp",
            "doc_name": "BETACORP_2099_10K",
            "question_type": "novel-generated",
            "question": "What happened at BetaCorp in 2099?",
            "evidence": [{"doc_name": "BETACORP_2099_10K", "evidence_page_num": 0}],  # page 1
        },
    ]
    # Deliberately unsorted input questions; evaluate_embeddings must sort by financebench_id.
    query_vectors = np.array(
        [
            [0.0, 1.0, 0.0],  # for fb_2
            [0.0, 0.0, 1.0],  # for fb_1
        ],
        dtype=np.float32,
    )
    years = {"SAMPLECO_2099_10K": 2099, "BETACORP_2099_10K": 2099}
    records, summary = evaluate_embeddings(chunks, chunk_vectors, questions, query_vectors, years)

    # Sorted by financebench_id: fb_1 first, then fb_2.
    assert [r["financebench_id"] for r in records[:3]] == ["fb_1", "fb_1", "fb_1"]
    assert [r["financebench_id"] for r in records[3:]] == ["fb_2", "fb_2", "fb_2"]
    assert summary["parsed"]["pages"]["all"]["recall@1"] == 1.0
    assert summary["parsed"]["pages"]["all"]["mrr"] == 1.0
    assert summary["corpus"]["documents"]["recall@1"] == 1.0
    assert summary["oracle"]["pages"]["metrics-generated"]["recall@1"] == 1.0

    with pytest.raises(ValueError, match="Question count"):
        evaluate_embeddings(chunks, chunk_vectors, questions, query_vectors[:1], years)


def test_rank_wins_ties_losses_handles_hits_and_misses():
    base = [1, 5, None, 3, None]
    cand = [2, 1, 10, 3, None]
    # q0: loss (2 > 1), q1: win (1 < 5), q2: win (hit vs miss), q3: tie (3 == 3), q4: tie (miss)
    assert rank_wins_ties_losses(base, cand) == {"wins": 2, "ties": 2, "losses": 1}

    with pytest.raises(ValueError):
        rank_wins_ties_losses([1], [1, 2])


def test_paired_mrr_bootstrap_is_deterministic_and_accurate():
    base = [2, 4, None, 10]
    cand = [1, 2, 5, 10]
    first = paired_mrr_bootstrap(base, cand, n_resamples=2000, seed=0)
    second = paired_mrr_bootstrap(base, cand, n_resamples=2000, seed=0)
    assert first == second
    expected_base = (0.5 + 0.25 + 0.0 + 0.1) / 4
    expected_cand = (1.0 + 0.5 + 0.2 + 0.1) / 4
    assert first["baseline_mrr"] == round(expected_base, 4)
    assert first["candidate_mrr"] == round(expected_cand, 4)
    assert first["diff"] == round(expected_cand - expected_base, 4)
    assert first["ci_low"] <= first["diff"] <= first["ci_high"]
    assert first["ci_low"] >= 0.0  # candidate never loses on any question

    with pytest.raises(ValueError):
        paired_mrr_bootstrap([], [])
    with pytest.raises(ValueError):
        paired_mrr_bootstrap([1], [1], n_resamples=0)


def test_compare_to_baseline_aligns_by_question_id():
    base = [
        {"financebench_id": "q2", "scope": "parsed", "page_rank": 5},
        {"financebench_id": "q1", "scope": "parsed", "page_rank": None},
    ]
    cand = [
        {"financebench_id": "q1", "scope": "parsed", "page_rank": 1},
        {"financebench_id": "q2", "scope": "parsed", "page_rank": 5},
    ]
    comp = compare_to_baseline(base, cand, scopes=("parsed",), n_resamples=500, seed=0)
    assert comp["parsed"]["wins_ties_losses"] == {"wins": 1, "ties": 1, "losses": 0}
    assert comp["parsed"]["mrr_bootstrap"]["diff"] == 0.5

    with pytest.raises(ValueError, match="Mismatched"):
        compare_to_baseline(base, cand[:1], scopes=("parsed",))


def test_truncation_stats_and_storage_estimate():
    stats = truncation_stats([100, 256, 257, 400], max_tokens=256)
    assert stats["truncated_chunks"] == 2
    assert stats["truncated_share"] == 0.5
    assert stats["max_chunk_tokens"] == 400
    assert stats["total_chunks"] == 4

    with pytest.raises(ValueError):
        truncation_stats([], max_tokens=256)
    with pytest.raises(ValueError):
        truncation_stats([10], max_tokens=0)

    storage = estimate_storage(n_chunks=1000, dims=384, index_overhead_factor=1.5)
    assert storage["raw_vector_bytes"] == 1000 * 384 * 4
    assert storage["estimated_index_bytes"] == round(1000 * 384 * 4 * 1.5)
    assert (
        storage["estimated_total_bytes"]
        == storage["raw_vector_bytes"] + storage["estimated_index_bytes"]
    )

    with pytest.raises(ValueError):
        estimate_storage(0, 384)
    with pytest.raises(ValueError):
        estimate_storage(10, 384, index_overhead_factor=-0.1)


def test_validate_baseline_metrics():
    ref = {"recall@1": 0.1538, "recall@5": 0.3846, "recall@20": 0.5897, "mrr": 0.2762}
    ok = validate_baseline_metrics(ref, ref, max_abs_diff=0.02)
    assert ok["passed"] is True
    assert ok["max_abs_diff"] == 0.0

    bad = validate_baseline_metrics(ref | {"recall@5": 0.3000}, ref, max_abs_diff=0.02)
    assert bad["passed"] is False
    assert bad["max_abs_diff"] == 0.0846


def test_format_report_markdown_renders_tables_and_skipped_models():
    metrics = {
        "n": 2,
        "recall@1": 0.5,
        "recall@3": 0.5,
        "recall@5": 1.0,
        "recall@10": 1.0,
        "recall@20": 1.0,
        "mrr": 0.75,
    }
    summary = {
        scope: {"pages": {"all": metrics, "novel-generated": metrics}, "documents": metrics}
        for scope in ("corpus", "parsed", "oracle")
    }
    comp = {
        scope: {
            "wins_ties_losses": {"wins": 1, "ties": 1, "losses": 0},
            "mrr_bootstrap": {"diff": 0.1, "ci_low": -0.05, "ci_high": 0.25},
        }
        for scope in ("corpus", "parsed", "oracle")
    }
    payload = {
        "date_utc": "2099-01-01",
        "fastembed_version": "0.9.1",
        "questions": 2,
        "chunks": 4,
        "baseline_model": "fake/base",
        "baseline_validation": {
            "passed": True,
            "max_abs_diff": 0.0,
            "reference_file": "results/retrieval/ref.json",
        },
        "scopes": scope_metadata(("corpus", "parsed", "oracle")),
        "skipped_models": [{"model": "fake/missing", "reason": "not supported"}],
        "models": [
            {
                "model": "fake/base",
                "is_baseline": True,
                "dimensions": 384,
                "max_tokens": 512,
                "embedding_time_seconds": 1.2,
                "chunks_per_second": 3.3,
                "truncation": {"truncated_chunks": 0, "truncated_share": 0.0},
                "storage": {"raw_vector_mib": 1.0, "estimated_total_mib": 2.5},
                "summary": summary,
            },
            {
                "model": "fake/cand",
                "is_baseline": False,
                "dimensions": 768,
                "max_tokens": 512,
                "embedding_time_seconds": 2.4,
                "chunks_per_second": 1.7,
                "truncation": {"truncated_chunks": 1, "truncated_share": 0.25},
                "storage": {"raw_vector_mib": 2.0, "estimated_total_mib": 5.0},
                "summary": summary,
                "vs_baseline": comp,
            },
        ],
    }
    md = format_report_markdown(payload)
    assert "fake/base" in md
    assert "fake/cand" in md
    assert "fake/missing" in md
    assert "USES LABELS" in md
    assert "1/1/0" in md
    assert "+0.100 [-0.050, +0.250]" in md


def test_strip_helpers_remove_all_labels_and_metadata():
    chunks = _sample_chunks()
    stripped_chunks = strip_chunks_for_upload(chunks)
    assert len(stripped_chunks) == len(chunks)
    assert all(set(item) == {"chunk_id", "text"} for item in stripped_chunks)
    assert stripped_chunks[0]["text"] == chunks[0].embedding_input()

    questions = [
        {
            "financebench_id": "fb_2",
            "question": "Q2?",
            "answer": "secret",
            "company": "SampleCo",
            "evidence": [{"doc_name": "SAMPLECO_2099_10K", "evidence_page_num": 0}],
        },
        {"financebench_id": "fb_1", "question": "Q1?", "answer": "secret2"},
    ]
    stripped_q = strip_questions_for_upload(questions)
    assert stripped_q == [
        {"financebench_id": "fb_1", "question": "Q1?"},
        {"financebench_id": "fb_2", "question": "Q2?"},
    ]


def test_evaluation_models_list_has_all_nine_and_fixed_qwen_instruction():
    names = [m.name for m in EVALUATION_MODELS]
    assert len(names) == 9
    assert "Qwen/Qwen3-Embedding-0.6B" in names
    assert "google/embeddinggemma-2" in names
    qwen = next(m for m in EVALUATION_MODELS if m.name == "Qwen/Qwen3-Embedding-0.6B")
    assert qwen.query_prefix == QWEN_QUERY_INSTRUCTION
    assert qwen.passage_prefix == ""
    assert model_slug("BAAI/bge-small-en-v1.5") == "BAAI__bge-small-en-v1.5"


def test_validate_gpu_vs_cpu_checks_tolerance_and_rank_diffs():
    cpu_recs = [
        {"financebench_id": "q1", "scope": "parsed", "page_rank": 1},
        {"financebench_id": "q2", "scope": "parsed", "page_rank": 5},
    ]
    gpu_recs = [
        {"financebench_id": "q1", "scope": "parsed", "page_rank": 1},
        {"financebench_id": "q2", "scope": "parsed", "page_rank": 4},
    ]
    cpu_m = {"recall@1": 0.5, "recall@5": 1.0, "recall@20": 1.0, "mrr": 0.6}
    gpu_m = {"recall@1": 0.5, "recall@5": 1.0, "recall@20": 1.0, "mrr": 0.605}
    res = validate_gpu_vs_cpu(cpu_recs, gpu_recs, cpu_m, gpu_m, tolerance=0.01)
    assert res["passed"] is True
    assert res["differing_rank_count"] == 1
    assert res["differing_question_ids"] == ["q2"]

    bad = validate_gpu_vs_cpu(cpu_recs, gpu_recs, cpu_m, gpu_m | {"mrr": 0.65}, tolerance=0.01)
    assert bad["passed"] is False


def test_end_to_end_cli_matches_golden_fixture(tmp_path: Path):
    """Run scripts/evaluate_embeddings.py end-to-end on synthetic precomputed vectors."""
    scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import evaluate_embeddings

    chunks = _sample_chunks()
    cache_path = tmp_path / "chunks_cache.json"
    cache_path.write_text(
        json.dumps(
            {
                "pipeline_versions": ["synthetic-v1"],
                "chunks": [c.to_dict() for c in chunks],
            }
        ),
        encoding="utf-8",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "documents": [
                    {"doc_name": "SAMPLECO_2099_10K", "doc_period": "2099"},
                    {"doc_name": "BETACORP_2099_10K", "doc_period": "2099"},
                ],
                "questions": [
                    {"financebench_id": "fb_1"},
                    {"financebench_id": "fb_2"},
                ],
            }
        ),
        encoding="utf-8",
    )
    data_dir = tmp_path / "fb"
    q_file = data_dir / "data" / "financebench_open_source.jsonl"
    q_file.parent.mkdir(parents=True)
    questions = [
        {
            "financebench_id": "fb_1",
            "company": "BetaCorp",
            "doc_name": "BETACORP_2099_10K",
            "question_type": "novel-generated",
            "question": "What happened at BetaCorp in 2099?",
            "evidence": [{"doc_name": "BETACORP_2099_10K", "evidence_page_num": 0}],
        },
        {
            "financebench_id": "fb_2",
            "company": "SampleCo",
            "doc_name": "SAMPLECO_2099_10K",
            "question_type": "metrics-generated",
            "question": "What was revenue in FY2099?",
            "evidence": [{"doc_name": "SAMPLECO_2099_10K", "evidence_page_num": 1}],
        },
    ]
    q_file.write_text("\n".join(json.dumps(q) for q in questions) + "\n", encoding="utf-8")

    vectors_dir = tmp_path / "vectors"
    vectors_dir.mkdir()
    p_base = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    q_base = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    q_cand = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    for slug, q_arr, dims in (
        ("BAAI__bge-small-en-v1.5", q_base, 3),
        ("BAAI__bge-base-en-v1.5", q_cand, 3),
    ):
        np.save(vectors_dir / f"{slug}.passages.npy", p_base)
        np.save(vectors_dir / f"{slug}.queries.npy", q_arr)
        meta = {
            "embedded_on": "Synthetic Test",
            "backend": "fake",
            "model_revision": "0000000",
            "dtype": "float32",
            "batch_size": 4,
            "cuda_version": None,
            "library_versions": {"fake": "1.0.0"},
            "load_time_seconds": 0.1,
            "max_tokens": 512,
            "embedding_time_seconds": 0.2,
            "query_embedding_time_seconds": 0.01,
            "chunks_per_second": 20.0,
            "truncation": {
                "max_tokens": 512,
                "total_chunks": 4,
                "truncated_chunks": 0,
                "truncated_share": 0.0,
                "max_chunk_tokens": 10,
                "p99_chunk_tokens": 10,
            },
            "dimensions": dims,
        }
        (vectors_dir / f"{slug}.meta.json").write_text(json.dumps(meta), encoding="utf-8")

    baseline_ref = tmp_path / "ref.json"
    baseline_ref.write_text(
        json.dumps(
            {
                "summary": {
                    "parsed": {
                        "vector": {
                            "pages": {
                                "all": {
                                    "recall@1": 0.5,
                                    "recall@5": 1.0,
                                    "recall@20": 1.0,
                                    "mrr": 0.75,
                                }
                            }
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out"
    rc = evaluate_embeddings.main(
        [
            "--models",
            "BAAI/bge-small-en-v1.5",
            "BAAI/bge-base-en-v1.5",
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "--cache",
            str(cache_path),
            "--run-cache-dir",
            str(tmp_path / "no_cpu_cache"),
            "--vectors-dir",
            str(vectors_dir),
            "--baseline-ref",
            str(baseline_ref),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    json_files = list(out_dir.glob("*.json"))
    assert len(json_files) == 1
    actual = json.loads(json_files[0].read_text(encoding="utf-8"))
    # Normalize environment-dependent metadata before comparing with golden fixture.
    for key in ("date_utc", "fastembed_version", "hardware"):
        actual[key] = "<env>"
    actual["baseline_validation"]["reference_file"] = "<ref>"
    fixture_path = Path(__file__).resolve().parent / "fixtures" / "expected_embedding_eval.json"
    expected = json.loads(fixture_path.read_text(encoding="utf-8"))
    assert actual == expected


def test_score_query_variant_reuses_passages_and_marks_post_hoc(tmp_path: Path):
    from finrag.embedding_eval import POST_HOC_NOTE
    from finrag.embedding_io import score_precomputed_model, score_query_variant

    chunks = _sample_chunks()
    questions = [
        {
            "financebench_id": "fb_1",
            "company": "BetaCorp",
            "doc_name": "BETACORP_2099_10K",
            "question_type": "novel-generated",
            "question": "What happened at BetaCorp in 2099?",
            "evidence": [{"doc_name": "BETACORP_2099_10K", "evidence_page_num": 0}],
        },
        {
            "financebench_id": "fb_2",
            "company": "SampleCo",
            "doc_name": "SAMPLECO_2099_10K",
            "question_type": "metrics-generated",
            "question": "What was revenue in FY2099?",
            "evidence": [{"doc_name": "SAMPLECO_2099_10K", "evidence_page_num": 1}],
        },
    ]
    years = {"SAMPLECO_2099_10K": 2099, "BETACORP_2099_10K": 2099}
    p_vecs = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32
    )
    q_base = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    q_inst = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    np.save(tmp_path / "BAAI__bge-small-en-v1.5.passages.npy", p_vecs)
    np.save(tmp_path / "BAAI__bge-small-en-v1.5.queries.npy", q_base)
    base_meta = {
        "embedded_on": "Synthetic",
        "max_tokens": 512,
        "embedding_time_seconds": 0.2,
        "query_embedding_time_seconds": 0.01,
        "chunks_per_second": 20.0,
        "truncation": {"truncated_chunks": 0, "truncated_share": 0.0},
    }
    (tmp_path / "BAAI__bge-small-en-v1.5.meta.json").write_text(json.dumps(base_meta))
    np.save(tmp_path / "BAAI__bge-small-en-v1.5__query_instruction.queries.npy", q_inst)
    (tmp_path / "BAAI__bge-small-en-v1.5__query_instruction.meta.json").write_text(
        json.dumps({"embedded_on": "Synthetic", "query_prefix": "Represent: "})
    )

    spec = ModelSpec("BAAI/bge-small-en-v1.5", is_baseline=True)
    base_res = score_precomputed_model(spec, tmp_path, chunks, questions, years, ("parsed",))
    var_res = score_query_variant(
        "BAAI/bge-small-en-v1.5",
        "BAAI/bge-small-en-v1.5 + query instruction",
        "BAAI__bge-small-en-v1.5__query_instruction",
        tmp_path,
        chunks,
        questions,
        years,
        ("parsed",),
        base_res,
    )
    assert var_res["post_hoc"] is True
    assert var_res["post_hoc_note"] == POST_HOC_NOTE
    assert var_res["reused_passages_from"] == "BAAI/bge-small-en-v1.5"
    assert var_res["vs_uninstructed"]["parsed"]["wins_ties_losses"] == {
        "wins": 1,
        "ties": 1,
        "losses": 0,
    }
    assert var_res["vs_uninstructed"]["parsed"]["mrr_bootstrap"]["diff"] == 0.25

    md = format_report_markdown(
        {
            "date_utc": "2099-01-01",
            "questions": 2,
            "chunks": 4,
            "baseline_model": "BAAI/bge-small-en-v1.5",
            "scopes": scope_metadata(("parsed",)),
            "skipped_models": [],
            "models": [base_res],
            "post_hoc_variants": {"post_hoc": True, "note": POST_HOC_NOTE, "models": [var_res]},
            "cpu_query_latency": {
                "cpu_model": "FakeCPU",
                "core_count": 4,
                "platform": "Test",
                "python_version": "3.12.0",
                "library_versions": {"torch": "2.14.1"},
                "warmup_queries": 3,
                "measured_queries": 2,
                "models": [
                    {
                        "model": "BAAI/bge-small-en-v1.5",
                        "load_time_seconds": 0.1,
                        "peak_rss_mib": 500.0,
                        "median_ms": 5.0,
                        "p95_ms": 6.0,
                    }
                ],
            },
        }
    )
    assert "Post-hoc warning" in md
    assert "BAAI/bge-small-en-v1.5 + query instruction" in md
    assert "Local Mac CPU query latency" in md
    assert "FakeCPU" in md
