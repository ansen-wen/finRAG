"""Tests for the checks that guard storing vectors in another database. No database needed."""

import numpy as np
import pytest

from finrag.embedding_eval import QWEN_QUERY_INSTRUCTION as EVAL_QWEN_INSTRUCTION
from finrag.embedding_eval import Chunk
from finrag.embedding_load import check_alignment, check_target, check_vectors, endpoint_of

DEV = "postgresql://u:p@ep-dawn-pond-123-pooler.c-9.us-east-2.aws.neon.tech/neondb"
BRANCH = "postgresql://u:p@ep-restless-mountain-456.c-9.us-east-2.aws.neon.tech/neondb"


def chunk(chunk_id: int, text: str = "t") -> Chunk:
    return Chunk(chunk_id, "f", "SampleCo", 2099, 1, "context", text)


def row(chunk_id: int, text: str = "t") -> dict[str, object]:
    return {"chunk_id": chunk_id, "context": "context", "text": text}


def test_endpoint_ignores_pooler_suffix():
    assert endpoint_of(DEV) == "ep-dawn-pond-123"
    assert endpoint_of(DEV.replace("-pooler", "")) == "ep-dawn-pond-123"


def test_a_separate_branch_is_allowed():
    check_target(BRANCH, [DEV, "", DEV.replace("123", "789")])


def test_a_protected_database_is_refused_even_through_the_pooler():
    with pytest.raises(ValueError, match="protected"):
        check_target(DEV.replace("-pooler", ""), [DEV])


def test_a_target_without_host_is_refused():
    with pytest.raises(ValueError, match="no host"):
        check_target("postgresql:///neondb", [])


def test_matching_chunks_pass():
    check_alignment([row(1), row(2)], [chunk(1), chunk(2)])


def test_a_different_count_is_refused():
    with pytest.raises(ValueError, match="2 chunks; the cache has 1"):
        check_alignment([row(1), row(2)], [chunk(1)])


def test_a_changed_text_or_id_is_refused():
    with pytest.raises(ValueError, match="Chunk 2"):
        check_alignment([row(1), row(2, "other")], [chunk(1), chunk(2)])
    with pytest.raises(ValueError, match="Chunk 3"):
        check_alignment([row(1), row(2)], [chunk(1), chunk(3)])


def unit_vectors(count: int, dimensions: int) -> np.ndarray:
    vectors = np.ones((count, dimensions), dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def test_unit_vectors_of_the_right_shape_pass():
    check_vectors(unit_vectors(3, 8), 3, 8)


def test_wrong_shape_is_refused():
    with pytest.raises(ValueError, match="shape"):
        check_vectors(unit_vectors(3, 8), 3, 16)
    with pytest.raises(ValueError, match="shape"):
        check_vectors(unit_vectors(2, 8), 3, 8)


def test_vectors_that_are_not_normalized_are_refused():
    with pytest.raises(ValueError, match="unit length"):
        check_vectors(unit_vectors(3, 8) * 2, 3, 8)


def test_runtime_query_instruction_equals_the_one_used_in_the_comparison():
    from finrag.embed import QWEN_QUERY_INSTRUCTION

    assert QWEN_QUERY_INSTRUCTION == EVAL_QWEN_INSTRUCTION
