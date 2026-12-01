"""Tests for the table-like page rule and variant page assembly (synthetic text only)."""

import pytest

from finrag.table_pages import (
    MissingDoclingPage,
    contiguous_ranges,
    is_numeric_token,
    is_table_like,
    page_stats,
    table_page_numbers,
    variant_pages,
)

TABLE = "\n".join(f"Line item {i} $ {i * 100:,} $ ({i * 90:,}) {i}.5%" for i in range(1, 9))
PROSE = "\n".join("The company sold products in several regions during the year" for _ in range(30))
PROSE_WITH_FIGURES = PROSE + "\nRevenue was $ 5,000 and costs were $ 4,000 in 2019."


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("32,765", True),
        ("(1,577)", True),
        ("$4.20", True),
        ("12.5%", True),
        ("-3", True),
        ("2018", True),
        ("$", False),
        ("—", False),
        ("Net", False),
        ("Q4", False),
        ("1,2,", True),
        ("", False),
    ],
)
def test_numeric_token(token, expected):
    assert is_numeric_token(token) is expected


def test_page_stats_counts_rows_with_two_numbers():
    stats = page_stats("A 1 2\nB 3\nC\nD 4 5 6")
    assert (stats.tokens, stats.numeric, stats.numeric_rows) == (10, 6, 2)


def test_table_page_is_table_like():
    assert is_table_like(TABLE)


def test_prose_and_prose_with_a_few_figures_are_not_table_like():
    assert not is_table_like(PROSE)
    assert not is_table_like(PROSE_WITH_FIGURES)
    assert not is_table_like("")


def test_numbers_without_columns_are_not_table_like():
    one_number_per_line = "\n".join(f"{i * 1000}" for i in range(1, 40))
    assert not is_table_like(one_number_per_line)


def test_numeric_share_below_threshold_is_not_table_like():
    wordy = "\n".join(f"{'word ' * 12}{i} {i + 1}" for i in range(10))
    assert not is_table_like(wordy)


def test_table_page_numbers_are_one_based():
    assert table_page_numbers([PROSE, TABLE, PROSE, TABLE]) == [2, 4]


def test_contiguous_ranges_group_and_split():
    assert contiguous_ranges([1, 2, 3, 7, 8, 12], 10) == [(1, 3), (7, 8), (12, 12)]
    assert contiguous_ranges([1, 2, 3, 4, 5], 2) == [(1, 2), (3, 4), (5, 5)]
    assert contiguous_ranges([], 3) == []


def test_contiguous_ranges_reject_bad_input():
    with pytest.raises(ValueError, match="max_length"):
        contiguous_ranges([1], 0)
    with pytest.raises(ValueError, match="increasing"):
        contiguous_ranges([3, 3], 5)


def test_baseline_keeps_every_page_text():
    pages = [PROSE, TABLE]
    assert variant_pages(pages, None) == pages


def test_docling_variant_replaces_only_table_pages():
    pages = [PROSE, TABLE, PROSE_WITH_FIGURES]
    assert variant_pages(pages, {2: "| a | b |"}) == [PROSE, "| a | b |", PROSE_WITH_FIGURES]


def test_missing_docling_page_raises():
    with pytest.raises(MissingDoclingPage, match=r"\[2\]"):
        variant_pages([PROSE, TABLE], {})


def test_docling_page_that_is_not_table_like_raises():
    with pytest.raises(ValueError, match=r"\[1\]"):
        variant_pages([PROSE, TABLE], {1: "x", 2: "y"})
