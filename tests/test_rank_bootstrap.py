"""Tests for the paired recall bootstrap."""

import pytest

from finrag.rank_bootstrap import paired_recall_bootstrap


def test_difference_and_interval_for_a_clear_gain():
    base = [None] * 20 + [1] * 20
    cand = [5] * 20 + [1] * 20
    result = paired_recall_bootstrap(base, cand, k=20, n_resamples=500)
    assert result["diff"] == 0.5
    assert 0.3 < result["ci_low"] <= 0.5 <= result["ci_high"] < 0.7


def test_identical_rankings_give_a_zero_interval():
    ranks = [1, None, 30, 4]
    result = paired_recall_bootstrap(ranks, ranks, k=20, n_resamples=100)
    assert (result["diff"], result["ci_low"], result["ci_high"]) == (0.0, 0.0, 0.0)


def test_rank_beyond_k_is_a_miss():
    assert paired_recall_bootstrap([21], [20], k=20, n_resamples=10)["diff"] == 1.0


def test_same_seed_gives_the_same_result():
    a, b = [1, None, 3, 25, 2], [2, 4, None, 1, 2]
    assert paired_recall_bootstrap(a, b, 5, n_resamples=200) == paired_recall_bootstrap(
        a, b, 5, n_resamples=200
    )


@pytest.mark.parametrize(("a", "b", "k"), [([], [], 5), ([1], [1, 2], 5), ([1], [1], 0)])
def test_invalid_input_raises(a, b, k):
    with pytest.raises(ValueError, match="must"):
        paired_recall_bootstrap(a, b, k)
