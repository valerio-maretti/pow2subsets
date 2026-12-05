"""The pure-Python DP against the brute-force oracle, plus checks the oracle cannot do (large n,
PRNG vectors, uniformity)."""

import random
from collections import Counter

import pytest
from hypothesis import given
from hypothesis import strategies as st

import dp_reference as dp
import oracle as o
from strategies import weights, weights_and_target

@given(weights_and_target(min_size=0), st.sampled_from(["exact", "nearest", "up", "down"]))
def test_queries(wt, match):
    assert dp.matching_sums(*wt, match=match) == o.matching_sums(*wt, match=match)
    assert dp.find_subsets(*wt, match=match, with_sums=True) == o.find_subsets(*wt, match=match, with_sums=True)
    assert dp.count(*wt, match=match) == o.count(*wt, match=match)


@given(weights(min_size=0))
def test_unrank_enumerates_in_order(w):
    p = dp.Problem(w)
    for s in range(p.total + 1):
        listed = [items for _, items in p.iter_sum(s)]
        assert [p.unrank_sum(s, r) for r in range(p.count_sum(s))] == listed
        assert [items for _, items in p.iter_sum(s, descending=True)] == listed[::-1]


# =========================================================================== lemma used by matching_sums


@given(weights(), st.integers(0, 700))
def test_lemma_greedy_max_fill_is_optimal(w, x):
    sums = o.reachable_sums(w) | {0}
    assert dp.Problem(w).max_fill(x) == max(s for s in sums if s <= x)


# =========================================================================== large n (no oracle)


def _count_by_sum_dp(w):
    """Independent O(n * total) subset-sum counter (labelled items, empty subset included)."""
    ways = [1] + [0] * sum(w)
    for v in w:
        for x in range(len(ways) - 1, v - 1, -1):
            ways[x] += ways[x - v]
    return ways


@pytest.mark.parametrize("seed", range(5))
def test_large_counts_against_subset_sum_dp(seed):
    r = random.Random(seed)
    w = [1 << r.choice([0, 1, 1, 2, 3, 5, 6]) for _ in range(120)]  # level 4 always missing
    ways = _count_by_sum_dp(w)
    p = dp.Problem(w)
    for s in range(1, p.total + 1, 7):
        assert p.count_sum(s) == ways[s]


def test_large_n_results_are_consistent():
    w = [1 << (i % 7) for i in range(300)] + [1 << 20]
    t = 2500  # the 300 small weights sum to 5397, so t is exact
    assert dp.matching_sums(w, t) == (t,)
    assert dp.count(w, t) > 2**64  # exceeds uint64: the C++ core must raise OverflowError here
    with pytest.raises(OverflowError):
        dp.sample(w, t, seed=7)


def test_large_n_sample_within_uint64():
    w = [1 << (i % 4) for i in range(40)]  # 10 items per level, count < 2**64
    t = 77
    assert dp.count(w, t) < 2**64
    draws = dp.sample(w, t, n=50, seed=7)
    assert all(len(set(d)) == len(d) and sum(w[i] for i in d) == t for d in draws)
    assert len(set(draws)) > 40  # many distinct draws out of a huge support


# =========================================================================== PRNG


def test_splitmix64_reference_vector():
    sm = dp.SplitMix64(0)
    assert [sm.next() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_xoshiro256ss_reference_vector():
    rng = dp.Xoshiro256ss(state=(1, 2, 3, 4))
    assert [rng.next() for _ in range(4)] == [11520, 0, 1509978240, 1215971899390074240]


def test_below_is_in_range_and_deterministic():
    a, b = dp.Xoshiro256ss(42), dp.Xoshiro256ss(42)
    for n in (1, 2, 3, 10, 2**63 + 1, 2**64 - 1):
        x = a.below(n)
        assert 0 <= x < n and x == b.below(n)


def _chi2_ok(observed: Counter, cells: list, draws: int) -> bool:
    """Chi-square goodness of fit vs uniform, with a 6-sigma bound (seeds are fixed: no flakes)."""
    k = len(cells)
    if k == 1:
        return set(observed) == set(cells)
    exp = draws / k
    chi2 = sum((observed[c] - exp) ** 2 / exp for c in cells)
    df = k - 1
    return chi2 < df + 6 * (2 * df) ** 0.5


@pytest.mark.parametrize(("w", "t", "match"), [
    ([1,1,1,2,2,4], 4, "exact"),
    ([4,4], 6, "nearest"),
    ([4], 2, "nearest"),
    ([1,1,2,2,4,8,8], 9, "exact"),
])
def test_sample_is_uniform(w, t, match):
    support = o.find_subsets(w, t, match=match)
    draws = 400 * len(support)
    got = dp.sample(w, t, n=draws, seed=12345, match=match)
    assert set(got) <= set(support)
    assert _chi2_ok(Counter(got), support, draws)
