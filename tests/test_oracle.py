"""Tests of the brute-force oracle.

Properties and mathematical lemmas used by the DP.
"""

from collections import Counter
from itertools import product
from math import comb, prod

import pytest
from hypothesis import given
from hypothesis import strategies as st

import oracle as o
from strategies import weights, weights_and_target

@given(weights(min_size=0))
def test_completeness(w):
    assert o.is_complete(w) == (o.reachable_sums(w) == set(range(sum(w)+1)))


@given(weights_and_target(), st.sampled_from(["exact", "nearest", "up", "down"]))
def test_count_matches_multiplicity_class_formula(wt, match):
    w, t = wt
    m = Counter(w)
    levels = sorted(m)
    ok = set(o.matching_sums(w, t, match=match))
    expected = sum(prod(comb(m[v], k) for k, v in zip(ks, levels))
                   for ks in product(*(range(m[v]+1) for v in levels))
                   if sum(k*v for k,v in zip(ks, levels)) in ok)
    assert o.count(w, t, match=match) == expected


# =========================================================================== DP lemmas


@given(weights_and_target(margin=0))
def test_lemma_greedy_decides_reachability(wt):
    """Taking each weight (largest first) when it fits reaches t iff t is a subset sum."""
    w, t = wt
    r = t
    for v in sorted(w, reverse=True):
        if v <= r:
            r -= v
    assert (r == 0) == (t in o.reachable_sums(w))


def _subsets_by_sum(w):
    by_sum = {}
    for mask, items in o.all_subsets(w):
        by_sum.setdefault(o.subset_sum(w, items), []).append((mask, items))
    return by_sum


@given(weights())
def test_lemma_extremal_weight_multiset_is_unique(w):
    for subs in _subsets_by_sum(w).values():
        for size in (max(len(i) for _, i in subs), min(len(i) for _, i in subs)):
            multisets = {tuple(sorted(w[i] for i in items)) for _, items in subs if len(items) == size}
            assert len(multisets) == 1


@given(weights())
def test_lemma_mask_extremes_are_cardinality_extremes(w):
    """Smallest sorted mask is a longest subset, largest sorted mask is a shortest one."""
    for subs in _subsets_by_sum(w).values():
        sizes = [len(i) for _, i in subs]
        assert len(min(subs)[1]) == max(sizes)
        assert len(max(subs)[1]) == min(sizes)


@given(weights(min_size=2))
def test_lemma_complement_symmetry(w):
    """For 0 < s < total: count(s) == count(total - s); longest(s) = complement of shortest(total - s)."""
    total = sum(w)
    everything = set(range(len(w)))
    by_sum = _subsets_by_sum(w)  # one enumeration; the oracle would redo it for every sum

    def longest(s):  # same tie-break as o.longest for an exact sum
        return min(by_sum[s], key=lambda c: (-len(c[1]), c[0]))[1]

    def shortest(s):
        return min(by_sum[s], key=lambda c: (len(c[1]), -c[0]))[1]

    for s in by_sum:
        if s == total:
            continue
        assert len(by_sum[s]) == len(by_sum[total - s])
        assert set(longest(s)) == everything - set(shortest(total - s))


@given(weights(), st.data())
def test_lemma_complete_level_criterion(w, data):
    """A subset is complete iff, for every level j used, 2^j <= 1 + (sum of the lower levels).

    This is the grouped form of the prefix criterion.
    """
    mask = data.draw(st.integers(1, (1 << len(w)) - 1))
    chosen = [w[i] for i in range(len(w)) if mask >> i & 1]
    k = Counter(chosen)
    criterion = all(v <= 1 + sum(c * u for u, c in k.items() if u < v) for v in k)
    assert criterion == o.is_complete(chosen)
