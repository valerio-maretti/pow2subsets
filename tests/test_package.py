"""Public API checked against independent brute force and the reference DP."""
import gc

import numpy as np
import pytest
from hypothesis import given, strategies as st

import dp_reference as dp
import oracle as o
import pow2subsets as p
from pow2subsets import _core
from strategies import weights


def tup(arrays):
    return [tuple(a.tolist()) for a in arrays]


def candidates(w, t, match):
    rows = [(m, items, sum(w[i] for i in items))
                            for m, items in o.all_subsets(w)]
    sums = {s for _, _, s in rows}
    if match == "exact":
        valid = {t} & sums
    elif match == "nearest":
        d = min(abs(s-t) for s in sums)
        valid = {s for s in sums if abs(s-t) == d}
    elif match == "up":
        valid = {min((s for s in sums if s >= t), default=None)}
    else:
        valid = {max(s for s in sums if s <= t)}
    return [r for r in rows if r[2] in valid]


@pytest.mark.parametrize("match", ["exact", "nearest", "up", "down"])
@given(w=weights(min_size=0), t=st.integers(0, 100))
def test_queries_against_oracle(w, t, match):
    rows = candidates(w, t, match)
    expected = [items for _, items, _ in rows]
    kw = dict(match=match)
    assert p.matching_sums(w, t, **kw) == tuple(sorted({s for _, _, s in rows}))
    assert p.count(w, t, **kw) == len(rows)
    subsets, sums = p.find_subsets(w, t, with_sums=True, **kw)
    assert tup(subsets) == expected
    assert sums.tolist() == [s for _, _, s in rows]
    masks = p.find_subsets(w, t, masks=True, **kw)
    assert masks.dtype == np.uint64
    assert masks.tolist() == [sum(1 << i for i in items) for items in expected]
    assert [(s, tuple(a.tolist())) for s, a in p.iter_subsets(w, t, with_sums=True, **kw)] == [
        (s, items) for _, items, s in rows]
    if rows:
        assert tuple(p.max_cardinality_subset(w, t, **kw)) == min(rows, key=lambda r: (-len(r[1]), r[2], r[0]))[1]
        assert tuple(p.min_cardinality_subset(w, t, **kw)) == min(rows, key=lambda r: (len(r[1]), r[2], -r[0]))[1]
        assert all(x in expected for x in tup(p.sample(w, t, size=8, seed=7, **kw)))
    else:
        for fn in (p.sample, p.min_cardinality_subset, p.max_cardinality_subset):
            with pytest.raises(ValueError, match="no matching subset"):
                fn(w, t, **kw)


@given(st.lists(st.integers(0, 12).map(lambda e: 1 << e), min_size=1, max_size=60),
       st.integers(0, 2**64-1), st.data())
def test_count_and_sample_match_dp(w, seed, data):
    t = data.draw(st.integers(0, sum(w)))
    ref = dp.Problem(w)
    n = ref.count_sum(t)
    assert p.count(w, t) == n
    if n:
        rng = dp.Xoshiro256ss(seed)
        expected = [ref.unrank_sum(t, rng.below(n)) for _ in range(8)]
        assert tup(p.sample(w, t, size=8, seed=seed)) == expected
    if n <= 500:
        assert tup(p.find_subsets(w, t)) == [items for _, items in ref.iter_sum(t)]


@given(st.integers(0, 2**64-1))
def test_prng_stream(seed):
    rng = dp.Xoshiro256ss(seed)
    assert _core.xoshiro_stream(seed, 6).tolist() == [rng.next() for _ in range(6)]


@given(weights(min_size=0))
def test_is_complete(w):
    assert p.is_complete(w) == o.is_complete(w)


def test_exact_default_and_zero():
    assert p.matching_sums([4], 2) == ()
    assert p.matching_sums([4], 2, match="nearest") == (0, 4)
    assert p.count([4], 2) == 0
    assert p.find_subsets([4], 2) == []
    assert list(p.iter_subsets([4], 2)) == []
    for w in ([], [1, 2]):
        assert p.count(w, 0) == 1
        assert tup(p.find_subsets(w, 0)) == [()]
        assert p.sample(w, 0, seed=0).size == 0
        assert p.min_cardinality_subset(w, 0).size == 0
        assert p.max_cardinality_subset(w, 0).size == 0
    assert p.sample([4], 2, size=0) == []


def test_batch_and_huge_targets():
    w = [4, 2, 2]
    huge = 2**80
    for mode in ("exact", "nearest", "up", "down"):
        result = p.find_subsets_many(iter(w), [huge+1, 3, 0, huge, 3],
                                     match=mode, masks=True, with_sums=True)
        assert list(result) == [0, 3, huge, huge+1]
        for t, (masks, sums) in result.items():
            expected = p.find_subsets(w, t, match=mode, masks=True, with_sums=True)
            np.testing.assert_array_equal(masks, expected[0])
            np.testing.assert_array_equal(sums, expected[1])


def test_sample_size_and_seed():
    w = [1, 1, 2, 2, 4, 8]
    assert p.sample(w, 6, seed=3).tolist() == p.sample(w, 6, size=5, seed=3)[0].tolist()
    assert all(sum(w[i] for i in d) == 6 for d in p.sample(w, 6, size=20))


def test_overflow_and_lazy():
    w = [1]*200
    with pytest.raises(OverflowError):
        p.count(w, 100)
    with pytest.raises(OverflowError):
        p.sample(w, 100)
    assert p.min_cardinality_subset(w, 100).size == 100
    assert p.max_cardinality_subset(w, 100).size == 100
    assert next(p.iter_subsets(w, 100)).tolist() == list(range(100))


def test_large_weights():
    w = [2**62, 2**62, 1]
    assert p.matching_sums(w, 2**70, match="nearest") == (2**63+1,)
    assert p.count(w, 2**62+1) == 2
    for query in (p.matching_sums, p.count):
        with pytest.raises(ValueError):
            query(np.array([2**63], dtype=np.uint64), 1)
        with pytest.raises(OverflowError):
            query([2**62]*4, 1)


def test_numpy_inputs_and_iterator_lifetime():
    expected = o.find_subsets([1, 2, 2, 4], 4)
    for arr in (np.array([1,2,2,4], dtype=np.int32),
                np.array([1,2,2,4], dtype=np.uint8),
                np.array([1,9,2,9,2,9,4])[::2]):
        assert tup(p.find_subsets(arr, np.int64(4))) == expected
    it = p.iter_subsets(np.array([1,2,2,4]), 4)
    gc.collect()
    assert tup(it) == expected


@pytest.mark.parametrize(("w", "t", "exc"), [
    ([3],1,ValueError), ([0],1,ValueError), ([-2],1,ValueError),
    ([1],-3,ValueError), ([1.0],1,TypeError), ([True],1,TypeError),
    ([1],1.0,TypeError), ([1],True,TypeError),
    (np.array([1.0]),1,TypeError), (np.array([-1,2]),1,ValueError),
    (np.array([[1,2]]),1,ValueError)])
def test_validation(w,t,exc):
    for fn in (p.find_subsets,p.matching_sums,p.count,p.sample,p.iter_subsets):
        with pytest.raises(exc):
            fn(w,t)


def test_other_validation():
    with pytest.raises(ValueError):
        p.matching_sums([1],1,match="bad")
    with pytest.raises(ValueError):
        p.find_subsets([1]*65,1,masks=True)
    with pytest.raises(ValueError):
        p.sample([1],1,seed=-1)
    with pytest.raises(ValueError):
        p.sample([1],1,size=-1)
    with pytest.raises(ValueError):
        p.find_subsets_many([1],[1,-1])
    with pytest.raises(ValueError):
        p.find_subsets_many([3],[])


@pytest.mark.parametrize(("w", "t", "match"), [
    ([4], 2, "nearest"),
    ([4,4], 6, "nearest"),
    ([1,1,2,2,4], 4, "exact"),
    ([], 0, "exact"),
])
def test_public_sampling_stream_and_uniformity(w, t, match):
    from collections import Counter
    support = o.find_subsets(w, t, match=match)
    size = 1000 * len(support)
    draws = tup(p.sample(w, t, size=size, seed=123, match=match))
    assert draws == dp.sample(w, t, n=size, seed=123, match=match)
    observed = Counter(draws)
    assert set(observed) == set(support)
    chi2 = sum((observed[s] - 1000)**2 / 1000 for s in support)
    assert chi2 <= len(support) - 1 + 6 * (2 * (len(support)-1))**0.5
