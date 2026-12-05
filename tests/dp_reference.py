"""Readable pure-Python version of the multiplicity-class DP (see DESIGN.md).

Used only by the tests: it is validated against the brute-force oracle, and the C++ core is then
validated against it (same results, same random stream for a given seed). Polynomial in the
number of items; no 2**n enumeration anywhere.

Notation
--------
- Level ``j`` holds the ``m[j]`` items of weight ``2**j``. Items are ranked by a stable ascending
  sort of the weights ("sorted positions"); the items of a level occupy consecutive positions.
- ``F(j, x)`` = number of labelled subsets of the items of levels ``< j`` whose sum is ``x``.
- Decisions go from the highest sorted position down to 0. Excluding before including visits the
  subsets in increasing sorted-mask order (the order of ``find_subsets``).
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Iterator
from math import comb

from oracle import Subset, _as_int, check_target, check_weights

MASK64 = (1 << 64) - 1


# =========================================================================== PRNG


def _rotl(x: int, k: int) -> int:
    return ((x << k) | (x >> (64 - k))) & MASK64


class SplitMix64:
    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)


class Xoshiro256ss:
    """xoshiro256** 1.0; the four state words come from SplitMix64(seed)."""

    def __init__(self, seed: int | None = None, *, state: tuple[int, int, int, int] | None = None):
        if state is None:
            sm = SplitMix64(seed if seed is not None else 0)
            state = (sm.next(), sm.next(), sm.next(), sm.next())
        self.s = list(state)

    def next(self) -> int:
        s = self.s
        result = (_rotl((s[1] * 5) & MASK64, 7) * 9) & MASK64
        t = (s[1] << 17) & MASK64
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = _rotl(s[3], 45)
        return result

    def below(self, n: int) -> int:
        """Uniform integer in ``[0, n)``, ``1 <= n < 2**64``, by rejection (exact)."""
        if not 1 <= n <= MASK64:
            raise ValueError("bound must be in [1, 2**64 - 1]")
        threshold = ((1 << 64) - n) % n  # 2**64 mod n: reject the incomplete last block
        while True:
            x = self.next()
            if x >= threshold:
                return x % n


# =========================================================================== tables


class Problem:
    """Weights preprocessed into levels, plus the memoised count tables."""

    def __init__(self, weights: Iterable[object]):
        w = check_weights(weights)
        self.weights = w
        self.n = len(w)
        self.total = sum(w)
        self.top = max(w, default=1).bit_length() - 1  # highest level J
        order = sorted(range(self.n), key=lambda i: w[i])  # sorted position -> item
        self.pos = {item: p for p, item in enumerate(order)}
        # level_items[j]: items of level j in increasing sorted position
        self.level_items: list[list[int]] = [[] for _ in range(self.top + 1)]
        for item in order:
            self.level_items[w[item].bit_length() - 1].append(item)
        self.m = [len(items) for items in self.level_items]
        # cap[j] = sum of all weights in levels < j
        self._memo: dict[tuple[int, int], int] = {}
        self.cap = [0] * (self.top + 2)
        for j in range(self.top + 1):
            self.cap[j + 1] = self.cap[j] + self.m[j] * (1 << j)

    # ----------------------------------------------------------------- counting

    def F(self, j: int, x: int) -> int:
        """Subsets of the levels < j summing to x."""
        if x < 0 or x > self.cap[j]:
            return 0
        if j == 0:
            return 1 if x == 0 else 0
        key = (j, x)
        if key not in self._memo:
            self._memo[key] = self._F(j, x)
        return self._memo[key]

    def _F(self, j: int, x: int) -> int:
        lvl = j - 1
        mj = self.m[lvl]
        total = 0
        for t in range(min(mj, x >> lvl) + 1):
            rest = x - (t << lvl)
            total += comb(mj, t) * self.F(lvl, rest)
        return total

    def block_count(self, j: int, b: int, rem: int) -> int:
        """Completions when ``b`` items of level ``j`` are still undecided and ``rem`` is left.

        """
        total = 0
        for t in range(min(b, max(rem, 0) >> j) + 1):
            rest = rem - (t << j)
            total += comb(b, t) * self.F(j, rest)
        return total

    def count_sum(self, s: int) -> int:
        return self.F(self.top + 1, s)

    # ----------------------------------------------------------------- walking

    def _decisions(self) -> list[tuple[int, int, int]]:
        """``(level, item, undecided items of that level including this one)``, top position first."""
        out = []
        for j in range(self.top, -1, -1):
            items = self.level_items[j]
            for k, item in enumerate(reversed(items)):
                out.append((j, item, len(items) - k))
        return out

    def iter_sum(self, s: int, *, descending: bool = False) -> Iterator[tuple[int, Subset]]:
        """Subsets summing to ``s`` as ``(sorted_mask, items)``, in sorted-mask order."""
        if self.count_sum(s) == 0:
            return
        dec = self._decisions()
        chosen: list[int] = []

        def rec(idx: int, rem: int) -> Iterator[tuple[int, Subset]]:
            if idx == len(dec):
                mask = sum(1 << self.pos[i] for i in chosen)
                yield mask, tuple(sorted(chosen))
                return
            j, item, b = dec[idx]
            branches = [(False, rem), (True, rem - (1 << j))]
            if descending:
                branches.reverse()
            for took, r in branches:
                if r < 0 or self.block_count(j, b - 1, r) == 0:
                    continue
                if took:
                    chosen.append(item)
                yield from rec(idx + 1, r)
                if took:
                    chosen.pop()

        yield from rec(0, s)

    def unrank_sum(self, s: int, rank: int) -> Subset:
        """The ``rank``-th subset (0-based, increasing sorted mask) among those summing to ``s``."""
        if not 0 <= rank < self.count_sum(s):
            raise IndexError("rank out of range")
        chosen = []
        rem = s
        for j, item, b in self._decisions():
            excluded = self.block_count(j, b - 1, rem)
            if rank < excluded:
                pass
            else:
                rank -= excluded
                chosen.append(item)
                rem -= 1 << j
        assert rem == 0 and rank == 0
        return tuple(sorted(chosen))

    # ----------------------------------------------------------------- greedy

    def max_fill(self, x: int) -> int:
        """Largest subset sum <= x (empty subset allowed, so >= 0); greedy is exact for powers of 2."""
        rem = x
        for j in range(self.top, -1, -1):
            k = min(self.m[j], rem >> j)
            rem -= k << j
        return x - rem


# =========================================================================== public-like API

def matching_sums(weights, target, *, match="exact"):
    p = Problem(weights)
    t = check_target(target)
    if t > p.total:
        return () if match in ("exact", "up") else (p.total,)
    lo = p.max_fill(t)
    if lo == t:
        return (t,)
    if match == "exact":
        return ()
    if match == "down":
        return (lo,)
    hi = p.total - p.max_fill(p.total - t)
    if match == "up" or hi - t < t - lo:
        return (hi,)
    if t - lo < hi - t:
        return (lo,)
    return (lo, hi)


def find_subsets(weights, target, *, match="exact", with_sums=False):
    p = Problem(weights)
    def stream(s):
        for mask, items in p.iter_sum(s):
            yield mask, s, items
    rows = heapq.merge(*(stream(s) for s in matching_sums(p.weights, target, match=match)))
    return [(s, items) if with_sums else items for _, s, items in rows]


def count(weights, target, *, match="exact"):
    p = Problem(weights)
    return sum(p.count_sum(s) for s in matching_sums(p.weights, target, match=match))


def sample(weights, target, n=1, *, seed, match="exact"):
    p = Problem(weights)
    sums = matching_sums(p.weights, target, match=match)
    sizes = [p.count_sum(s) for s in sums]
    total = sum(sizes)
    if n == 0:
        return []
    if total == 0:
        raise ValueError("no matching subset")
    if total >= MASK64:
        raise OverflowError("the number of matching subsets exceeds 2**64 - 2")
    rng = Xoshiro256ss(seed)
    out = []
    for _ in range(n):
        r = rng.below(total)
        for s, size in zip(sums, sizes):
            if r < size:
                out.append(p.unrank_sum(s, r))
                break
            r -= size
    return out
