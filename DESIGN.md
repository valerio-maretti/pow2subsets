# Design notes

## Mathematical problem and public API

Items are labelled by their original indices, even when their weights coincide.
Weights are positive powers of two up to 2^62, with total < 2^64 - 1.
Empty input is valid. Targets are nonnegative integers. The empty subset is the
unique subset of sum zero. Non-integer inputs (including booleans) raise TypeError;
invalid integer values raise ValueError, and numeric overflow raises OverflowError.

Let S be the set of reachable subset sums, including zero. Every target query
accepts a keyword-only `match` with the same semantics:

| Policy | Matching sums |
|---|---|
| exact (default) | target if in S, otherwise none |
| nearest | all sums minimizing absolute distance from the target |
| up | smallest sum >= target, if one exists |
| down | largest sum <= target |

`matching_sums` returns a sorted tuple of zero, one or two integers; no sentinel
values. Exact queries never silently round. When equally near, both sums qualify.

| Function | Result |
|---|---|
| count | number of matching labelled subsets, zero if none |
| find_subsets | list of index arrays, or uint64 masks with masks=True (n <= 64) |
| iter_subsets | lazy iterator over the same subsets |
| find_subsets_many | dictionary for each distinct target, including zero |
| min_cardinality_subset | one matching subset of smallest cardinality |
| max_cardinality_subset | one matching subset of largest cardinality |
| sample | uniform draws with replacement; size=None returns one array |
| is_complete | whether all sums from zero through the total are reachable |

The cardinality queries and sampling raise ValueError when no matching subset
exists. Sampling zero draws returns an empty list even when support is empty.
The batch function accepts the same output options as find_subsets. With
with_sums=True, eager enumeration returns (subsets, aligned sums); lazy
enumeration yields (sum, indices).

Order is increasing mask over the stable ascending weight sort; returned indices
and masks use original input positions. For each exact sum, the smallest mask
has maximum cardinality and the largest mask has minimum cardinality. The
extremal weight multiset is unique, with freedom only among equally weighted items.
Across two equally near sums, equal cardinalities prefer the lower sum.
Sampling orders the rank space by matching sum, then sorted mask, and uses an
explicit reproducible PRNG. Uniformity is over labelled subsets, not weight multisets.

Completeness is the usual sorted-prefix criterion: every weight is at most one
plus the sum of preceding weights. An empty inventory is complete.

## Algorithm: DP over multiplicity classes

Implemented and validated in `tests/dp_reference.py` (pure Python, test-only); the C++ core must
give identical results and the identical random stream.

Let `m_j` = number of items of weight `2^j` (`j = 0..J`). A subset is described by counts
`k_j ∈ [0, m_j]`; it has sum `Σ k_j 2^j` and there are `Π C(m_j, k_j)` labelled subsets with those
counts. In sorted order the items of a level occupy consecutive positions, higher levels above.

**Prefix counts.** `F(j, x)` = number of labelled subsets of the items of levels `< j` with sum `x`:
`F(0, x) = [x = 0]`, `F(j+1, x) = Σ_t C(m_j, t) · F(j, x - t·2^j)`, and `F(j, x) = 0` outside
`[0, cap_j]`, `cap_j = Σ_{i<j} m_i 2^i`. Memoised; only `x` of the form `s - Σ_{i≥j} k_i 2^i` are
ever queried, and at most `cap_j / 2^j + 1 ≤ n + 1` of them fit in `[0, cap_j]`, so the table has
`O(J · n)` entries, each computed in `O(max m_j)`. `count(s) = F(J+1, s)`.

**Walking the items.** Decide the items from the highest sorted position down to 0. With `b` items
of level `j` still undecided and `rem` left to cover, the number of completions is
`Σ_t C(b, t) · F(j, rem - t·2^j)`. Exclude-before-include visits the subsets in increasing
sorted-mask order, and the completion counts give, without dead ends:
- **lazy enumeration** (DFS, skip branches with 0 completions): `O(n)` work per subset, plus the
  `O(n · max m_j)` completion sums; with several matching sums the streams are merged by mask;
- **unranking**: compare the rank with the "exclude" count at each item;
- **maximum / minimum cardinality**: the first / last subset of each matching sum (smallest / largest sorted
  mask, which are a maximum / minimum cardinality subset, lemma tested in `tests/test_oracle.py`); no
  `maxlen` / `minlen` tables needed;
- **uniform sample**: `unrank(below(N))` with `N` the number of valid subsets: one PRNG call per
  draw (more only on rejection), exactly uniform. Order of the rank space: lo sum first, then hi;
  increasing sorted mask within a sum.

**Matching sums** needs no DP: for powers of two, greedy largest-first gives the largest subset sum
`<= x` (lemma tested). `lo = maxfill(target)` (zero is reachable), `hi = total - maxfill(total - target)`
(complement), then compare the distances. `O(J)`.

**PRNG** (fixed, so results match on every platform and between Python and C++): xoshiro256**
1.0, state = four outputs of SplitMix64(seed); `below(N)` = draw `x` until `x >= 2^64 mod N`,
return `x mod N`. Reference vectors in `tests/test_dp_reference.py`.

Counts are uint64 (decided). Counts can reach 2^64 only with 64+ items. The core saturates
internally at `2^64 - 1` ("too large"), so `count` and `sample` raise `OverflowError` for
counts `>= 2^64 - 1` (checked additions/multiplications), never saturate silently,
because uniform sampling needs exact counts. Enumeration and maximum/minimum cardinality are unaffected.

## Testing plan

- Oracle: `itertools.combinations` over item ids, brute force for `n ≤ ~16`.
- Properties (hypothesis): count == len(find_subsets); every returned subset sums to a matching sum;
  sample frequencies match uniform (chi-square) with fixed seeds; maximum/minimum cardinality are extremal;
  nearest sum minimises |sum - target| over all subset sums.
- Edge cases: target 0, 1, total, total + 1, single item, all equal weights, missing powers.
- Determinism: same seed → same output on every platform (own PRNG, e.g. splitmix64 / xoshiro).
