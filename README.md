# pow2subsets

Count, enumerate and uniformly sample subsets whose weights sum to a target.
Each weight must be a power of two. Items keep their original indices, so two
items with the same weight count as distinct choices. The Python API returns
NumPy arrays of indices and uses a C++17 core.

```python
>>> import pow2subsets as p
>>> weights = [1, 1, 2, 4]
>>> p.count(weights, 5)
2
>>> [indices.tolist() for indices in p.iter_subsets(weights, 5)]
[[0, 3], [1, 3]]
>>> p.min_cardinality_subset(weights, 4).tolist()
[3]
>>> p.max_cardinality_subset(weights, 4).tolist()
[0, 1, 2]
```

## Installation

With Python 3.9 or newer, the Python development headers and a C++17 compiler
available, clone the repository and install the package.

```sh
git clone https://github.com/valerio-maretti/pow2subsets.git
cd pow2subsets
python -m pip install .
```

Pip installs NumPy and sets up the build tools for the native extension.

## Choosing which sums match

Queries use exact matching by default. When a target falls between reachable
sums, use `match` to choose which subsets qualify.

```python
>>> p.matching_sums([2, 4], 3)
()
>>> p.matching_sums([2, 4], 3, match="nearest")
(2, 4)
```

| `match` | Reachable sums selected |
|---|---|
| `"exact"` | The target, if reachable |
| `"nearest"` | The closest sum, or both sums on a tie |
| `"down"` | The largest sum at or below the target |
| `"up"` | The smallest sum at or above the target, if one exists |

## Python API

| Function | Result |
|---|---|
| `matching_sums(weights, target)` | An ascending tuple of matching sums |
| `count(weights, target)` | Number of matching labelled subsets |
| `iter_subsets(weights, target)` | One index array at a time, in deterministic order |
| `find_subsets(weights, target)` | All matching index arrays in a list |
| `find_subsets_many(weights, targets)` | Matching subsets keyed by each distinct target |
| `min_cardinality_subset(weights, target)` | One matching subset with the fewest items |
| `max_cardinality_subset(weights, target)` | One matching subset with the most items |
| `sample(weights, target, size=None, *, seed=None)` | One uniform draw, or a list of draws with replacement when given a size |
| `is_complete(weights)` | Whether every integer from zero through the total weight is reachable |

Use `iter_subsets` when you only need the first few results or when all results
might exceed memory. With `with_sums=True` it yields `(sum, indices)` pairs.
The eager functions accept `with_sums=True` to return `(subsets, sums)` per
target, or `masks=True` to represent subsets as unsigned 64-bit masks for up to
64 items. Bit `i` refers to input item `i`.

Weights must be positive powers of two up to `2**62`, with total below
`2**64 - 1`. Targets must be nonnegative integers. The empty subset is the
unique match for zero. Counting and sampling support up to `2**64 - 2`
matching subsets and raise `OverflowError` above that limit.

The [example notebook](examples/tour.ipynb) walks through the API. The
[design notes](DESIGN.md) describe ordering, tie-breaking and the counting algorithm.

## Development

From a virtual environment in the repository root, install the package with
its test dependencies and run the test suite.

```sh
python -m pip install ".[test]"
python -m pytest
```

To create a source archive and compile a wheel from it, run

```sh
python -m pip install build
python -m build
```

Both distributions are written to `dist/`. The project is distributed under
the [MIT License](LICENSE). The compiled extension includes code from nanobind
and robin-map. Their licenses are in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
