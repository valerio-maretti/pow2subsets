"""Exact counting, enumeration and uniform sampling of binary-weighted subsets.

Items are labelled by their original indices. The empty subset has sum zero.
All queries match the target exactly by default; approximate matching is opt-in.
Weights are powers of two <= 2**62, total < 2**64 - 1; counts are exact through 2**64 - 2.
"""
from __future__ import annotations

import operator
import os
from collections.abc import Iterable, Iterator
from importlib.metadata import version
from typing import Any, Literal, Union

import numpy as np

from . import _core

__all__ = [
    "count", "matching_sums", "find_subsets", "iter_subsets", "find_subsets_many",
    "min_cardinality_subset", "max_cardinality_subset", "sample", "is_complete",
]

__version__ = version("pow2subsets")

_U64_MAX = 2**64 - 1
_MAX_WEIGHT = 2**62

IntArray = np.ndarray  # 1-d int64 array of item indices
Weights = Union[Iterable[int], np.ndarray]
Match = Literal["exact", "nearest", "up", "down"]


# =========================================================================== validation


def _int(x: Any, name: str) -> int:
    if isinstance(x, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got bool")
    try:
        return operator.index(x)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {type(x).__name__}") from None


def _weights(weights: Weights) -> np.ndarray:
    """Validate the types and return a C-contiguous uint64 copy/view (values checked by the core)."""
    if isinstance(weights, np.ndarray):
        if weights.ndim != 1:
            raise ValueError(f"weights must be 1-d, got {weights.ndim}-d")
        if weights.dtype.kind not in "iu":
            raise TypeError(f"weights must have an integer dtype, got {weights.dtype}")
        if weights.size and weights.dtype.kind == "i" and weights.min() <= 0:
            raise ValueError("every weight must be a positive power of two")
        arr = np.ascontiguousarray(weights, dtype=np.uint64)
    else:
        values = [_int(v, "weight") for v in weights]
        for v in values:
            if v <= 0 or v > _MAX_WEIGHT:
                # the core checks powers of two; out-of-range values cannot even be stored
                raise ValueError(f"every weight must be a positive power of two <= 2**62, got {v}")
        arr = np.array(values, dtype=np.uint64)
    return arr


def _target(target: Any) -> int:
    t = _int(target, "target")
    if t < 0:
        raise ValueError(f"target must be >= 0, got {t}")
    return min(t, _U64_MAX)  # any larger target is above every possible total


def _seed(seed: Any) -> int:
    if seed is None:
        return int.from_bytes(os.urandom(8), "little")
    s = _int(seed, "seed")
    if not 0 <= s <= _U64_MAX:
        raise ValueError(f"seed must be in [0, 2**64 - 1], got {s}")
    return s


def _size(size: Any) -> int | None:
    if size is None:
        return None
    k = _int(size, "size")
    if k < 0:
        raise ValueError(f"size must be >= 0, got {k}")
    return k


def _problem(weights: Weights) -> _core.Problem:
    return _core.Problem(_weights(weights))


def _unflatten(indices: np.ndarray, offsets: np.ndarray) -> list[IntArray]:
    return [indices[a:b] for a, b in zip(offsets[:-1].tolist(), offsets[1:].tolist())]



def _match(match: Match) -> _core.Match:
    if match not in ("exact", "nearest", "up", "down"):
        raise ValueError("match must be 'exact', 'nearest', 'up', or 'down'")
    return getattr(_core.Match, match)


def matching_sums(weights: Weights, target: int, *, match: Match = "exact") -> tuple[int, ...]:
    """Reachable sums satisfying the policy, in ascending order.

    "exact": target only; "nearest": all closest sums (including ties);
    "up": smallest reachable sum >= target; "down": largest <= target.
    Returns an empty tuple when no sum matches. Zero is always reachable.
    """
    return tuple(_core.WeightCounts(_weights(weights)).matching_sums(_target(target), _match(match)))


def count(weights: Weights, target: int, *, match: Match = "exact") -> int:
    """Count matching labelled subsets; zero if none exist."""
    return int(_problem(weights).count(_target(target), _match(match)))


def find_subsets(weights: Weights, target: int, *, match: Match = "exact",
                 with_sums: bool = False, masks: bool = False) -> Any:
    """List matching subsets in increasing stable weight-sorted mask order.

    Returns index arrays, or uint64 masks (at most 64 items; bit i = input item i).
    With with_sums=True, returns (subsets, sums), with aligned uint64 sums.
    """
    return _find(_problem(weights), _target(target), _match(match), with_sums, masks)


def _find(p, target, match, with_sums, masks):
    if masks:
        subsets, sums = p.subsets_masks(target, match)
    else:
        indices, offsets, sums = p.subsets_flat(target, match)
        subsets = _unflatten(indices, offsets)
    return (subsets, sums) if with_sums else subsets


def iter_subsets(weights: Weights, target: int, *, match: Match = "exact",
                 with_sums: bool = False) -> Iterator[Any]:
    """Lazily yield matching index arrays, or (sum, indices) pairs."""
    p = _problem(weights)
    t, mode = _target(target), _match(match)

    def gen():
        for s, items in p.iter_subsets(t, mode):
            yield (int(s), items) if with_sums else items

    return gen()


def find_subsets_many(weights: Weights, targets: Iterable[int], *, match: Match = "exact",
                      with_sums: bool = False, masks: bool = False) -> dict[int, Any]:
    """Mapping from each distinct target (including zero) to its matching subsets."""
    p = _problem(weights)
    mode = _match(match)
    ts = sorted({_int(t, "target") for t in targets})
    if ts and ts[0] < 0:
        raise ValueError("targets must be >= 0")
    return {t: _find(p, _target(t), mode, with_sums, masks) for t in ts}


def max_cardinality_subset(weights: Weights, target: int, *, match: Match = "exact") -> IntArray:
    """Maximum-cardinality matching subset; raises ValueError if none exist.

    Ties prefer the lower sum, then the smallest stable weight-sorted mask.
    """
    return _problem(weights).longest(_target(target), _match(match))


def min_cardinality_subset(weights: Weights, target: int, *, match: Match = "exact") -> IntArray:
    """Minimum-cardinality matching subset; raises ValueError if none exist.

    Ties prefer the lower sum, then the largest stable weight-sorted mask.
    """
    return _problem(weights).shortest(_target(target), _match(match))


def sample(weights: Weights, target: int, size: int | None = None, *,
           match: Match = "exact", seed: int | None = None) -> Any:
    """Uniformly sample matching labelled subsets, with replacement.

    size=None returns one index array; an integer returns a list of draws.
    Raises ValueError if no matching subset exists and a draw is requested.
    A given seed is reproducible across platforms.
    """
    k = _size(size)
    indices, offsets = _problem(weights).sample(
        _target(target), _match(match), _seed(seed), 1 if k is None else k)
    draws = _unflatten(indices, offsets)
    return draws[0] if k is None else draws


def is_complete(weights: Weights) -> bool:
    """Whether every integer from zero to the total is a reachable subset sum."""
    return bool(_core.is_complete(_weights(weights)))
