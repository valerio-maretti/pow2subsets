"""Brute-force reference implementation of the semantics in DESIGN.md.

Used only by the tests, as the source of truth for the real implementation. It enumerates all
2**n subsets, so keep n small (<= ~16). Clarity over speed: every function follows the spec
literally.

Conventions
-----------
- Items are identified by their index in the caller's ``weights`` sequence.
- A subset is returned as a tuple of item indices in increasing order.
- "Sorted mask": bit ``p`` of the mask is the item at position ``p`` after a stable ascending sort
  of the weights. Enumeration order and longest/shortest tie-breaks are defined on it.
"""

from __future__ import annotations

import numbers
from collections.abc import Iterable, Sequence

Subset = tuple[int, ...]


# --------------------------------------------------------------------------- validation


def _as_int(x: object, name: str) -> int:
    if isinstance(x, bool) or not isinstance(x, numbers.Integral):
        raise TypeError(f"{name} must be an integer, got {type(x).__name__}")
    return int(x)


def is_pow2(x: int) -> bool:
    return x > 0 and x & (x - 1) == 0


def check_weights(weights: Iterable[object], *, allow_empty: bool = True) -> list[int]:
    w = [_as_int(v, "weight") for v in weights]
    if not w and not allow_empty:
        raise ValueError("weights must not be empty")
    for v in w:
        if not is_pow2(v):
            raise ValueError(f"every weight must be a positive power of two, got {v}")
    return w


def check_target(target: object) -> int:
    t = _as_int(target, "target")
    if t < 0:
        raise ValueError(f"target must be >= 0, got {t}")
    return t


# --------------------------------------------------------------------------- subsets


def sorted_order(w: Sequence[int]) -> list[int]:
    """Item indices in stable ascending order of weight (position p -> item index)."""
    return sorted(range(len(w)), key=lambda i: w[i])


def all_subsets(w: Sequence[int]) -> list[tuple[int, Subset]]:
    """Every subset as ``(sorted_mask, items)``, in increasing sorted-mask order."""
    order = sorted_order(w)
    n = len(w)
    out = []
    for mask in range(1 << n):
        items = tuple(sorted(order[p] for p in range(n) if mask >> p & 1))
        out.append((mask, items))
    return out


def subset_sum(w: Sequence[int], items: Iterable[int]) -> int:
    return sum(w[i] for i in items)


def reachable_sums(weights: Iterable[object]) -> set[int]:
    """Sums of all subsets."""
    w = check_weights(weights)
    sums = {0}
    for v in w:
        sums |= {s + v for s in sums}
    return sums


# --------------------------------------------------------------------------- queries

def matching_sums(weights, target, *, match="exact"):
    sums = reachable_sums(weights)
    t = check_target(target)
    if match == "exact":
        return (t,) if t in sums else ()
    if match == "up":
        return (min(s for s in sums if s >= t),) if t <= max(sums) else ()
    if match == "down":
        return (max(s for s in sums if s <= t),)
    if match != "nearest":
        raise ValueError("invalid match")
    d = min(abs(s - t) for s in sums)
    return tuple(sorted(s for s in sums if abs(s - t) == d))


def candidates(weights, target, match="exact"):
    w = check_weights(weights)
    ok = set(matching_sums(w, target, match=match))
    return [(m, items, subset_sum(w, items)) for m, items in all_subsets(w)
            if subset_sum(w, items) in ok]


def find_subsets(weights, target, *, match="exact", with_sums=False):
    rows = candidates(weights, target, match)
    return [(s, items) for _, items, s in rows] if with_sums else [items for _, items, _ in rows]


def count(weights, target, *, match="exact"):
    return len(find_subsets(weights, target, match=match))


def is_complete(weights):
    s = 1
    for v in sorted(check_weights(weights)):
        if v > s:
            return False
        s += v
    return True
