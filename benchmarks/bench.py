"""Benchmarks: the compiled package against the brute-force oracle, and scaling with n.

Run from the repository root after installing the package:

    python benchmarks/bench.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

import pow2subsets as p

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import oracle  # noqa: E402


def best(fn, reps: int) -> float:
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def fmt(seconds: float) -> str:
    if seconds >= 1:
        return f"{seconds:7.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:7.2f} ms"
    return f"{seconds * 1e6:7.1f} us"


def dense(n: int, rng) -> tuple[np.ndarray, int]:
    """Few distinct powers, target ~ total / 2: many valid subsets."""
    w = 2 ** rng.integers(0, 3, n)
    return w, int(w.sum() // 2)


def sparse(n: int, rng) -> tuple[np.ndarray, int]:
    """Many distinct powers, random target: few valid subsets."""
    w = 2 ** rng.integers(0, 12, n)
    return w, int(rng.integers(1, w.sum()))


def vs_oracle() -> None:
    print("find_subsets: package vs brute-force oracle")
    print(f"{'case':>14} {'subsets':>9} {'oracle':>11} {'package':>11} {'speed-up':>9}")
    rng = np.random.default_rng(0)
    for make in (sparse, dense):
        for n in (8, 12, 16):
            w, t = make(n, rng)
            wl = w.tolist()
            t_o = best(lambda: oracle.find_subsets(wl, t, match="nearest"), 1 if n >= 16 else 3)
            t_p = best(lambda: p.find_subsets(w, t, match="nearest"), 5)
            print(f"{make.__name__ + ' n=' + str(n):>14} {p.count(w, t, match='nearest'):>9} {fmt(t_o)} {fmt(t_p)} {t_o / t_p:8.0f}x")


def scaling() -> None:
    print("\nscaling, no counting: longest / shortest / first of iter_subsets / matching_sums")
    print(f"{'n':>7} {'longest':>11} {'shortest':>11} {'first':>11} {'nearest':>11}")
    rng = np.random.default_rng(1)
    for n in (64, 256, 1024, 4096):
        w = 2 ** rng.integers(0, 16, n)
        t = int(w.sum() // 3)
        t_l = best(lambda: p.max_cardinality_subset(w, t, match="nearest"), 3)
        t_s = best(lambda: p.min_cardinality_subset(w, t, match="nearest"), 3)
        t_f = best(lambda: next(p.iter_subsets(w, t, match="nearest")), 3)
        t_n = best(lambda: p.matching_sums(w, t, match="nearest"), 20)
        print(f"{n:>7} {fmt(t_l)} {fmt(t_s)} {fmt(t_f)} {fmt(t_n)}")

    print("\ncounting (weights spread over 2**0..2**40, so counts fit in uint64)")
    print(f"{'n':>7} {'count':>22} {'count time':>11} {'sample x1000':>13}")
    for n in (16, 32, 48, 64):
        w = 2 ** rng.integers(0, 41, n)
        t = int(w.sum() // 2)
        c = p.count(w, t, match="nearest")
        t_c = best(lambda: p.count(w, t, match="nearest"), 5)
        t_s = best(lambda: p.sample(w, t, size=1000, seed=0, match="nearest"), 3)
        print(f"{n:>7} {c:>22} {fmt(t_c)} {fmt(t_s):>13}")


if __name__ == "__main__":
    vs_oracle()
    scaling()
