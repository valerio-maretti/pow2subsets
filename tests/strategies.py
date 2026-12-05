"""Hypothesis strategies shared by the test modules."""

from hypothesis import strategies as st

MAX_ITEMS = 10  # the oracle enumerates 2**n subsets
MAX_EXP = 6


def weights(min_size: int = 1, max_size: int = MAX_ITEMS, max_exp: int = MAX_EXP):
    """Unsorted lists of powers of two (duplicates and missing powers allowed)."""
    return st.lists(st.integers(0, max_exp).map(lambda e: 1 << e), min_size=min_size, max_size=max_size)


@st.composite
def weights_and_target(draw, min_size: int = 1, max_size: int = MAX_ITEMS, margin: int = 5):
    """Weights plus a target in ``[0, total + margin]``."""
    w = draw(weights(min_size, max_size))
    t = draw(st.integers(0, sum(w) + margin))
    return w, t
