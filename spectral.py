"""High-precision top two adjacency eigenvalues of trees, by Sturm counts.

The spectral gaps in this project are far below double precision (around
1e-100 for trees of order 199), so eigenvalues are located by bisection on
the number of eigenvalues above a point, evaluated in mpmath at a working
precision that is raised until the gap is resolved.

This is search code: its rounding is not rigorous. A candidate found here
would still have to be confirmed in exact arithmetic.
"""

from __future__ import annotations

from typing import Callable, Sequence

from mpmath import mp, mpf

Count = Callable[[mpf], int]


def chain_count(weights: Sequence[int]) -> Count:
    """Eigenvalues above x of the zero-diagonal tridiagonal matrix whose
    squared off-diagonal entries are `weights` (a quotient of a caterpillar-like
    tree by an equitable partition)."""

    def count(x: mpf) -> int:
        d = x
        negative = 1 if d < 0 else 0
        for w in weights:
            if d == 0:
                d = mpf(2) ** (-mp.prec)
            d = x - w / d
            if d < 0:
                negative += 1
        return negative

    return count


def tree_count(parent: Sequence[int]) -> Count:
    """Eigenvalues above x of the tree given by a parent array.

    parent[0] == -1 and parent[v] < v, so reversed index order is a post-order.
    """
    n = len(parent)

    def count(x: mpf) -> int:
        acc = [mpf(0)] * n
        negative = 0
        for v in range(n - 1, -1, -1):
            d = x - acc[v]
            if d == 0:
                d = mpf(2) ** (-mp.prec)
            if d < 0:
                negative += 1
            if v:
                acc[parent[v]] += 1 / d
        return negative

    return count


def _top_two_at(count: Count, upper: int, bits: int):
    """Enclosures of the two largest eigenvalues to width 2^-bits, or None when
    this precision does not separate them."""
    mp.prec = bits + 64
    width = mpf(2) ** (-bits)
    lo1, hi1 = mpf(0), mpf(upper)
    lo2, sep = mpf(0), None
    while hi1 - lo1 > width:
        mid = (lo1 + hi1) / 2
        c = count(mid)
        if c == 0:
            hi1 = mid
        else:
            lo1 = mid
            if c == 1:
                if sep is None or mid < sep:
                    sep = mid
            else:
                lo2 = mid
    if sep is None:
        return None
    hi2 = sep
    while hi2 - lo2 > width:
        mid = (lo2 + hi2) / 2
        if count(mid) >= 2:
            lo2 = mid
        else:
            hi2 = mid
    return (lo1, hi1), (lo2, hi2)


def top_two(count: Count, order: int, bits: int = 128, max_bits: int = 8192, rel_bits: int = 40):
    """(lambda1, lambda2, gap) as mpf midpoints, with the gap known to a
    relative error below 2^-rel_bits. `order` bounds the spectral radius: for
    a tree lambda1 <= sqrt(order - 1) < order."""
    while bits <= max_bits:
        found = _top_two_at(count, order, bits)
        if found is not None:
            (lo1, hi1), (lo2, hi2) = found
            gap_lo = lo1 - hi2
            if gap_lo > 0 and (hi1 - lo2) - gap_lo < gap_lo * mpf(2) ** (-rel_bits):
                l1, l2 = (lo1 + hi1) / 2, (lo2 + hi2) / 2
                return l1, l2, l1 - l2
        bits *= 2
    raise ArithmeticError(f"gap not resolved at {max_bits} bits")


def broom_weights(a: int, b: int, path: int) -> list[int]:
    """Quotient chain of the double broom: a leaves on one end of a path with
    `path` vertices, b leaves on the other. Every eigenvalue outside the
    quotient is 0, so the two largest eigenvalues are those of the chain."""
    if path < 2:
        raise ValueError("the path needs at least two vertices")
    return ([a] if a else []) + [1] * (path - 1) + ([b] if b else [])


def broom_gap(a: int, b: int, path: int, rel_bits: int = 40):
    return top_two(chain_count(broom_weights(a, b, path)), a + b + path, rel_bits=rel_bits)
