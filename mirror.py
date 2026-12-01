#!/usr/bin/env python3
"""Mirror-symmetric trees: exact gap from the two symmetry sectors.

A mirror tree is two copies of a rooted "half" (H, c) joined either by an
edge between the two copies of c (centre edge, order 2 |H|) or through one new
vertex adjacent to both copies of c (centre vertex, order 2 |H| + 1).

Its spectrum splits into a symmetric and an antisymmetric sector, each the
spectrum of H with a small change at c:

    centre edge:    A_H + e_c e_c^T   and   A_H - e_c e_c^T
    centre vertex:  A_H with a pendant edge of weight sqrt(2) at c   and   A_H

lambda_1 is the top of the symmetric sector. For the trees of interest
lambda_2 is the top of the antisymmetric one; this is verified for every tree
by a pivot count, never assumed.

Each sector top is a simple, well-separated root of a scalar function: with
the half re-rooted at a hub w, F(x) = x - shift_w - sum over children of
weight^2 / pivot, increasing above its last pole, and that pole (the spectral
radius of the sector minus w) stays far below the root. So Newton's method in
mpmath converges quadratically, and the gap is a difference of two roots
computed with more digits than the gap has. That is 100 times faster than the
bisection in spectral.py, which has to resolve two nearly equal eigenvalues of
one matrix.

Search code, not rigorous: see README.
"""

from __future__ import annotations

from mpmath import mp, mpf


class Sector:
    """A rooted weighted tree with diagonal shifts, in elimination order."""

    def __init__(self, parent, root, shift=None, extra=None):
        """parent: parent array of the half (any root, parent[r] == -1).
        root: the vertex eliminated last (the hub).
        shift: {vertex: diagonal entry}. extra: {vertex: weight^2} for a
        pendant weighted leaf at that vertex."""
        n = len(parent)
        adj = [[] for _ in range(n)]
        for v, p in enumerate(parent):
            if p >= 0:
                adj[v].append(p)
                adj[p].append(v)
        order, up = [root], {root: -1}
        for v in order:
            for u in adj[v]:
                if u not in up:
                    up[u] = v
                    order.append(u)
        self.order = order[::-1]          # children before parents
        self.up = up
        self.root = root
        self.n = n
        self.shift = shift or {}
        self.extra = extra or {}

    def pivots(self, x):
        """(F(x), F'(x), number of negative pivots including the root's)."""
        acc = [0] * self.n
        dacc = [0] * self.n
        negative = 0
        for v in self.order:
            d = x - self.shift.get(v, 0) - acc[v]
            dd = 1 + dacc[v]
            if v in self.extra:           # pendant weighted leaf with pivot x
                if x < 0:
                    negative += 1
                d -= self.extra[v] / x
                dd += self.extra[v] / (x * x)
            if d < 0:
                negative += 1
            if v == self.root:
                return d, dd, negative
            p = self.up[v]
            acc[p] += 1 / d
            dacc[p] += dd / (d * d)

    def top_float(self, upper):
        """Largest eigenvalue in double precision, by bisection on pivots."""
        lo, hi = 0.0, float(upper)
        for _ in range(70):
            mid = (lo + hi) / 2
            try:
                neg = self.pivots(mid)[2]
            except ZeroDivisionError:
                neg = 1
            if neg:
                lo = mid
            else:
                hi = mid
        return hi

    def top(self, upper, bits):
        """Largest eigenvalue to about 2^-bits, by Newton from a double start."""
        mp.prec = bits + 64
        x = mpf(self.top_float(upper)) + mpf(2) ** -30
        tiny = mpf(2) ** (-bits)
        for _ in range(60):
            f, df, neg = self.pivots(x)
            step = f / df
            x -= step
            if abs(step) < tiny:
                break
        else:
            raise ArithmeticError("Newton did not converge")
        # The root must be the top eigenvalue: no negative pivot just above
        # it, exactly one (the root's) just below.
        eps = tiny * 2 ** 20
        if self.pivots(x + eps)[2] != 0 or self.pivots(x - eps)[2] != 1:
            raise ArithmeticError("converged to a root that is not the top eigenvalue")
        return x


def mirror_gap(parent, centre, hub, centre_vertex: bool, bits: int = 256, max_bits: int = 8192):
    """(lambda_1, lambda_2, gap) of the mirror tree of the half `parent`.

    Raises ArithmeticError when lambda_2 is not the antisymmetric top; such a
    tree has to go through spectral.top_two instead."""
    order = 2 * len(parent) + (1 if centre_vertex else 0)
    if centre_vertex:
        sym = Sector(parent, hub, extra={centre: 2})
        anti = Sector(parent, hub)
    else:
        sym = Sector(parent, hub, shift={centre: 1})
        anti = Sector(parent, hub, shift={centre: -1})
    while bits <= max_bits:
        l1 = sym.top(order, bits)
        l2 = anti.top(order, bits)
        gap = l1 - l2
        if gap > mpf(2) ** (-bits + 60):
            # lambda_2 of the tree is l2 iff the symmetric sector has exactly
            # one eigenvalue above l2.
            mid = l2 + gap / 2
            if sym.pivots(mid)[2] != 1:
                raise ArithmeticError("lambda_2 is not the antisymmetric top")
            return l1, l2, gap
        bits *= 2
    raise ArithmeticError(f"gap not resolved at {max_bits} bits")


def mirror_parent(parent, centre, centre_vertex: bool) -> list[int]:
    """Parent array of the whole mirror tree, with parent[v] < v: vertex 0 is
    the centre vertex, or the first copy of `centre` when the centre is an
    edge."""
    n = len(parent)
    adj = [[] for _ in range(n)]
    for v, p in enumerate(parent):
        if p >= 0:
            adj[v].append(p)
            adj[p].append(v)
    out = [-1] if centre_vertex else []
    for copy in range(2):
        # The copy's `centre` hangs from the centre vertex, or (second copy,
        # centre edge) from the first copy's `centre`, which is vertex 0.
        label = {centre: len(out)}
        out.append(0 if (centre_vertex or copy) else -1)
        queue = [centre]
        for v in queue:
            for u in adj[v]:
                if u not in label:
                    label[u] = len(out)
                    out.append(label[v])
                    queue.append(u)
    return out
