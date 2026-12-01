#!/usr/bin/env python3
"""Mirror trees close to a balanced double comet, against g_n.

Half of a comet: a handle path from the centre end c to a hub w, and k leaves
at w. This sweep adds EXTRA more vertices to the half in every possible way
(each new vertex hangs from any vertex already present), mirrors the result
about a centre edge or a centre vertex, and compares the gap with g_n. Halves
that are again comet halves are skipped; isomorphic halves are computed once.

These are exactly the mirror trees whose two sides have small defect in the
sense of arXiv:2610.02913, so a symmetric minimiser other than a comet would
show up here.

Usage: mirror_sweep.py EXTRA N_MIN N_MAX [WORKERS]
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mpmath import mp, mpf

from mirror import mirror_gap, mirror_parent
from spectral import top_two, tree_count

BASELINE = json.loads(Path(__file__).with_name("baseline.json").read_text())


def canonical(parent, root=0) -> str:
    """AHU code of the half rooted at the centre end."""
    children = [[] for _ in parent]
    for v, p in enumerate(parent):
        if p >= 0:
            children[p].append(v)
    code = [""] * len(parent)
    for v in range(len(parent) - 1, -1, -1):      # parent[v] < v
        code[v] = "(" + "".join(sorted(code[u] for u in children[v])) + ")"
    return code[root]


def is_comet_half(parent) -> bool:
    """A path from vertex 0 to a hub, with only leaves besides it at the hub."""
    n = len(parent)
    degree = [0] * n
    for v, p in enumerate(parent):
        if p >= 0:
            degree[v] += 1
            degree[p] += 1
    children = [[] for _ in parent]
    for v, p in enumerate(parent):
        if p >= 0:
            children[p].append(v)
    v = 0
    while len(children[v]) == 1:
        v = children[v][0]
    return all(not children[u] for u in children[v])


def halves(size: int, extra: int):
    """Distinct non-comet halves with `size` vertices: (parent, hub)."""
    seen = set()
    for k in range(2, size - extra):
        handle = size - extra - k                  # vertices 0 .. handle-1, hub last
        base = [-1] + list(range(handle - 1)) + [handle - 1] * k
        stack = [base]
        for _ in range(extra):
            stack = [p + [at] for p in stack for at in range(len(p))]
        for parent in stack:
            code = canonical(parent)
            if code in seen or is_comet_half(parent):
                continue
            seen.add(code)
            yield parent, handle - 1


def sweep_order(args):
    n, extra = args
    mp.prec = 8192
    g_n = mpf(BASELINE[str(n)]["gap"])
    best, count, fallback = None, 0, 0
    for parent, hub in halves(n // 2, extra):
        try:
            _, _, gap = mirror_gap(parent, 0, hub, centre_vertex=bool(n % 2))
        except ArithmeticError:
            # The sector shortcut does not apply (lambda_2 symmetric, or the
            # hub is not where the top eigenvector lives): use the generic
            # bisection on the whole tree. Nothing is skipped.
            fallback += 1
            whole = mirror_parent(parent, 0, bool(n % 2))
            _, _, gap = top_two(tree_count(whole), n)
        mp.prec = 8192
        ratio = float(gap / g_n)
        count += 1
        if best is None or ratio < best[0]:
            best = (ratio, parent, hub)
    return n, count, fallback, best


def main(extra: int, n_min: int, n_max: int, workers: int) -> None:
    found = False
    orders = sorted(range(n_min, n_max + 1), key=lambda n: -n)
    with ProcessPoolExecutor(workers) as pool:
        for n, count, fallback, best in pool.map(sweep_order, [(n, extra) for n in orders]):
            ratio, parent, hub = best
            print(f"{n}: {count} mirror trees ({fallback} by generic bisection), best gap / g_n = {ratio:.6g}, "
                  f"hub {hub}, half = {parent}", flush=True)
            if ratio < 1:
                found = True
                print("  BELOW BASELINE", flush=True)
    print("candidates found" if found else f"no mirror tree with {extra} extra vertices per side beats the comets")


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(a[0], a[1], a[2], a[3] if len(a) > 3 else 4)
