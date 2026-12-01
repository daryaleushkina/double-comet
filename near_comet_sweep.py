#!/usr/bin/env python3
"""Asymmetric neighbours of the comets: a balanced double comet plus EXTRA
vertices hung anywhere (no mirror symmetry imposed).

For order n the base trees are the comets C(k, n - EXTRA - 2k) with k within
SPREAD of the k that is optimal at order n. Every way of attaching EXTRA new
vertices (each to any vertex already present) is tried; results that are again
balanced double comets are skipped.

Double precision decides whenever it can: directly when g_n > 1e-9, and as a
filter otherwise (a float gap above 1e-7 is at least 100 g_n). The rest goes
through the high-precision bisection of spectral.py.

Usage: near_comet_sweep.py EXTRA N_MIN N_MAX [WORKERS]
"""

import os

for _var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from mpmath import mp, mpf

from spectral import top_two, tree_count

BASELINE = json.loads(Path(__file__).with_name("baseline.json").read_text())
SPREAD = 2


def comet(k: int, path: int) -> list[int]:
    """Parent array: path 0..path-1, k leaves at each end."""
    return [-1] + list(range(path - 1)) + [0] * k + [path - 1] * k


def canonical(parent) -> str:
    """Canonical form of a free tree: AHU code rooted at its centre, the
    smaller of the two codes when the centre is an edge. Equal codes mean
    isomorphic trees, so nothing distinct is dropped."""
    n = len(parent)
    adj = [[] for _ in range(n)]
    for v, p in enumerate(parent):
        if p >= 0:
            adj[v].append(p)
            adj[p].append(v)
    degree = [len(a) for a in adj]
    layer = [v for v in range(n) if degree[v] <= 1]
    left = n
    while left > 2:
        left -= len(layer)
        nxt = []
        for v in layer:
            for u in adj[v]:
                degree[u] -= 1
                if degree[u] == 1:
                    nxt.append(u)
        layer = nxt

    def code(root: int) -> str:
        order, up = [root], {root: -1}
        for v in order:
            for u in adj[v]:
                if u not in up:
                    up[u] = v
                    order.append(u)
        codes = {}
        for v in reversed(order):
            codes[v] = "(" + "".join(sorted(codes[u] for u in adj[v] if up.get(u) == v)) + ")"
        return codes[root]

    return min(code(c) for c in layer)


def is_balanced_comet(parent) -> bool:
    n = len(parent)
    deg = [0] * n
    adj = [[] for _ in range(n)]
    for v, p in enumerate(parent):
        if p >= 0:
            deg[v] += 1
            deg[p] += 1
            adj[v].append(p)
            adj[p].append(v)
    hubs = [v for v in range(n) if deg[v] >= 3]
    if len(hubs) != 2:
        return False
    leaves = [sum(1 for u in adj[h] if deg[u] == 1) for h in hubs]
    # every non-leaf neighbour of a hub lies on the path to the other hub
    return leaves[0] == leaves[1] and all(deg[h] - leaves[i] == 1 for i, h in enumerate(hubs))


def float_gap(parent) -> float:
    n = len(parent)
    a = np.zeros((n, n))
    for v, p in enumerate(parent):
        if p >= 0:
            a[v, p] = a[p, v] = 1.0
    eig = np.linalg.eigvalsh(a)
    return float(eig[-1] - eig[-2])


def sweep_order(args):
    n, extra = args
    mp.prec = 8192
    g_n = mpf(BASELINE[str(n)]["gap"])
    g_float = float(g_n)
    k_opt = BASELINE[str(n)]["k"]
    seen, best, count, refined = set(), None, 0, 0
    for k in range(max(1, k_opt - SPREAD), k_opt + SPREAD + 1):
        path = n - extra - 2 * k
        if path < 2:
            continue
        stack = [comet(k, path)]
        for _ in range(extra):
            stack = [p + [at] for p in stack for at in range(len(p))]
        for parent in stack:
            sig = canonical(parent)
            if sig in seen or is_balanced_comet(parent):
                continue
            seen.add(sig)
            count += 1
            gap = float_gap(parent)
            if g_float > 1e-9:
                ratio = gap / g_float
            elif gap > 1e-7:
                ratio = gap / g_float
            else:
                refined += 1
                _, _, exact = top_two(tree_count(parent), n)
                mp.prec = 8192
                ratio = float(exact / g_n)
            if best is None or ratio < best[0]:
                best = (ratio, parent)
    return n, count, refined, best


def main(extra: int, n_min: int, n_max: int, workers: int) -> None:
    found = False
    with ProcessPoolExecutor(workers) as pool:
        for n, count, refined, best in pool.map(sweep_order, [(n, extra) for n in range(n_min, n_max + 1)]):
            print(f"{n}: {count} trees, {refined} in high precision, best gap / g_n = {best[0]:.6g}, tree = {best[1]}", flush=True)
            if best[0] < 1:
                found = True
                print("  BELOW BASELINE", flush=True)
    print("candidates found" if found else f"no comet with {extra} extra vertices beats the balanced comets")


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(a[0], a[1], a[2], a[3] if len(a) > 3 else 4)
