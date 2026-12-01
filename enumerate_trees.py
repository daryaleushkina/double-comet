#!/usr/bin/env python3
"""Exhaustive check of small orders: every tree of order n against g_n.

Trees are generated as level sequences (Wright, Richmond, Odlyzko, McKay,
via networkx) and their top two eigenvalues computed in double precision in
batches. This is valid only while g_n is far above rounding error, so the
script refuses orders where g_n < 1e-7. Prints the trees with the smallest
gaps, as level sequences.

Usage: enumerate_trees.py N [KEEP]
"""

import heapq
from collections import deque
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from networkx.generators.nonisomorphic_trees import _next_rooted_tree, _next_tree, _split_tree

BATCH = 20000


def level_sequences(n: int):
    """Level sequences of all free trees of order n (networkx's generator
    without building graph objects)."""
    layout = list(range(n // 2 + 1)) + list(range(1, (n + 1) // 2))
    while layout is not None:
        layout = _next_tree(layout)
        if layout is not None:
            yield tuple(layout)
            layout = _next_rooted_tree(layout)


def batches(n: int):
    batch = []
    for seq in level_sequences(n):
        batch.append(seq)
        if len(batch) == BATCH:
            yield batch
            batch = []
    if batch:
        yield batch


def gaps(batch):
    n = len(batch[0])
    mats = np.zeros((len(batch), n, n))
    for i, seq in enumerate(batch):
        last = {}
        for v, level in enumerate(seq):
            last[level] = v
            if level:
                p = last[level - 1]
                mats[i, v, p] = mats[i, p, v] = 1.0
    eig = np.linalg.eigvalsh(mats)
    gap = eig[:, -1] - eig[:, -2]
    order = np.argsort(gap)[:50]
    return len(batch), [(float(gap[i]), batch[i]) for i in order]


def main(n: int, keep: int) -> None:
    g_n = float(json.loads(Path(__file__).with_name("baseline.json").read_text())[str(n)]["gap"])
    if g_n < 1e-7:
        sys.exit(f"g_{n} = {g_n:.3g} is too small for double precision")
    total, best = 0, []
    with ProcessPoolExecutor(13) as pool:
        pending = deque()
        source = batches(n)
        while True:
            # Bounded look-ahead: orders above 22 have too many trees to queue at once.
            while len(pending) < 52 and (batch := next(source, None)) is not None:
                pending.append(pool.submit(gaps, batch))
            if not pending:
                break
            count, smallest = pending.popleft().result()
            total += count
            best = heapq.nsmallest(keep, best + smallest)
    print(f"n = {n}: {total} trees, g_n (comets) = {g_n:.12g}")
    for gap, seq in best:
        degrees = sorted((sum(1 for i in range(n) if _deg(seq, i) == d), d) for d in set(_deg(seq, i) for i in range(n)))
        print(f"  gap = {gap:.12g}  ratio = {gap / g_n:.6f}  degrees(count, deg) = {degrees}  levels = {''.join(format(x, 'x') for x in seq)}")


def _deg(seq, v):
    """Degree of vertex v of the tree with level sequence seq."""
    children = 0
    for u in range(v + 1, len(seq)):
        if seq[u] <= seq[v]:
            break
        if seq[u] == seq[v] + 1:
            children += 1
    return children + (1 if seq[v] else 0)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 8)
