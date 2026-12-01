#!/usr/bin/env python3
"""Symmetric trees E - path - E against the comet baseline.

A tiny gap needs two ends with the same local spectral radius, so the natural
competitors of a balanced double comet are mirror-symmetric trees whose ends
are not stars. For every rooted tree E with at most MAX_END vertices, the root
of a copy of E is identified with each endpoint of a path; the order is
2 (|E| - 1) + path. Reports, per order, the best non-comet and its gap / g_n.

Usage: symmetric_ends.py MAX_END N [N ...]
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mpmath import mp, mpf
from networkx.generators.nonisomorphic_trees import _next_rooted_tree

from spectral import top_two, tree_count

BASELINE = json.loads(Path(__file__).with_name("baseline.json").read_text())


def rooted_trees(size: int):
    layout = list(range(size))
    while layout is not None:
        yield tuple(layout)
        layout = _next_rooted_tree(layout)


def is_comet_end(end) -> bool:
    """A path from the root followed by a star (possibly with no leaves, or no
    path): E - path - E is then itself a balanced double comet."""
    stem = 0
    while stem + 1 < len(end) and end[stem + 1] == stem + 1:
        stem += 1
    return all(level == stem for level in end[stem + 1:])


def build(end, path: int) -> list[int]:
    """Parent array: path vertices 0..path-1, then a copy of E (without its
    root) hanging from vertex 0 and another from vertex path-1."""
    parent = [-1] + list(range(path - 1))
    for root in (0, path - 1):
        last = {0: root}
        for level in end[1:]:
            parent.append(last[level - 1])
            last[level] = len(parent) - 1
    return parent


def job(args):
    n, end = args
    path = n - 2 * (len(end) - 1)
    parent = build(end, path)
    _, _, gap = top_two(tree_count(parent), n)
    mp.prec = 8192
    return n, end, float(gap / mpf(BASELINE[str(n)]["gap"]))


def main(max_end: int, orders: list[int]) -> None:
    ends = [e for s in range(2, max_end + 1) for e in rooted_trees(s) if not is_comet_end(e)]
    jobs = [(n, e) for n in orders for e in ends if n - 2 * (len(e) - 1) >= 2]
    best: dict[int, list] = {n: [] for n in orders}
    with ProcessPoolExecutor(14) as pool:
        for n, end, ratio in pool.map(job, jobs, chunksize=8):
            best[n] = sorted(best[n] + [(ratio, end)])[:3]
    for n in orders:
        print(n, "  ".join(f"{ratio:.6g} E={''.join(map(str, end))}" for ratio, end in best[n]), flush=True)
        if best[n] and best[n][0][0] < 1:
            print("  BELOW BASELINE")


if __name__ == "__main__":
    main(int(sys.argv[1]), [int(a) for a in sys.argv[2:]])
