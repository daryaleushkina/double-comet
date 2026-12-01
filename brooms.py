#!/usr/bin/env python3
"""Sweep of unbalanced double brooms against the comet baseline.

For every order n and every a < b, path >= 2 with a + b + path = n, compares
the spectral gap of the double broom with g_n from baseline.json. A double
precision estimate discards brooms whose gap is clearly larger; the rest are
recomputed in high precision.

Usage: brooms.py [N_MIN N_MAX]   (default 21 199)
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from mpmath import mp, mpf, nstr

from spectral import broom_gap, broom_weights

FLOAT_SLACK = 1e-10
BASELINE = json.loads(Path(__file__).with_name("baseline.json").read_text())


def sweep_order(n: int):
    mp.prec = 8192
    g_n = mpf(BASELINE[str(n)]["gap"])
    g_float = float(g_n)
    best = None  # (ratio to g_n as float, a, b, path)
    refined = 0
    below = []
    for a in range(0, (n - 2) // 2 + 1):
        for b in range(a + 1, n - 2 - a + 1):
            path = n - a - b
            off = np.sqrt(np.array(broom_weights(a, b, path), dtype=float))
            top = np.linalg.eigvalsh(np.diag(off, 1) + np.diag(off, -1))
            gap = top[-1] - top[-2]
            if gap - FLOAT_SLACK > g_float:
                ratio = gap / g_float if g_float > 0 else float("inf")
            else:
                refined += 1
                _, _, exact = broom_gap(a, b, path)
                mp.prec = 8192
                ratio = float(exact / g_n)
                if exact < g_n:
                    below.append((a, b, path, nstr(exact, 30)))
            if best is None or ratio < best[0]:
                best = (ratio, a, b, path)
    return n, best, refined, below


def main(n_min: int, n_max: int) -> None:
    found = False
    with ProcessPoolExecutor(14) as pool:
        for n, best, refined, below in pool.map(sweep_order, range(n_max, n_min - 1, -1)):
            print(n, "closest broom (a, b, path) =", best[1:], "gap / g_n = %.6g" % best[0], "refined:", refined, flush=True)
            for item in below:
                found = True
                print("  BELOW BASELINE:", item, flush=True)
    print("counterexample candidates found" if found else "no double broom beats the balanced comets")


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(*(args or [21, 199]))
