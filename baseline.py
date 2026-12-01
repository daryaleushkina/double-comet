#!/usr/bin/env python3
"""Minimum spectral gap g_n over balanced double comets C(k, n - 2k).

Writes baseline.json: for every order, the minimising k and the gap as a
decimal string (the gaps do not fit in a float).

Usage: baseline.py [N_MIN N_MAX]   (default 4 199)
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mpmath import mp, nstr

from spectral import broom_gap


def comet_gap(job):
    n, k = job
    # 45 digits are stored, so the gap must be known well beyond that.
    _, _, gap = broom_gap(k, k, n - 2 * k, rel_bits=200)
    mp.prec = 8192
    return n, k, nstr(gap, 45)


def main(n_min: int, n_max: int) -> None:
    jobs = [(n, k) for n in range(n_min, n_max + 1) for k in range((n - 2) // 2 + 1)]
    best: dict[int, tuple] = {}
    with ProcessPoolExecutor(14) as pool:
        for n, k, gap in pool.map(comet_gap, jobs, chunksize=16):
            if n not in best or mp.mpf(gap) < mp.mpf(best[n][1]):
                best[n] = (k, gap)
    mp.prec = 8192
    table = {str(n): {"k": best[n][0], "path": n - 2 * best[n][0], "gap": best[n][1]} for n in sorted(best)}
    target = Path(__file__).with_name("baseline.json")
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(table, indent=1) + "\n")
    tmp.replace(target)                     # atomic: sweeps may be reading it
    for n in sorted(best):
        print(n, best[n][0], n - 2 * best[n][0], nstr(mp.mpf(best[n][1]), 6))


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(*(args or [4, 199]))
