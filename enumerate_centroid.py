#!/usr/bin/env python3
"""Exhaustive check of one order, parallel: every tree of order n against g_n.

enumerate_trees.py generates trees one after another in a single process and
tops out near n = 26. Here the free trees are built from their centroids, so
the work splits into independent jobs:

  * one centroid: a root whose branches are rooted trees with at most
    (n - 1) / 2 vertices each, as a multiset;
  * two centroids (n even): an unordered pair of rooted trees with n / 2
    vertices, joined at their roots.

Every free tree arises exactly once. The total is checked against the known
number of trees of order n (OEIS A000055), so a generator bug cannot pass
silently.

Eigenvalues are computed in double precision, where a gap carries an absolute
error of about 1e-14. That is a screen, not the verdict: the smallest gaps are
recomputed in high precision (spectral.py). The script refuses orders where
g_n < 1e-9, where the screen itself would no longer be trustworthy. A tree is bipartite, so its positive eigenvalues are the singular
values of the biadjacency matrix B; the script takes the rows of the smaller
colour class and diagonalises B B^T, of order at most n / 2, which is about
three times faster than the full adjacency matrix. FULL=1 in the environment
switches to the full matrix, as a cross-check. Progress is saved per
branch-size partition in runs/, and an interrupted run resumes from there.

Pruning (PRUNE > 0). Almost every tree loses to the comets by orders of
magnitude, and a cheap bound shows it without any eigenvalue computation. Let
v be a vertex of T and B_1, ..., B_m the components of T - v, each rooted at
the neighbour of v. By interlacing, lambda_2(T) <= max_i rho(B_i). For any
branch B with a unit vector x on it, the vector (t at v, x on B) has Rayleigh
quotient (q + 2 t x_root) / (1 + t^2) with q = x^T A_B x, so lambda_1(T) is at
least U(B) = (q + sqrt(q^2 + 4 x_root^2)) / 2. Hence

    gap(T) >= max_i U(B_i) - max_i rho(B_i).

With x the computed Perron vector of B, both numbers are tabulated once per
rooted tree. A tree whose bound exceeds PRUNE * g_n is counted but not
diagonalised. v is the centroid; in the two-centroid case both centroids are
tried. The count of trees is still checked against A000055. VERIFY=1 computes
every tree and asserts that the bound never exceeds the computed gap.

Usage: enumerate_centroid.py N [WORKERS] [PRUNE]
"""

import os

for _var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_var] = "1"

import heapq
import json
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from itertools import chain, combinations_with_replacement, islice, product
from math import comb
from pathlib import Path

import numpy as np
from networkx.generators.nonisomorphic_trees import _next_rooted_tree

HERE = Path(__file__).parent


def tree_counts(limit: int):
    """Numbers of rooted (A000081) and free (A000055) trees of orders 1..limit:
    the classical recurrence for rooted trees and Otter's formula."""
    r = [0, 1]
    for n in range(1, limit):
        total = 0
        for k in range(1, n + 1):
            total += sum(d * r[d] for d in range(1, k + 1) if k % d == 0) * r[n - k + 1]
        r.append(total // n)
    free = []
    for n in range(1, limit + 1):
        pairs = sum(r[i] * r[n - i] for i in range(1, n))
        if n % 2 == 0:
            pairs -= r[n // 2]
        free.append(r[n] - pairs // 2)
    return r[1:], free


ROOTED, FREE = tree_counts(40)
# Published values, as a check of the recurrences.
if ROOTED[:18] != [1, 1, 2, 4, 9, 20, 48, 115, 286, 719, 1842, 4766, 12486, 32973, 87811, 235381,
                   634847, 1721159] or FREE[19:36] != [
        823065, 2144505, 5623756, 14828074, 39299897, 104636890, 279793450, 751065460,
        2023443032, 5469566585, 14830871802, 40330829030, 109972410221, 300628862480,
        823779631721, 2262366343746, 6226306037178]:
    raise AssertionError("tree-count recurrences disagree with the published values")
BATCH = 8192
JOB_TREES = 400_000
JOB_TREES_PRUNED = 4_000_000
KEEP = 8
CHUNK = 1 << 21      # trees whose bound is evaluated in one array operation
TAIL_CAP = 1 << 22   # largest table of combined smaller branch groups

FULL = os.environ.get("FULL") == "1"
VERIFY = os.environ.get("VERIFY") == "1"

_blocks: dict[int, np.ndarray] = {}
_parity: dict[int, np.ndarray] = {}
_levels: dict[int, list] = {}
_rho: dict[int, np.ndarray] = {}     # spectral radius of every rooted tree
_upper: dict[int, np.ndarray] = {}   # U(B), see the module docstring
_child: dict[int, tuple] = {}        # the same two maxima over the root's child subtrees
_tables: dict[tuple, tuple] = {}
_tail: list = [None, None]


def rooted_level_sequences(size: int) -> list:
    out, layout = [], list(range(size))
    while layout is not None:
        out.append(tuple(layout))
        layout = _next_rooted_tree(layout)
    if len(out) != ROOTED[size - 1]:
        raise AssertionError(f"{len(out)} rooted trees of size {size}, expected {ROOTED[size - 1]}")
    return out


def load_blocks(max_size: int) -> None:
    """Adjacency blocks of all rooted trees up to max_size, root at index 0."""
    for size in range(1, max_size + 1):
        if size in _blocks:
            continue
        seqs = rooted_level_sequences(size)
        block = np.zeros((len(seqs), size, size), dtype=np.int8)
        for t, seq in enumerate(seqs):
            last = {}
            for v, level in enumerate(seq):
                last[level] = v
                if level:
                    p = last[level - 1]
                    block[t, v, p] = block[t, p, v] = 1
        _blocks[size] = block
        _parity[size] = np.array(seqs, dtype=np.int8) % 2
        _levels[size] = seqs
        _rho[size], _upper[size] = branch_stats(block)


def branch_stats(block: np.ndarray):
    """(rho, U) for a stack of rooted-tree adjacency matrices, root at index 0."""
    rho, upper = np.empty(len(block)), np.empty(len(block))
    for start in range(0, len(block), 1 << 15):
        a = block[start:start + (1 << 15)].astype(np.float64)
        values, vectors = np.linalg.eigh(a)
        x = vectors[:, :, -1]
        x /= np.linalg.norm(x, axis=1)[:, None]
        q = np.einsum("bi,bij,bj->b", x, a, x)
        rho[start:start + len(a)] = values[:, -1]
        upper[start:start + len(a)] = (q + np.sqrt(q * q + 4.0 * x[:, 0] ** 2)) / 2.0
    return rho, upper


def load_children(size: int) -> None:
    """For every rooted tree of this size: max rho and max U over the subtrees
    hanging from the root (0 when there are none)."""
    if size in _child:
        return
    load_blocks(size)
    index = {s: {seq: i for i, seq in enumerate(_levels[s])} for s in range(1, size)}
    child_rho, child_upper = np.zeros(ROOTED[size - 1]), np.zeros(ROOTED[size - 1])
    for t, seq in enumerate(_levels[size]):
        starts = [v for v, level in enumerate(seq) if level == 1] + [size]
        for a, b in zip(starts, starts[1:]):
            sub = tuple(level - 1 for level in seq[a:b])
            i = index[b - a].get(sub)
            if i is None:  # not in the generator's canonical form: compute directly
                r, u = branch_stats(_blocks[size][t:t + 1, a:b, a:b])
                r, u = r[0], u[0]
            else:
                r, u = _rho[b - a][i], _upper[b - a][i]
            child_rho[t] = max(child_rho[t], r)
            child_upper[t] = max(child_upper[t], u)
    _child[size] = (child_rho, child_upper)


def partitions(total: int, largest: int):
    """Partitions of `total` into parts <= largest, as ((size, multiplicity), ...)
    with sizes decreasing."""
    if total == 0:
        yield ()
        return
    for size in range(min(total, largest), 0, -1):
        for mult in range(total // size, 0, -1):
            for rest in partitions(total - size * mult, size - 1):
                yield ((size, mult),) + rest


def multisets(count: int, mult: int) -> int:
    return comb(count + mult - 1, mult)


def single_centroid_jobs(n: int, job_trees: int = JOB_TREES):
    """(key, groups, lo, hi, trees): the first group's smallest tree index runs
    over [lo, hi)."""
    for groups in partitions(n - 1, (n - 1) // 2):
        (size0, mult0), others = groups[0], groups[1:]
        count0 = ROOTED[size0 - 1]
        other_total = 1
        for size, mult in others:
            other_total *= multisets(ROOTED[size - 1], mult)
        key = "c:" + ",".join(f"{s}^{m}" for s, m in groups)
        lo, acc = 0, 0
        for first in range(count0):
            # multisets of size mult0 with smallest element `first`
            acc += multisets(count0 - first, mult0 - 1) * other_total
            if acc >= job_trees or first == count0 - 1:
                yield key, groups, lo, first + 1, acc
                lo, acc = first + 1, 0


def bicentroid_jobs(n: int, job_trees: int = JOB_TREES):
    if n % 2:
        return
    count = ROOTED[n // 2 - 1]
    lo, acc = 0, 0
    for first in range(count):
        acc += count - first
        if acc >= job_trees or first == count - 1:
            yield "b", ((n // 2, 2),), lo, first + 1, acc
            lo, acc = first + 1, 0


def index_rows(groups, lo: int, hi: int):
    """Flat tuples of rooted-tree indices, one per branch, for every multiset
    choice whose first group's smallest index lies in [lo, hi)."""
    (size0, mult0), others = groups[0], groups[1:]
    count0 = ROOTED[size0 - 1]
    other_iters = [(ROOTED[size - 1], mult) for size, mult in others]
    for first in range(lo, hi):
        # combinations_with_replacement copies its pool, so skip it when
        # there is nothing to choose
        for rest in (combinations_with_replacement(range(first, count0), mult0 - 1) if mult0 > 1 else ((),)):
            head = (first,) + rest
            if not other_iters:
                yield head
                continue
            for tail in product(*(combinations_with_replacement(range(c), m) for c, m in other_iters)):
                yield head + tuple(chain.from_iterable(tail))


def gaps_full(mats: np.ndarray, n: int) -> np.ndarray:
    eig = np.linalg.eigvalsh(mats[:, :n, :])
    return eig[:, -1] - eig[:, -2]


def gaps_bipartite(mats: np.ndarray, colour: np.ndarray, n: int) -> np.ndarray:
    """mats has shape (batch, n + 1, n) with a zero last row; colour is the
    proper 2-colouring of every tree."""
    ones = colour.sum(axis=1, dtype=np.int64)
    small_is_one = ones * 2 <= n
    in_small = colour == small_is_one[:, None].astype(np.int8)
    order = np.argsort(~in_small, axis=1, kind="stable")  # the small class first
    half = n // 2
    rows = order[:, :half]
    rows[np.arange(half)[None, :] >= np.where(small_is_one, ones, n - ones)[:, None]] = n  # zero row
    b = mats[np.arange(len(mats))[:, None], rows]
    squares = np.linalg.eigvalsh(b @ b.transpose(0, 2, 1))
    top = np.sqrt(np.maximum(squares[:, -2:], 0.0))
    return top[:, 1] - top[:, 0]


def bound_rows(key: str, groups, idx: np.ndarray) -> np.ndarray:
    """The lower bound on the gap for explicit rows of branch indices."""
    if key == "b":
        size = groups[0][0]
        rho, upper = _rho[size], _upper[size]
        child_rho, child_upper = _child[size]
        i, j = idx[:, 0], idx[:, 1]
        return np.maximum(
            np.maximum(child_upper[i], upper[j]) - np.maximum(child_rho[i], rho[j]),
            np.maximum(child_upper[j], upper[i]) - np.maximum(child_rho[j], rho[i]))
    mu = np.zeros(len(idx))
    up = np.zeros(len(idx))
    col = 0
    for size, mult in groups:
        part = idx[:, col:col + mult]
        col += mult
        np.maximum(mu, _rho[size][part].max(axis=1), out=mu)
        np.maximum(up, _upper[size][part].max(axis=1), out=up)
    return up - mu


def group_table(size: int, mult: int):
    """All multisets of `mult` rooted trees of one size, with their max rho and max U."""
    if (size, mult) not in _tables:
        count = ROOTED[size - 1]
        rows = np.fromiter(chain.from_iterable(combinations_with_replacement(range(count), mult)),
                           dtype=np.int64).reshape(-1, mult)
        if len(rows) != multisets(count, mult):
            raise AssertionError(f"group {size}^{mult}: {len(rows)} multisets")
        _tables[(size, mult)] = (rows, _rho[size][rows].max(axis=1), _upper[size][rows].max(axis=1))
    return _tables[(size, mult)]


def tail_table(others):
    """Every combination of the smaller branch groups: (tables, shape, max rho,
    max U), flattened in C order. None when it would be too large."""
    if _tail[0] != others:
        tables = [group_table(size, mult) for size, mult in others]
        shape = tuple(len(t[0]) for t in tables)
        mu, up = np.zeros(1), np.zeros(1)
        if int(np.prod(shape, dtype=np.int64)) > TAIL_CAP:
            _tail[:] = [others, None]
        else:
            for _, t_mu, t_up in tables:
                mu = np.maximum.outer(mu, t_mu).ravel()
                up = np.maximum.outer(up, t_up).ravel()
            _tail[:] = [others, (tables, shape, mu, up)]
    return _tail[1]


def candidates(key: str, groups, lo: int, hi: int, tau):
    """Yields (rows of branch indices to diagonalise, number of trees they stand
    for). Without pruning every tree is a candidate."""
    width = sum(mult for _, mult in groups)
    tail = None
    if tau is not None and key != "b":
        tail = tail_table(groups[1:])
    if tau is None or (key != "b" and tail is None):
        rows = index_rows(groups, lo, hi)
        while True:
            flat = np.fromiter(chain.from_iterable(islice(rows, BATCH)), dtype=np.int64)
            if not flat.size:
                return
            idx = flat.reshape(-1, width)
            seen = len(idx)
            if tau is not None:
                idx = idx[bound_rows(key, groups, idx) <= tau]
            yield idx, seen
    elif key == "b":
        size = groups[0][0]
        rho, upper = _rho[size], _upper[size]
        child_rho, child_upper = _child[size]
        for i in range(lo, hi):
            bound = np.maximum(
                np.maximum(child_upper[i], upper[i:]) - np.maximum(child_rho[i], rho[i:]),
                np.maximum(child_upper[i:], upper[i]) - np.maximum(child_rho[i:], rho[i]))
            j = np.nonzero(bound <= tau)[0] + i
            yield np.column_stack((np.full(len(j), i, dtype=np.int64), j)), len(bound)
    else:
        size0, mult0 = groups[0]
        count0 = ROOTED[size0 - 1]
        tables, shape, tail_mu, tail_up = tail
        if mult0 == 1:
            rows0 = np.arange(lo, hi, dtype=np.int64).reshape(-1, 1)
        elif mult0 == 2:
            seconds = [np.arange(first, count0, dtype=np.int64) for first in range(lo, hi)]
            rows0 = np.column_stack((np.repeat(np.arange(lo, hi, dtype=np.int64), [len(x) for x in seconds]),
                                     np.concatenate(seconds)))
        else:
            rows0 = np.fromiter(
                chain.from_iterable((first,) + rest for first in range(lo, hi)
                                    for rest in combinations_with_replacement(range(first, count0), mult0 - 1)),
                dtype=np.int64).reshape(-1, mult0)
        mu0 = _rho[size0][rows0].max(axis=1)
        up0 = _upper[size0][rows0].max(axis=1)
        step = max(1, CHUNK // len(tail_mu))
        for start in range(0, len(rows0), step):
            stop = start + step
            bound = (np.maximum(up0[start:stop, None], tail_up[None, :])
                     - np.maximum(mu0[start:stop, None], tail_mu[None, :]))
            head, rest = np.nonzero(bound <= tau)
            parts = [rows0[start + head]]
            if shape:
                for (rows, _, _), pick in zip(tables, np.unravel_index(rest, shape)):
                    parts.append(rows[pick])
            yield np.hstack(parts), bound.size


def run_job(job):
    key, groups, lo, hi, expected, n, tau = job
    sizes = [size for size, mult in groups for _ in range(mult)]
    load_blocks(max(sizes))
    bicentroid = key == "b"
    if bicentroid and (tau is not None or VERIFY):
        load_children(sizes[0])
    offsets, at = [], 0 if bicentroid else 1
    for size in sizes:
        offsets.append(at)
        at += size
    total, computed, best = 0, 0, []
    for found, seen in candidates(key, groups, lo, hi, tau):
        total += seen
        computed += len(found)
        for start in range(0, len(found), BATCH):
            idx = found[start:start + BATCH]
            mats = np.zeros((len(idx), n + 1, n))
            colour = np.zeros((len(idx), n), dtype=np.int8)
            for j, (size, off) in enumerate(zip(sizes, offsets)):
                mats[:, off:off + size, off:off + size] = _blocks[size][idx[:, j]]
                # Branch roots sit next to the centroid (colour 0); in the
                # two-centroid case the second tree hangs from the first root.
                flip = 0 if (bicentroid and j == 0) else 1
                colour[:, off:off + size] = _parity[size][idx[:, j]] ^ flip
                if not bicentroid:
                    mats[:, 0, off] = mats[:, off, 0] = 1.0
            if bicentroid:
                a, b = offsets
                mats[:, a, b] = mats[:, b, a] = 1.0
            gap = gaps_full(mats, n) if FULL else gaps_bipartite(mats, colour, n)
            if VERIFY:
                bound = bound_rows(key, groups, idx)
                worst = int(np.argmax(bound - gap))
                if bound[worst] > gap[worst] * (1 + 1e-9) + 1e-11:
                    raise AssertionError(f"bound {bound[worst]} above gap {gap[worst]}: {key} {idx[worst]}")
            take = np.argpartition(gap, min(KEEP, len(gap) - 1))[:KEEP]
            best = heapq.nsmallest(
                KEEP, best + [(float(gap[i]), key, tuple(int(x) for x in idx[i])) for i in take])
    if total != expected:
        raise AssertionError(f"job {key} [{lo}, {hi}): {total} trees, expected {expected}")
    return key, total, computed, best


def describe(n: int, key: str, idx) -> str:
    """Level sequence of the whole tree (root = a centroid)."""
    sizes = [int(s) for part in key[2:].split(",") for s in [part.split("^")[0]] * int(part.split("^")[1])] \
        if key != "b" else [n // 2, n // 2]
    load_blocks(max(sizes))
    if key == "b":
        first, second = (_levels[n // 2][i] for i in idx)
        seq = list(first) + [level + 1 for level in second]
    else:
        seq = [0]
        for size, i in zip(sizes, idx):
            seq += [level + 1 for level in _levels[size][i]]
    return ".".join(map(str, seq))


def exact_gap(levels: str):
    """The gap of a tree given by its level sequence, in high precision."""
    from spectral import top_two, tree_count
    seq = [int(x) for x in levels.split(".")]
    parent, last = [], {}
    for v, level in enumerate(seq):
        parent.append(last[level - 1] if level else -1)
        last[level] = v
    return top_two(tree_count(parent), len(seq))[2]


def main(n: int, workers: int, prune: float) -> None:
    g_n = float(json.loads((HERE / "baseline.json").read_text())[str(n)]["gap"])
    if g_n < 1e-9:
        sys.exit(f"g_{n} = {g_n:.3g} is too small for double precision")
    tau = prune * g_n * (1 + 1e-6) if prune else None
    job_trees = JOB_TREES_PRUNED if prune else JOB_TREES
    suffix = f"_prune{prune:g}" if prune else ""
    state_path = HERE / "runs" / f"exhaustive_{n}{suffix}.json"
    state_path.parent.mkdir(exist_ok=True)
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    jobs = [j for j in chain(single_centroid_jobs(n, job_trees), bicentroid_jobs(n, job_trees))
            if j[0] not in state]
    remaining: dict[str, int] = {}
    for job in jobs:
        remaining[job[0]] = remaining.get(job[0], 0) + 1
    partial: dict[str, list] = {}
    planned = sum(j[4] for j in jobs) + sum(v["count"] for v in state.values())
    if planned != FREE[n - 1]:
        raise AssertionError(f"jobs cover {planned} trees, but there are {FREE[n - 1]} trees of order {n}")
    print(f"n = {n}: {FREE[n - 1]} trees, {len(jobs)} jobs to run, {len(state)} partitions already done", flush=True)
    started = last_save = last_report = time.time()
    done_trees = 0
    todo_trees = sum(j[4] for j in jobs)

    def save():
        tmp = state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state))
        tmp.replace(state_path)

    with ProcessPoolExecutor(workers) as pool:
        source = iter(jobs)
        pending = set()
        while True:
            # Jobs differ a lot in length: take results as they come, so that
            # one long job does not leave the other workers idle.
            while len(pending) < 4 * workers and (job := next(source, None)) is not None:
                pending.add(pool.submit(run_job, job + (n, tau)))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                key, total, computed, best = future.result()
                done_trees += total
                entry = partial.setdefault(key, [0, 0, []])
                entry[0] += total
                entry[1] += computed
                entry[2] = heapq.nsmallest(KEEP, entry[2] + best)
                remaining[key] -= 1
                if not remaining[key]:
                    state[key] = {"count": entry[0], "computed": entry[1], "best": entry[2]}
                    del partial[key]
            now = time.time()
            if now - last_save > 60:
                save()
                last_save = now
            if now - last_report > 600:
                rate = done_trees / (now - started)
                print(f"  {done_trees / todo_trees:.1%} done, {rate / 1e6:.2f} M trees/s, "
                      f"about {(todo_trees - done_trees) / rate / 60:.0f} min left", flush=True)
                last_report = now
    save()

    total = sum(v["count"] for v in state.values())
    if total != FREE[n - 1]:
        raise AssertionError(f"enumerated {total} trees, expected {FREE[n - 1]}")
    computed = sum(v.get("computed", v["count"]) for v in state.values())
    best = heapq.nsmallest(KEEP, [tuple(b) for v in state.values() for b in v["best"]])
    print(f"n = {n}: {total} trees (matches A000055), g_n (comets) = {g_n:.12g}, "
          f"{(time.time() - started) / 60:.1f} min")
    if prune:
        print(f"  {computed} trees diagonalised; the other {total - computed} have gap > {prune:g} g_n "
              f"by the interlacing bound")
    ratios = []
    for gap, key, idx in best:
        levels = describe(n, key, idx)
        exact = exact_gap(levels)
        ratios.append(float(exact / g_n))
        print(f"  gap = {gap:.12g}  exact = {float(exact):.12g}  ratio = {ratios[-1]:.6f}  levels = {levels}")
    ratios.sort()
    verdict = abs(ratios[0] - 1) < 1e-9 and ratios[1] > 1 + 1e-6
    if prune and len(ratios) > 1 and ratios[1] > prune:
        print(f"  note: listed trees with ratio above {prune:g} are not necessarily the next smallest")
    print("  conjecture holds at this order: the unique minimum is the comet value" if verdict
          else "  LOOK AT THIS: the minimum is not a unique tree at the comet value")


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 14,
         float(sys.argv[3]) if len(sys.argv) > 3 else 0.0)
