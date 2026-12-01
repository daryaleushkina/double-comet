# Double-comet conjecture: exhaustive computer check for small orders

**Conjecture** (Jovović, Koledin, Stanić, *Trees with small spectral gap*, Ars
Mathematica Contemporanea 14 (2018), 197–207). For every n ≥ 2, the minimum of
λ₁ − λ₂ (the two largest adjacency eigenvalues) over trees of order n is
attained by a balanced double comet C(k, ℓ): a path on ℓ vertices with k extra
leaves at each endpoint, 2k + ℓ = n.

**Known.** Computer search for n ≤ 20 (the authors of the conjecture); proof
for n ≥ 200 (Cai, Chen, Zhang, arXiv:2610.02913).

**Here.** Every tree of each order from 21 to 36 has been enumerated and
compared with the best balanced double comet of that order. For every one of
these orders the minimum gap is attained only by a balanced double comet.

## Status

This is search code, not a proof. Eigenvalues are computed in double precision
and, for the smallest gaps, in multiprecision (mpmath) without rigorous error
bounds. The results have not been independently reviewed.

## Results

g_n is the smallest gap among balanced double comets of order n
(`baseline.json`). The number of trees agrees with OEIS A000055 at every order.

| n | trees | 2nd smallest gap / g_n | best non-comet / g_n |
| --- | --- | --- | --- |
| 21 | 2 144 505 | | 2.25 |
| 22 | 5 623 756 | | 2.51 |
| 23 | 14 828 074 | | 2.77 |
| 24 | 39 299 897 | | 2.72 |
| 25 | 104 636 890 | | 2.78 |
| 26 | 279 793 450 | 1.145 | 2.726 |
| 27 | 751 065 460 | 1.024 | 2.781 |
| 28 | 2 023 443 032 | 1.091 | 2.824 |
| 29 | 5 469 566 585 | 1.220 | 2.873 |
| 30 | 14 830 871 802 | 1.364 | 2.824 |
| 31 | 40 330 829 030 | 1.344 | 2.873 |
| 32 | 109 972 410 221 | 1.227 | 2.825 |
| 33 | 300 628 862 480 | 1.120 | 2.873 |
| 34 | 823 779 631 721 | 1.022 | 2.825 |
| 35 | 2 262 366 343 746 | 1.072 | 3.001 |
| 36 | 6 226 306 037 178 | 1.174 | 2.956 |

The second smallest gap always belongs to another balanced double comet
(k ± 1). From n = 23 on, the best tree that is not a double comet has the same
shape at every order: a balanced double comet of order n − 1 with one pendant
vertex attached next to the middle of the path.

Orders 21–30 were run with every tree diagonalised; orders 26–36 with the
pruning described below (26–30 both ways, with identical lists of near-minimal
trees).

Targeted sweeps beyond the exhaustive range found nothing below g_n either:
unbalanced double brooms for n ≤ 199, balanced comets with 1–3 extra vertices
attached anywhere (n ≤ 199, 90, 45), and mirror-symmetric trees whose halves
are comet halves with one extra vertex (n ≤ 199).

## Method

`enumerate_centroid.py` builds every free tree exactly once from its
centroid: a root with a multiset of rooted branches of at most (n − 1)/2
vertices, or, for even n, two rooted trees of n/2 vertices joined at their
roots. The work splits into independent jobs and is resumable.

*Pruning.* For a vertex v of a tree T with branches B_i (the components of
T − v, rooted at the neighbours of v), interlacing gives λ₂(T) ≤ max ρ(B_i).
For any branch B and any unit vector x on it, with x₀ its entry at the root
and q its Rayleigh quotient, the vector (t at v, x on B) shows
λ₁(T) ≥ U(B) = (q + √(q² + 4x₀²))/2. Hence

    gap(T) ≥ max U(B_i) − max ρ(B_i).

Both numbers are tabulated once per rooted tree. A tree whose bound exceeds
5·g_n is counted but not diagonalised (v is the centroid; both centroids when
there are two). Well under 1 % of the trees survive (0.24 % at n = 26, below
0.001 % at n = 36).

*Checks.* The total count is compared with A000055 (computed from the
classical recurrences). `VERIFY=1` disables pruning and asserts that the bound
never exceeds the computed gap (run for n = 8, 13, 16, 19–22). The pruned and
unpruned runs give the same trees below 5·g_n for n = 20–22 and 26–30. The
eight smallest gaps of every order are recomputed with `spectral.py`.

## Files

| File | What it does |
| --- | --- |
| `spectral.py` | Top two eigenvalues by Sturm-count bisection in mpmath |
| `baseline.py` | g_n for n ≤ 199 → `baseline.json` |
| `enumerate_centroid.py` | Exhaustive enumeration: `python3 enumerate_centroid.py N [WORKERS] [PRUNE]` |
| `enumerate_trees.py` | Older sequential enumerator (independent generator, used as a cross-check for n ≤ 26) |
| `brooms.py` | Unbalanced double brooms |
| `near_comet_sweep.py` | Balanced comets plus 1–3 extra vertices |
| `mirror.py`, `mirror_sweep.py`, `symmetric_ends.py` | Mirror-symmetric trees |

Requirements: Python 3.10+, numpy, mpmath, networkx. Example:

    python3 enumerate_centroid.py 26 8 5

On a 14-core laptop n = 30 takes about two minutes and n = 36 about an hour
and a half.
