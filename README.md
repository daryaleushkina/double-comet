# Double-comet conjecture: exhaustive computer check for small orders

**Conjecture** (Jovović, Koledin, Stanić, *Trees with small spectral gap*, Ars
Mathematica Contemporanea 14 (2018), 197–207). For every n ≥ 2, the minimum of
λ₁ − λ₂ (the two largest adjacency eigenvalues) over trees of order n is
attained by a balanced double comet C(k, ℓ): a path on ℓ vertices with k extra
leaves at each endpoint, 2k + ℓ = n.

**Known.** Computer search for n ≤ 20 (the authors of the conjecture); proof
for n ≥ 200 (Cai, Chen, Zhang, arXiv:2610.02913).

**Here.** Exhaustive search over all trees of orders 21-37, each compared
with the best balanced double comet of the same order. In all these orders the
smallest gap is achieved only by balanced double comets.

## Status

These are computational results without rigorous guarantees. This is search
code, not a proof: eigenvalues are computed in double precision, and for the
smallest gaps in multiprecision (mpmath), without bounds on the numerical
error. Nobody has reviewed the results independently yet.

## Results

The data for balanced double comets is in `baseline.json`; the smallest gap
among them at order n is denoted by g_n. The total number of trees of each
order is consistent with OEIS A000055.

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
| 37 | 17 169 677 490 714 | 1.286 | 3.001 |

The second best tree is always a balanced double comet as well (k ± 1). From
order 23 on, the best tree that is not a double comet is always of the same
form: a balanced double comet of order n − 1 with an extra pendant vertex
attached next to the middle of the path.

For orders 21-30 all trees were diagonalised; for orders 26-37 the code was
run with pruning (for orders 26-30 both ways, and they give exactly the same
list of near-minimal trees).

In a targeted search over special families of trees I did not find anything
better than balanced double comets either:

- unbalanced double brooms (up to order 199);
- balanced comets with 1-3 extra vertices attached in arbitrary places (up to
  order 199, 90, 45);
- trees with mirror symmetry such that both halves are halves of comets with
  one extra vertex (up to order 199).

## Method

The code for exhaustive search, `enumerate_centroid.py`, enumerates trees
(each exactly once) by first choosing the centroid of the tree and then
choosing a multiset of rooted branches attached to it. All branches have at
most (n − 1)/2 vertices. For even orders there is also the case when the
centroid consists of two vertices, and then two rooted trees with n/2 vertices
are joined at their roots. The code splits the task into independent subtasks
and supports resuming.

*Pruning.* The following simple observation allows to avoid computing the
adjacency eigenvalues for most of the trees. Let T be a tree and v a vertex in
it, and let B_i be the branches at v (in other words, the connected components
of T − v, considered as rooted trees with roots in the neighbours of v). By
interlacing, λ₂(T) ≤ max ρ(B_i). On the other hand, take any branch B and any
unit vector x on B, with x₀ its entry at the root and q its Rayleigh quotient
in B. The vector equal to t at v and to x on B has Rayleigh quotient
(q + 2t·x₀)/(1 + t²) in T, and the maximum over t gives

    λ₁(T) ≥ U(B) = (q + √(q² + 4x₀²))/2.

Therefore

    gap(T) = λ₁(T) − λ₂(T) ≥ max U(B_i) − max ρ(B_i),

and the values U(B) and ρ(B) can be precomputed and stored for all rooted
trees. The code skips the eigenvalue computation if this lower bound is
greater than 5·g_n (such trees are still counted; v is always the centroid, or
both central vertices if there are two of them). The fraction of trees that
are not skipped is much less than 1 % (it is 0.24 % for n = 26 and less than
0.001 % for n = 36, about 0.001 % for n = 37).

*Sanity checks.*

- The total number of trees is compared with OEIS A000055 (calculated using
  the classical recurrences).
- Pruning can be turned off with the environment variable `VERIFY=1`; in this
  mode the code also checks for every tree that the bound does not exceed the
  computed gap (done for n = 8, 13, 16, 19-22).
- The lists of trees with gap less than 5·g_n with and without pruning
  coincide (checked for n = 20-22 and n = 26-30).
- The smallest eight values of the gap in each order are recalculated with
  separate code, `spectral.py`.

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

The runtime on a laptop with 14 cores is about two minutes for n = 30 and
about an hour and a half for n = 36 and
less than seven hours for n = 37.
