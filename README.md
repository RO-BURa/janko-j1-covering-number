# The covering number of the Janko group J₁

Calculations, code and writing were done with the help of AI Assistant (2026-12-26). Korean version: [README.ko.md](README.ko.md).

σ(G) is the least number of proper subgroups whose union is G. The best published range for J₁ is **5281 ≤ σ(J₁) ≤ 5414** (Kappe, Nikolova-Popova, Swartz, arXiv 1409.2292, Theorem 7.1); Epstein (arXiv 2007.12208, 2020) still lists J₁ as open.

## Result (with computer-checkable certificates)

**5362 ≤ σ(J₁) ≤ 5406**

| Part | Value | Evidence |
|---|---|---|
| forced subgroups | 4466 = 1540 × 19:6 + 2926 × S₃×D₁₀ | elements of order 19 and 15 |
| τ(G₁₁) | **= 196** (α(G₁₁) = 70) | lower: four-point SDP dual certificate (α ≤ 70.78); upper: independent set of size 70 |
| τ(G₇) | 700 ≤ τ ≤ 744 | lower: four-point SDP dual certificate (α ≤ 345.82); upper: independent set of size 301 |

So σ(J₁) = 4662 + τ(G₇) with 700 ≤ τ(G₇) ≤ 744.

### Reduction

σ(J₁) = 4466 + τ(G₇) + τ(G₁₁) exactly, where τ is the vertex cover number (= number of vertices − independence number α):

- G₇: vertices are the 1045 subgroups 2³:7:3, edges are the 4180 cyclic subgroups of order 7 (each lies in exactly two 2³:7:3). 8-regular, triangle-free, girth 5.
- G₁₁: vertices are the 266 subgroups L₂(11), edges are the 1596 cyclic subgroups of order 11 (each lies in exactly two L₂(11)). 12-regular, triangle-free, girth 5; it is the distance-4 relation of the Livingstone graph.

Elements of order 19 lie only in conjugates of 19:6 and elements of order 15 only in conjugates of S₃×D₁₀; every subgroup containing such an element contains just one C₁₉ (resp. C₁₅), so 1540 + 2926 subgroups are needed. A proper subgroup containing elements of order 7 lies in a 2³:7:3 or a 7:6; if it contains two C₇ it lies in a 2³:7:3, and two 2³:7:3 share at most one C₇, so covering the C₇ is a vertex cover of G₇. The same holds for order 11 with L₂(11) and 11:10. The four families have coprime orders, and the 4466 forced subgroups cover every element whose order is not 7 or 11 (`code/gap/forced_check.g`).

### Lower bounds

Moment SDPs on stable sets, reduced by the symmetry of J₁:

- three-point level (theta with triples, as in Gvozdenović–Laurent–Vallentin), block-diagonalized under the point stabilizer, for both graphs;
- four-point level for G₇: fix vertex 0 and a vertex w in each of two valency-168 relations (relations 1 and 4), with four 1046×1046 moment matrices per pair for the in/out patterns of 0 and w, plus the three-point matrices (11 matrices, 245,911 variables). Solved with SCS in chunks (4000 iterations). In the certificate, a positive dual slack on a set U is moved onto its subsets (y(U) ≤ y(W) for W ⊂ U) down to y({u}) = s, which removes almost all of the slack: α(G₇) ≤ 345.82 (one pair type gives 346.71, the three-point level 348.49);
- four-point level for G₁₁: fix vertex 0 and one non-adjacent vertex w (three relation types), with a 267×267 moment matrix for each of the four in/out patterns of 0 and w (15 matrices, 1018 variables indexed by J₁-orbits of 2-, 3- and 4-sets).

A certificate is a set of PSD dual matrices stored as averages over stabilizer orbitals. The checkers rebuild the scheme, the orbit labels and the moment matrices from the permutation data alone, shift each matrix by its smallest eigenvalue (plus a margin) to make it PSD, and evaluate the Lagrangian bound n·y(v) ≤ c₀ + Σ max(c_v, 0) using 0 ≤ y ≤ 1.

For comparison, the Hoffman (= Delsarte) bound gives α(G₇) ≤ 361 and α(G₁₁) ≤ 76.

## How to check

Needs GAP 4.12 with TomLib, and Python 3 with numpy and scipy.

```
cd data && gap -q ../code/gap/verify_cover.g     # upper bound, ~10 s
gap -q ../code/gap/forced_check.g                 # reduction, ~20 s
cd ..
python3 code/verify_sdp3.py 7  data certs/sdp3_dual_G7.npy     # ~1 min
python3 code/verify_sdp3.py 11 data certs/sdp3_dual_G11.npy    # ~5 s
python3 code/verify_sdp4_G11.py data certs/sdp4_dual_G11.npz   # ~5 s
python3 code/verify_sdp4_G7.py data certs/sdp4_dual_G7.npz     # ~1 min, 16 GB RAM is enough
```

Expected output:

```
subgroups: 5406, largest order: 660, covered: 175560 of 175560
uncovered element orders: [ [ 7, 25080 ], [ 11, 15960 ] ]
alpha(G7) <= 348.489828  ->  alpha <= 348,  tau >= 697
alpha(G11) <= 75.157969  ->  alpha <= 75,  tau >= 191
alpha(G11) <= 70.783943  ->  alpha <= 70,  tau >= 196
alpha(G7) <= 345.818108  ->  alpha <= 345,  tau >= 700
```

## Files

- `code/gap/all.g`: builds J₁ (the 266-point representation from TomLib), the conjugates of 2³:7:3 and L₂(11), the graphs, the action generators and subgroup orbits.
- `code/gap/stab.g`: point stabilizers and coset representatives for the SDP symmetry.
- `code/gap/cover.g`: turns the independent sets (`data/I7.g`, size 301; `data/I11.g`, size 70) into the 5406-subgroup cover, saved as generators.
- `code/gap/verify_cover.g`: reads only the saved generators and checks the cover.
- `code/gap/forced_check.g`: checks the reduction facts.
- `data/`: generators (gensH: 1045 points, gensL: 266 points), edge lists, stabilizers, coset representatives, cover generators.
- `certs/`: SDP dual certificates.
- `code/*.py`, `code/ils.c`: scheme and orbit computations, SDP solvers (Clarabel, SCS), Hoffman and Delsarte LPs, iterated local search.

## Open

Only τ(G₇) remains (700–744). Local search over several hours found independent sets of size 301 at most. Each extra valency-168 pair type in the four-point SDP lowered the bound by about 0.9 and costs about 4 CPU-hours; with five such types the bound would likely stay above 340, so closing the gap needs a different idea.
