# E0 - Moment gate report

_Generated 2026-10-17T16:51:41+00:00_

Scope: experiment. Computes all base Walsh moments `p_hat_0(S)` for `|S| <= 4` by the cut-term light-cone formula; cross-checks against brute-force FWHT for `n <= 20`.

## Assumptions / spec interpretations

- **3D/RHG patch.** A simple-cubic 3x3x3 patch has 27 qubits but max degree 6. We use the canonical **RHG unit cell** (`rhg3d_patch(L=2)`): 18 qubits, every vertex degree 4, genuinely 3D. This also keeps `n <= 20`, so the 3D family gets the exact brute-force FWHT cross-check. A 27-qubit simple-cubic reading is available as `graphs.cubic3d(3,3,3)` but is degree-6 and not brute-forceable.
- **"Bulk" moments.** Defined (boundary-free interior vertices) only for the open square lattice. The RHG unit cell and heavy-hex patch have no boundary-free subgraph, so their no-go evidence rests on the even-cut support check (zero predicate violations) rather than a bulk-magnitude number.
- **F_gen geometry.** `F_gen` has no geometry of its own; we use a square `4x5` (20 qubits) so it is brute-force cross-checkable.

## Gate G1 verdict

**G1 PASSES.**

- F_pi/8 singletons equal `2^-((d+1)/2)` to 1e-12: **yes** (max err 5.55e-17).
- CZ families: even-cut predicate violated zero times: **yes**.
- CZ families: no nonzero *bulk* (boundary-free) moment of size <= 4: **yes** (where a bulk region is defined).
- Cut-term vs brute-force FWHT agree to 1e-12 (n <= 20): **yes** (max err 3.89e-16).

## Figures

### F_pi/8 singletons vs closed form

![F_pi/8 singletons vs closed form](figures/fpi8_singletons.png)

### Nonzero-moment counts by order

![Nonzero-moment counts by order](figures/nonzero_counts.png)

### Even-cut support: predicted vs observed

![Even-cut support: predicted vs observed](figures/even_cut.png)

### Fourier weight profile of $p_0$

![Fourier weight profile of $p_0$](figures/fourier_profile.png)

### $c_{min}$ per circuit

![$c_{min}$ per circuit](figures/cmin.png)

## rw_cz_t_2d_6x6

_RW-type 2D patch (CZ + T phases), 36 qubits_

- graph `square_6x6`, spec hash `102dabcaf12d`
- n = 36, edges = 60, max degree = 4, degree histogram [0, 0, 4, 16, 16]
- all-Clifford entanglers: True
- nonzero moments (|S|=1: 0/36, |S|=2: 0/630, |S|=3: 0/7140, |S|=4: 0/58905)
- c_min = 0.000000, c_max = 0.000000, incidence rank = 36 (of 36), singleton condition number (scaled) = 1.000, (unscaled) = 266709378811357066076983253794816.000
- brute-force FWHT cross-check: skipped (n = 36 > 20)
- even-cut support: predicted-allowed = 0, observed-nonzero = 0, **exceptions = 0**
- bulk check: 16 interior vertices, max |bulk moment| = 8.59e-17

  Example connected nonzero moments:

  | S | order | p_hat_0(S) |
  |---|---|---|

## rw_cz_t_3d_rhg

_RW-type 3D/RHG patch, CZ (exp(iZZ pi/4)) + one T layer, 18 qubits deg 4_

- graph `rhg3d_L2`, spec hash `3c5ba4b1eb2d`
- n = 18, edges = 36, max degree = 4, degree histogram [0, 0, 0, 0, 18]
- all-Clifford entanglers: True
- nonzero moments (|S|=1: 0/18, |S|=2: 3/153, |S|=3: 8/816, |S|=4: 18/3060)
- c_min = 0.000000, c_max = 0.000000, incidence rank = 18 (of 18), singleton condition number (scaled) = 1.000, (unscaled) = 1.000
- brute-force FWHT cross-check (|S| <= 4): max abs err = 3.89e-16
- even-cut support: predicted-allowed = 29, observed-nonzero = 29, **exceptions = 0**
- bulk check: patch has no boundary-free subgraph; bulk check vacuous

  Example connected nonzero moments:

  | S | order | p_hat_0(S) |
  |---|---|---|
  | (2, 6, 8) | 3 | -0.353553 |
  | (2, 6, 9) | 3 | -0.353553 |
  | (2, 8, 11) | 3 | -0.353553 |
  | (0, 1, 3, 4) | 4 | +0.250000 |
  | (0, 5, 7, 13) | 4 | +0.250000 |
  | (1, 5, 10, 14) | 4 | +0.250000 |

## fpi8_square_6x6

_F_pi/8 square, 36 qubits_

- graph `square_6x6`, spec hash `60ed0658283b`
- n = 36, edges = 60, max degree = 4, degree histogram [0, 0, 4, 16, 16]
- all-Clifford entanglers: False
- nonzero moments (|S|=1: 36/36, |S|=2: 630/630, |S|=3: 7140/7140, |S|=4: 58789/58905)
- c_min = 0.176777, c_max = 0.353553, incidence rank = 36 (of 36), singleton condition number (scaled) = 1.000, (unscaled) = 2.000
- brute-force FWHT cross-check: skipped (n = 36 > 20)
- bulk check: 16 interior vertices, max |bulk moment| = 1.77e-01

  Singleton closed-form `c_j = 2^-((d+1)/2)` by degree:

  | degree | predicted | observed | count |
  |---|---|---|---|
  | 2 | 0.353553 | 0.353553 | 4 |
  | 3 | 0.250000 | 0.250000 | 16 |
  | 4 | 0.176777 | 0.176777 | 16 |

  max abs err vs `2^-((d+1)/2)`: 5.55e-17

  Example connected nonzero moments:

  | S | order | p_hat_0(S) |
  |---|---|---|
  | (0,) | 1 | +0.353553 |
  | (1,) | 1 | +0.250000 |
  | (2,) | 1 | +0.250000 |
  | (0, 1) | 2 | +0.176777 |
  | (0, 6) | 2 | +0.176777 |
  | (1, 2) | 2 | +0.125000 |
  | (0, 1, 2) | 3 | +0.088388 |
  | (0, 1, 6) | 3 | +0.176777 |
  | (0, 1, 7) | 3 | +0.125000 |
  | (0, 1, 2, 3) | 4 | +0.044194 |
  | (0, 1, 2, 6) | 4 | +0.088388 |
  | (0, 1, 2, 7) | 4 | +0.062500 |

## fpi8_heavy_hex_27

_F_pi/8 heavy-hex patch, 27 qubits_

- graph `heavy_hex_27`, spec hash `c508c47615b1`
- n = 27, edges = 28, max degree = 3, degree histogram [0, 6, 13, 8]
- all-Clifford entanglers: False
- nonzero moments (|S|=1: 27/27, |S|=2: 351/351, |S|=3: 2925/2925, |S|=4: 17548/17550)
- c_min = 0.250000, c_max = 0.500000, incidence rank = 27 (of 27), singleton condition number (scaled) = 1.000, (unscaled) = 2.000
- brute-force FWHT cross-check: skipped (n = 27 > 20)
- bulk check: patch has no boundary-free subgraph; bulk check vacuous

  Singleton closed-form `c_j = 2^-((d+1)/2)` by degree:

  | degree | predicted | observed | count |
  |---|---|---|---|
  | 1 | 0.500000 | 0.500000 | 6 |
  | 2 | 0.353553 | 0.353553 | 13 |
  | 3 | 0.250000 | 0.250000 | 8 |

  max abs err vs `2^-((d+1)/2)`: 5.55e-17

  Example connected nonzero moments:

  | S | order | p_hat_0(S) |
  |---|---|---|
  | (0,) | 1 | +0.500000 |
  | (1,) | 1 | +0.250000 |
  | (2,) | 1 | +0.353553 |
  | (0, 1) | 2 | +0.250000 |
  | (1, 2) | 2 | +0.176777 |
  | (1, 4) | 2 | +0.176777 |
  | (0, 1, 2) | 3 | +0.176777 |
  | (0, 1, 4) | 3 | +0.176777 |
  | (1, 2, 3) | 3 | +0.125000 |
  | (0, 1, 2, 3) | 4 | +0.125000 |
  | (0, 1, 2, 4) | 4 | +0.125000 |
  | (0, 1, 4, 7) | 4 | +0.088388 |

## fgen_square_4x5

_F_gen random angles, 20 qubits (brute-force cross-checkable)_

- graph `square_4x5`, spec hash `f2678dcf2793`
- n = 20, edges = 31, max degree = 4, degree histogram [0, 0, 4, 10, 6]
- all-Clifford entanglers: False
- nonzero moments (|S|=1: 20/20, |S|=2: 190/190, |S|=3: 1140/1140, |S|=4: 4845/4845)
- c_min = 0.031093, c_max = 0.472055, incidence rank = 20 (of 20), singleton condition number (scaled) = 1.000, (unscaled) = 15.182
- brute-force FWHT cross-check (|S| <= 4): max abs err = 1.67e-16
- bulk check: 6 interior vertices, max |bulk moment| = 3.75e-01

  Example connected nonzero moments:

  | S | order | p_hat_0(S) |
  |---|---|---|
  | (0,) | 1 | +0.191052 |
  | (1,) | 1 | +0.061934 |
  | (2,) | 1 | +0.123636 |
  | (0, 1) | 2 | +0.049875 |
  | (0, 4) | 2 | +0.132711 |
  | (1, 2) | 2 | +0.049324 |
  | (0, 1, 2) | 3 | +0.039720 |
  | (0, 1, 4) | 3 | +0.084784 |
  | (0, 1, 5) | 3 | +0.066284 |
  | (0, 1, 2, 3) | 4 | +0.030067 |
  | (0, 1, 2, 4) | 4 | +0.067521 |
  | (0, 1, 2, 5) | 4 | +0.048818 |

## Surprises / anomalies (verbatim)

None. All numbers matched the analytical predictions (cut-term == FWHT to 1e-12; even-cut zero exceptions; F_pi/8 singletons = 2^-((d+1)/2) to 1e-12; no CZ bulk signal).
