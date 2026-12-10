# E4 - Classical competitor benchmark report

_Generated 2026-10-17T18:08:08+00:00_

Scope: experiment. Every competitor is given the circuit and the true q.

## Gate G2

**G2 PASSES on square_4x6 (n=24).** A q-window exists where TV to every cheap competitor (uniform, independent, fourier_l2, fourier_l4) is >= 0.2: q in [0.00, 0.08].

_Cheap set excludes the strip transfer matrix (exact but exponential in width) and empirical resampling (needs data, not a fresh-sample statement)._

**Caveat (honest G2):** `pairwise_maxent` was only computed at n=16 (its 2^n x features fit is infeasible at n=24). There it is the strongest cheap competitor, comparable to fourier_l4 — at n=16 it is 0.201 at q=0.04 and 0.162 at q=0.06, so *including* maxent the n=16 window shrinks to ~q in [0.00, 0.04]. A window still exists, but the measured deployment window is best read as roughly **q <= 0.04-0.08** rather than up to 0.08. The binding competitor is the degree-4 Fourier truncation (and maxent where available).

## Strip 'wins on strips' entry

- strip_4x5 (n=20, w=4): the strip transfer-matrix sampler reproduces p_q **exactly** -- TV = 3.27e-16 at q=0.08, while cheap competitors are far (uniform 0.422, independent 0.267, fourier_l4 0.200).
- strip transfer cost O(L*4^w); here 4^4=256 states/column. Width w>=10 => 4^10~1e6 states/column, the boundary where the strip sampler stops being cheap (justifies hard regime width>=10).

## Figures

### Competitor TV on the G2 decider patch

![Competitor TV on the G2 decider patch](figures/competitors_decider.png)

### Minimum cheap-competitor TV (G2 envelope)

![Minimum cheap-competitor TV (G2 envelope)](figures/min_cheap.png)

## square_4x4 (n=16)

- G2 window (min cheap TV >= 0.2): q in [0.00, 0.06]

  | q | fourier_l2 | fourier_l4 | independent | pairwise_maxent | uniform | min cheap |
  |---|---|---|---|---|---|---|
  | 0.00 | 0.439 | 0.379 | 0.437 | 0.322 | 0.543 | 0.379 |
  | 0.02 | 0.375 | 0.314 | 0.370 | 0.253 | 0.491 | 0.314 |
  | 0.04 | 0.325 | 0.261 | 0.319 | 0.201 | 0.452 | 0.261 |
  | 0.06 | 0.284 | 0.216 | 0.279 | 0.162 | 0.420 | 0.216 |
  | 0.08 | 0.251 | 0.177 | 0.246 | 0.131 | 0.392 | 0.177 |
  | 0.10 | 0.221 | 0.142 | 0.218 | 0.106 | 0.368 | 0.142 |
  | 0.13 | 0.181 | 0.099 | 0.183 | 0.078 | 0.334 | 0.099 |
  | 0.16 | 0.145 | 0.065 | 0.152 | 0.058 | 0.302 | 0.065 |
  | 0.20 | 0.102 | 0.035 | 0.116 | 0.038 | 0.263 | 0.035 |
  | 0.25 | 0.059 | 0.014 | 0.080 | 0.021 | 0.217 | 0.014 |
  | 0.30 | 0.031 | 0.005 | 0.050 | 0.010 | 0.172 | 0.005 |

## square_4x5 (n=20)

- G2 window (min cheap TV >= 0.2): q in [0.00, 0.06]

  | q | fourier_l2 | fourier_l4 | independent | uniform | min cheap |
  |---|---|---|---|---|---|
  | 0.00 | 0.472 | 0.424 | 0.469 | 0.581 | 0.424 |
  | 0.02 | 0.401 | 0.348 | 0.395 | 0.524 | 0.348 |
  | 0.04 | 0.349 | 0.289 | 0.342 | 0.484 | 0.289 |
  | 0.06 | 0.307 | 0.241 | 0.301 | 0.451 | 0.241 |
  | 0.08 | 0.272 | 0.200 | 0.267 | 0.422 | 0.200 |
  | 0.10 | 0.241 | 0.163 | 0.237 | 0.396 | 0.163 |
  | 0.13 | 0.199 | 0.116 | 0.198 | 0.360 | 0.116 |
  | 0.16 | 0.162 | 0.078 | 0.165 | 0.326 | 0.078 |
  | 0.20 | 0.116 | 0.043 | 0.126 | 0.284 | 0.043 |
  | 0.25 | 0.068 | 0.017 | 0.087 | 0.234 | 0.017 |
  | 0.30 | 0.035 | 0.006 | 0.055 | 0.186 | 0.006 |

## square_4x6 (n=24)

- G2 window (min cheap TV >= 0.2): q in [0.00, 0.08]

  | q | fourier_l2 | fourier_l4 | independent | uniform | min cheap |
  |---|---|---|---|---|---|
  | 0.00 | 0.504 | 0.462 | 0.499 | 0.614 | 0.462 |
  | 0.02 | 0.426 | 0.378 | 0.419 | 0.554 | 0.378 |
  | 0.04 | 0.371 | 0.316 | 0.364 | 0.512 | 0.316 |
  | 0.06 | 0.327 | 0.266 | 0.320 | 0.478 | 0.266 |
  | 0.08 | 0.291 | 0.223 | 0.284 | 0.448 | 0.223 |
  | 0.10 | 0.259 | 0.184 | 0.253 | 0.421 | 0.184 |
  | 0.13 | 0.216 | 0.133 | 0.212 | 0.383 | 0.133 |
  | 0.16 | 0.177 | 0.091 | 0.177 | 0.348 | 0.091 |
  | 0.20 | 0.129 | 0.051 | 0.136 | 0.303 | 0.051 |
  | 0.25 | 0.077 | 0.021 | 0.093 | 0.250 | 0.021 |
  | 0.30 | 0.040 | 0.007 | 0.059 | 0.198 | 0.007 |
