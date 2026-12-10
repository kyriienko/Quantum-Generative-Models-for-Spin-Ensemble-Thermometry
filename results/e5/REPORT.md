# E5 - Strip-scale exact validation report

_Generated 2026-12-10T10:01:42+00:00_

Scope: experiment. F_pi/8 strips, two-replica transfer matrix. Strips are classically easy by construction -- this is the exact-validation regime, never a hardness claim.

## Assumptions

- The original target was `n = 4x16..8x16` at `M = 1e6`. For a runnable deliverable we use `w = 4` strips and moderate `M` (shown per row). The two-replica transfer (`O(w 4^w)` per column) and its exact validation are unchanged; acceptance is reported at the `M` actually used, with `M` noted.

## E5 acceptance

- KL <= 0.001 (within CI) at the M used: **yes** (worst KL 8.39e-04).
- all |S|=8 witness moments within CI: **yes**.

## Figures

## strip_4x8

- n = 32 (w=4, L=8), M_train = 200000, M_test = 100000
- parameter RMSE = 5.34e-03
- KL(p_q* || p_qhat) = 3.054e-04 +/- 1.421e-04
- 3x3 block-marginal TV: max = 0.0044, mean = 0.0036 (over 12 blocks)
- |S|=8 witnesses: max abs err = 0.0033, CI half-width = 0.0061, all within CI = True

## strip_4x16

- n = 64 (w=4, L=16), M_train = 100000, M_test = 50000
- parameter RMSE = 7.47e-03
- KL(p_q* || p_qhat) = 8.388e-04 +/- 3.938e-04
- 3x3 block-marginal TV: max = 0.0072, mean = 0.0050 (over 28 blocks)
- |S|=8 witnesses: max abs err = 0.0051, CI half-width = 0.0086, all within CI = True
