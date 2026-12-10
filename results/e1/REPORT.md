# E1 - Exact end-to-end pipeline report

_Generated 2026-12-10T09:57:54+00:00_

Scope: experiment. Headline family F_pi/8; exact TV of the deployed model; L1/CI bounds; parameter RMSE vs M; Hoeffding CI coverage; classical competitor TV.

## E1 acceptance

**E1 MEETS its acceptance criteria.**

- L1/TV bound never violated: **yes** (total violations 0).
- exact TV <= 0.02 at M=1e+06 in all cells: **yes** (worst 0.0074).
- parameter RMSE ~ M^-1/2 (slope in (-0.62,-0.38)): **yes**.
- Hoeffding CI coverage >= 0.90: **yes** (observed 1.000 over 200 seeds at square_3x4/rw_window, M=100000).
- reusable-base SGD within CI of inversion: **yes**.

## Figures

## square_3x4 / low

- n = 12, q* in [0.005, 0.03], c_min = 0.1768, spec hash `fe2f61fe2d2c`
- exact-moment inversion error = 1.43e-15 (recovers q* from exact moments)
- LSQ (singles+edges) vs diagonal = 1.50e-15; L1 at inversion = 7.03e-15
- RMSE-vs-M slope = -0.464 (expect -0.5); bound violations = 0
- SGD vs inversion = 3.35e-13 (within CI: True)

  | M | RMSE | mean TV | max TV | L1 mean | CI TV bound |
  |---|---|---|---|---|---|
  | 10000 | 1.57e-02 | 0.0280 | 0.0394 | 0.1527 | 0.772 |
  | 100000 | 6.60e-03 | 0.0112 | 0.0166 | 0.0628 | 0.244 |
  | 1e+06 | 1.85e-03 | 0.0031 | 0.0045 | 0.0176 | 0.077 |

  Competitor TV (circuit + learned q known):

  | baseline | exact TV |
  |---|---|
  | learned_inversion | 0.0026 |
  | empirical_resample | 0.0215 |
  | pairwise_maxent | 0.2216 |
  | fourier_trunc_l4 | 0.2570 |
  | independent | 0.3387 |
  | fourier_trunc_l2 | 0.3430 |
  | uniform | 0.4510 |

## square_3x4 / rw_window

- n = 12, q* in [0.05, 0.13], c_min = 0.1768, spec hash `fe2f61fe2d2c`
- exact-moment inversion error = 1.21e-15 (recovers q* from exact moments)
- LSQ (singles+edges) vs diagonal = 9.99e-16; L1 at inversion = 5.69e-15
- RMSE-vs-M slope = -0.502 (expect -0.5); bound violations = 0
- SGD vs inversion = 1.07e-13 (within CI: True)

  | M | RMSE | mean TV | max TV | L1 mean | CI TV bound |
  |---|---|---|---|---|---|
  | 10000 | 1.85e-02 | 0.0234 | 0.0360 | 0.1801 | 0.772 |
  | 100000 | 6.06e-03 | 0.0074 | 0.0110 | 0.0581 | 0.244 |
  | 1e+06 | 1.83e-03 | 0.0022 | 0.0029 | 0.0179 | 0.077 |

  Competitor TV (circuit + learned q known):

  | baseline | exact TV |
  |---|---|
  | learned_inversion | 0.0025 |
  | empirical_resample | 0.0231 |
  | pairwise_maxent | 0.1125 |
  | fourier_trunc_l4 | 0.1324 |
  | independent | 0.2212 |
  | fourier_trunc_l2 | 0.2223 |
  | uniform | 0.3532 |

## square_3x4 / mixed

- n = 12, q* in [0.005, 0.13], c_min = 0.1768, spec hash `fe2f61fe2d2c`
- exact-moment inversion error = 1.10e-15 (recovers q* from exact moments)
- LSQ (singles+edges) vs diagonal = 1.22e-15; L1 at inversion = 6.07e-15
- RMSE-vs-M slope = -0.486 (expect -0.5); bound violations = 0
- SGD vs inversion = 9.99e-16 (within CI: True)

  | M | RMSE | mean TV | max TV | L1 mean | CI TV bound |
  |---|---|---|---|---|---|
  | 10000 | 1.79e-02 | 0.0244 | 0.0427 | 0.1730 | 0.772 |
  | 100000 | 5.84e-03 | 0.0077 | 0.0104 | 0.0555 | 0.244 |
  | 1e+06 | 1.91e-03 | 0.0025 | 0.0034 | 0.0181 | 0.077 |

  Competitor TV (circuit + learned q known):

  | baseline | exact TV |
  |---|---|
  | learned_inversion | 0.0020 |
  | empirical_resample | 0.0228 |
  | pairwise_maxent | 0.1309 |
  | fourier_trunc_l4 | 0.1561 |
  | independent | 0.2436 |
  | fourier_trunc_l2 | 0.2465 |
  | uniform | 0.3727 |

## square_4x4 / low

- n = 16, q* in [0.005, 0.03], c_min = 0.1768, spec hash `91c6c768f214`
- exact-moment inversion error = 8.53e-16 (recovers q* from exact moments)
- LSQ (singles+edges) vs diagonal = 8.33e-16; L1 at inversion = 6.25e-15
- RMSE-vs-M slope = -0.436 (expect -0.5); bound violations = 0
- SGD vs inversion = 6.57e-14 (within CI: True)

  | M | RMSE | mean TV | max TV | L1 mean | CI TV bound |
  |---|---|---|---|---|---|
  | 10000 | 1.59e-02 | 0.0317 | 0.0565 | 0.2042 | 1.000 |
  | 100000 | 6.80e-03 | 0.0132 | 0.0223 | 0.0830 | 0.354 |
  | 1e+06 | 2.14e-03 | 0.0044 | 0.0074 | 0.0269 | 0.112 |

  Competitor TV (circuit + learned q known):

  | baseline | exact TV |
  |---|---|
  | learned_inversion | 0.0050 |
  | empirical_resample | 0.0818 |
  | pairwise_maxent | 0.2620 |
  | fourier_trunc_l4 | 0.3235 |
  | independent | 0.3787 |
  | fourier_trunc_l2 | 0.3840 |
  | uniform | 0.4979 |

## square_4x4 / rw_window

- n = 16, q* in [0.05, 0.13], c_min = 0.1768, spec hash `91c6c768f214`
- exact-moment inversion error = 1.07e-15 (recovers q* from exact moments)
- LSQ (singles+edges) vs diagonal = 9.44e-16; L1 at inversion = 5.34e-15
- RMSE-vs-M slope = -0.467 (expect -0.5); bound violations = 0
- SGD vs inversion = 9.30e-16 (within CI: True)

  | M | RMSE | mean TV | max TV | L1 mean | CI TV bound |
  |---|---|---|---|---|---|
  | 10000 | 1.93e-02 | 0.0255 | 0.0349 | 0.2444 | 1.000 |
  | 100000 | 6.33e-03 | 0.0084 | 0.0119 | 0.0794 | 0.354 |
  | 1e+06 | 2.25e-03 | 0.0030 | 0.0045 | 0.0292 | 0.112 |

  Competitor TV (circuit + learned q known):

  | baseline | exact TV |
  |---|---|
  | learned_inversion | 0.0031 |
  | empirical_resample | 0.0896 |
  | pairwise_maxent | 0.1197 |
  | fourier_trunc_l4 | 0.1621 |
  | independent | 0.2342 |
  | fourier_trunc_l2 | 0.2379 |
  | uniform | 0.3811 |

## square_4x4 / mixed

- n = 16, q* in [0.005, 0.13], c_min = 0.1768, spec hash `91c6c768f214`
- exact-moment inversion error = 6.25e-16 (recovers q* from exact moments)
- LSQ (singles+edges) vs diagonal = 7.22e-16; L1 at inversion = 3.47e-15
- RMSE-vs-M slope = -0.452 (expect -0.5); bound violations = 0
- SGD vs inversion = 7.08e-16 (within CI: True)

  | M | RMSE | mean TV | max TV | L1 mean | CI TV bound |
  |---|---|---|---|---|---|
  | 10000 | 1.79e-02 | 0.0270 | 0.0350 | 0.2284 | 1.000 |
  | 100000 | 6.84e-03 | 0.0101 | 0.0139 | 0.0837 | 0.354 |
  | 1e+06 | 2.23e-03 | 0.0035 | 0.0049 | 0.0288 | 0.112 |

  Competitor TV (circuit + learned q known):

  | baseline | exact TV |
  |---|---|
  | learned_inversion | 0.0037 |
  | empirical_resample | 0.0870 |
  | pairwise_maxent | 0.1642 |
  | fourier_trunc_l4 | 0.2192 |
  | independent | 0.2822 |
  | fourier_trunc_l2 | 0.2883 |
  | uniform | 0.4247 |

## heavyhex_16 / low

- n = 16, q* in [0.005, 0.03], c_min = 0.2500, spec hash `c4775f1cffe6`
- exact-moment inversion error = 8.33e-16 (recovers q* from exact moments)
- LSQ (singles+edges) vs diagonal = 7.22e-16; L1 at inversion = 5.26e-15
- RMSE-vs-M slope = -0.475 (expect -0.5); bound violations = 0
- SGD vs inversion = 3.97e-14 (within CI: True)

  | M | RMSE | mean TV | max TV | L1 mean | CI TV bound |
  |---|---|---|---|---|---|
  | 10000 | 1.17e-02 | 0.0239 | 0.0290 | 0.1517 | 0.792 |
  | 100000 | 4.59e-03 | 0.0089 | 0.0135 | 0.0571 | 0.250 |
  | 1e+06 | 1.31e-03 | 0.0025 | 0.0038 | 0.0168 | 0.079 |

  Competitor TV (circuit + learned q known):

  | baseline | exact TV |
  |---|---|
  | learned_inversion | 0.0023 |
  | empirical_resample | 0.0707 |
  | pairwise_maxent | 0.2220 |
  | fourier_trunc_l4 | 0.3582 |
  | independent | 0.3720 |
  | fourier_trunc_l2 | 0.4195 |
  | uniform | 0.5989 |

## heavyhex_16 / rw_window

- n = 16, q* in [0.05, 0.13], c_min = 0.2500, spec hash `c4775f1cffe6`
- exact-moment inversion error = 2.64e-16 (recovers q* from exact moments)
- LSQ (singles+edges) vs diagonal = 6.11e-16; L1 at inversion = 2.41e-15
- RMSE-vs-M slope = -0.477 (expect -0.5); bound violations = 0
- SGD vs inversion = 3.19e-16 (within CI: True)

  | M | RMSE | mean TV | max TV | L1 mean | CI TV bound |
  |---|---|---|---|---|---|
  | 10000 | 1.33e-02 | 0.0200 | 0.0280 | 0.1613 | 0.792 |
  | 100000 | 4.50e-03 | 0.0069 | 0.0092 | 0.0568 | 0.250 |
  | 1e+06 | 1.48e-03 | 0.0022 | 0.0027 | 0.0190 | 0.079 |

  Competitor TV (circuit + learned q known):

  | baseline | exact TV |
  |---|---|
  | learned_inversion | 0.0019 |
  | empirical_resample | 0.0816 |
  | pairwise_maxent | 0.1140 |
  | fourier_trunc_l4 | 0.2116 |
  | independent | 0.2432 |
  | fourier_trunc_l2 | 0.2943 |
  | uniform | 0.4941 |

## heavyhex_16 / mixed

- n = 16, q* in [0.005, 0.13], c_min = 0.2500, spec hash `c4775f1cffe6`
- exact-moment inversion error = 4.54e-16 (recovers q* from exact moments)
- LSQ (singles+edges) vs diagonal = 7.22e-16; L1 at inversion = 2.84e-15
- RMSE-vs-M slope = -0.484 (expect -0.5); bound violations = 0
- SGD vs inversion = 5.13e-16 (within CI: True)

  | M | RMSE | mean TV | max TV | L1 mean | CI TV bound |
  |---|---|---|---|---|---|
  | 10000 | 1.34e-02 | 0.0226 | 0.0344 | 0.1634 | 0.792 |
  | 100000 | 4.50e-03 | 0.0078 | 0.0111 | 0.0567 | 0.250 |
  | 1e+06 | 1.44e-03 | 0.0024 | 0.0034 | 0.0185 | 0.079 |

  Competitor TV (circuit + learned q known):

  | baseline | exact TV |
  |---|---|
  | learned_inversion | 0.0020 |
  | empirical_resample | 0.0769 |
  | pairwise_maxent | 0.1598 |
  | fourier_trunc_l4 | 0.2730 |
  | independent | 0.3001 |
  | fourier_trunc_l2 | 0.3486 |
  | uniform | 0.5434 |
