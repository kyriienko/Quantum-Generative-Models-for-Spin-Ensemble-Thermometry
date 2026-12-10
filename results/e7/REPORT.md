# E7 - Untrained-correlation prediction and error triangle

_Generated 2026-12-10T10:03:36+00:00_

Scope: experiment E7. The spectrum is fitted from single-qubit moments only; every correlation below is a prediction the fit never saw. Classical competitors are fitted to the same records (independent bits: singles; pairwise MaxEnt: singles + all pairs). Ground truth is the exact p_q*.

## E7a findings

- Held-out |S|>=3 moments predicted within the Hoeffding radius in >=90% of sets, all cells: **yes**.
- Learned model beats pairwise MaxEnt on every held-out family of order >=3: **yes**.

## Figures

## E7a: square_4x4 (n=16, c_min=0.1768, q* in [0.005, 0.13])

Observable families: pairs (120), connected_3 (30), connected_6 (30), connected_8 (30), plaquettes (9).

### M = 100000 training records  (param L1 = 0.0916, max = 0.0136, Hoeffding moment radius = 0.0107)

| model | exact TV to p_q* | pairs: RMS err / max err / frac in CI | connected_3: RMS err / max err / frac in CI | connected_6: RMS err / max err / frac in CI | connected_8: RMS err / max err / frac in CI | plaquettes: RMS err / max err / frac in CI |
|---|---|---|---|---|---|---|
| learned_singles_only | 0.0118 | 0.0023 / 0.0097 / 1.00 | 0.0019 / 0.0055 / 1.00 | 0.0009 / 0.0020 / 1.00 | 0.0005 / 0.0012 / 1.00 | 0.0014 / 0.0037 / 1.00 |
| independent_bits | 0.2695 | 0.0535 / 0.1798 / 0.52 | 0.0537 / 0.0969 / 0.00 | 0.0125 / 0.0224 / 0.60 | 0.0060 / 0.0112 / 0.97 | 0.0244 / 0.0363 / 0.11 |
| pairwise_maxent | 0.1514 | 0.0030 / 0.0079 / 1.00 | 0.0190 / 0.0366 / 0.33 | 0.0072 / 0.0137 / 0.87 | 0.0044 / 0.0085 / 1.00 | 0.0052 / 0.0076 / 1.00 |
| fourier_l4_given_qhat | 0.2060 | 0.0041 / 0.0138 / 0.98 | 0.0035 / 0.0087 / 1.00 | 0.0119 / 0.0213 / 0.60 | 0.0060 / 0.0112 / 0.97 | 0.0014 / 0.0022 / 1.00 |

RMS of the true moments per family: pairs: 0.0939, connected_3: 0.0632, connected_6: 0.0126, connected_8: 0.0060, plaquettes: 0.0261.

### M = 1e+06 training records  (param L1 = 0.0205, max = 0.0024, Hoeffding moment radius = 0.0034)

| model | exact TV to p_q* | pairs: RMS err / max err / frac in CI | connected_3: RMS err / max err / frac in CI | connected_6: RMS err / max err / frac in CI | connected_8: RMS err / max err / frac in CI | plaquettes: RMS err / max err / frac in CI |
|---|---|---|---|---|---|---|
| learned_singles_only | 0.0024 | 0.0005 / 0.0018 / 1.00 | 0.0004 / 0.0009 / 1.00 | 0.0001 / 0.0003 / 1.00 | 0.0001 / 0.0002 / 1.00 | 0.0002 / 0.0004 / 1.00 |
| independent_bits | 0.2696 | 0.0541 / 0.1815 / 0.52 | 0.0539 / 0.0969 / 0.00 | 0.0125 / 0.0224 / 0.07 | 0.0060 / 0.0112 / 0.13 | 0.0245 / 0.0366 / 0.00 |
| pairwise_maxent | 0.1510 | 0.0010 / 0.0025 / 1.00 | 0.0193 / 0.0364 / 0.07 | 0.0074 / 0.0142 / 0.37 | 0.0045 / 0.0086 / 0.23 | 0.0048 / 0.0061 / 0.22 |
| fourier_l4_given_qhat | 0.2016 | 0.0039 / 0.0153 / 0.69 | 0.0040 / 0.0076 / 0.63 | 0.0120 / 0.0215 / 0.07 | 0.0059 / 0.0110 / 0.13 | 0.0019 / 0.0029 / 1.00 |

RMS of the true moments per family: pairs: 0.0939, connected_3: 0.0632, connected_6: 0.0126, connected_8: 0.0060, plaquettes: 0.0261.

## E7a: heavyhex_16 (n=16, c_min=0.2500, q* in [0.005, 0.13])

Observable families: pairs (120), connected_3 (20), connected_6 (30), connected_8 (30).

### M = 100000 training records  (param L1 = 0.0476, max = 0.0085, Hoeffding moment radius = 0.0107)

| model | exact TV to p_q* | pairs: RMS err / max err / frac in CI | connected_3: RMS err / max err / frac in CI | connected_6: RMS err / max err / frac in CI | connected_8: RMS err / max err / frac in CI |
|---|---|---|---|---|---|
| learned_singles_only | 0.0068 | 0.0017 / 0.0067 / 1.00 | 0.0015 / 0.0029 / 1.00 | 0.0005 / 0.0012 / 1.00 | 0.0002 / 0.0005 / 1.00 |
| independent_bits | 0.2709 | 0.0510 / 0.1524 / 0.70 | 0.0702 / 0.0981 / 0.00 | 0.0180 / 0.0282 / 0.13 | 0.0070 / 0.0107 / 1.00 |
| pairwise_maxent | 0.1364 | 0.0027 / 0.0065 / 1.00 | 0.0141 / 0.0241 / 0.50 | 0.0064 / 0.0102 / 1.00 | 0.0034 / 0.0052 / 1.00 |
| fourier_l4_given_qhat | 0.2473 | 0.0141 / 0.0487 / 0.74 | 0.0131 / 0.0210 / 0.50 | 0.0170 / 0.0269 / 0.23 | 0.0072 / 0.0126 / 0.93 |

RMS of the true moments per family: pairs: 0.1396, connected_3: 0.0938, connected_6: 0.0186, connected_8: 0.0070.

### M = 1e+06 training records  (param L1 = 0.0186, max = 0.0027, Hoeffding moment radius = 0.0034)

| model | exact TV to p_q* | pairs: RMS err / max err / frac in CI | connected_3: RMS err / max err / frac in CI | connected_6: RMS err / max err / frac in CI | connected_8: RMS err / max err / frac in CI |
|---|---|---|---|---|---|
| learned_singles_only | 0.0024 | 0.0006 / 0.0018 / 1.00 | 0.0006 / 0.0014 / 1.00 | 0.0001 / 0.0003 / 1.00 | 0.0001 / 0.0002 / 1.00 |
| independent_bits | 0.2709 | 0.0511 / 0.1514 / 0.70 | 0.0703 / 0.0979 / 0.00 | 0.0180 / 0.0282 / 0.00 | 0.0070 / 0.0107 / 0.03 |
| pairwise_maxent | 0.1359 | 0.0010 / 0.0022 / 1.00 | 0.0147 / 0.0242 / 0.00 | 0.0065 / 0.0106 / 0.00 | 0.0034 / 0.0053 / 0.67 |
| fourier_l4_given_qhat | 0.2464 | 0.0139 / 0.0468 / 0.24 | 0.0134 / 0.0203 / 0.10 | 0.0171 / 0.0269 / 0.00 | 0.0072 / 0.0125 / 0.03 |

RMS of the true moments per family: pairs: 0.1396, connected_3: 0.0938, connected_6: 0.0186, connected_8: 0.0070.

## E7b: error triangle on Aer

- n = 9, training records 200000 (synthetic, exact sampler), device shots 400000 per run.
- Training error (exact): TV(p_q̂, p_q*) = 0.0044; parameter L1 = 0.0301.
- Empirical-TV sampling floor at 400000 shots: 0.0136 (an exact model resampled; device TVs below cannot resolve finer than this).

| profile | deployment | q_dev mean | deployment TV(device, p_q̂) | end-to-end TV(device, p_q*) | singleton max dev vs p_q̂ | triangle holds |
|---|---|---|---|---|---|---|
| x_type | naive | 0.0202 | 0.0274 | 0.0266 | 0.0135 | True |
| x_type | compensated | 0.0202 | 0.0134 | 0.0140 | 0.0038 | True |
| full | naive | 0.0048 | 0.0348 | 0.0342 | 0.0156 | True |
| full | compensated | 0.0048 | 0.0318 | 0.0305 | 0.0162 | True |

Naive deployment feeds y ~ Bern(q̂) to the noisy device and ignores its own X-type noise; compensated deployment first reads the device spectrum q_dev (thermometry) and adds only r = (q̂ − q_dev)/(1 − 2 q_dev).