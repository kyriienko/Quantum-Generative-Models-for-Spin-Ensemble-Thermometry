# E25 rehearsal: FakeFez, n = 16

2026-11-22T01:14:16+00:00. Noise-model simulation, no processor contacted. 50000 shots per circuit; physical inputs as a parameter sweep with 10 shots per input string.

Patch (device qubits): [57, 47, 46, 48, 45, 49, 37, 44, 38, 50, 25, 29, 24, 28, 30, 23]; tree: True; compiled at pi/8: 30 two-qubit gates, depth 78. Device qubits excluded from the calibration data: [1, 5, 15, 17, 26, 27, 32, 41, 43, 51, 63, 65, 67, 69, 71, 73, 81, 83, 93, 95, 101, 105, 107, 113, 121, 131, 135, 147, 149, 151, 154, 155].

## H0 and H1: thermometry

Identity reference (H0): flip rate mean 0.0086, max 0.0262 (standard error 0.0022).

| angle | c_min | q_dev mean | q_dev max | gate part (mean) | half-width | D2 | D2 floor: 95% quantile | max | floor draws above D2 |
|---|---|---|---|---|---|---|---|---|---|
| pi/16 | 0.789 | 0.0166 | 0.0414 | +0.0080 | 0.0102 | 0.0133 | 0.0099 | 0.0101 | 0.00 of 50 |
| pi/12 | 0.650 | 0.0168 | 0.0429 | +0.0082 | 0.0124 | 0.0176 | 0.0161 | 0.0172 | 0.00 of 50 |
| pi/8 | 0.354 | 0.0180 | 0.0406 | +0.0095 | 0.0227 | 0.0309 | 0.0387 | 0.0493 | 0.18 of 50 |

## H2: spectrum encoded with physical inputs, learned back

| angle | input strings | max error vs realised target | max error vs nominal | half-width | within interval (realised) | TV(learned, nominal target) |
|---|---|---|---|---|---|---|
| pi/16 | 5000 | 0.0044 | 0.0115 | 0.0102 | True | 0.0208 |
| pi/12 | 5000 | 0.0042 | 0.0130 | 0.0124 | True | 0.0158 |
| pi/8 | 5000 | 0.0154 | 0.0163 | 0.0227 | True | 0.0174 |

## H3: held-out parities on a fresh run

Root-mean-square z-score of prediction minus measurement. For the learned model the standard error combines measurement and prediction; the other columns use the measurement alone.

| angle | family | count | rms size | learned: rms z | max abs z | within 3 | learned, measurement error only | target: rms z | independent: rms z |
|---|---|---|---|---|---|---|---|---|---|
| pi/16 | pairs | 120 | 0.4435 | 0.81 | 3.18 | 0.99 | 0.98 | 2.14 | 7.65 |
| pi/16 | connected_3 | 18 | 0.3581 | 1.59 | 3.72 | 0.94 | 1.98 | 1.70 | 25.46 |
| pi/16 | connected_4 | 20 | 0.2620 | 1.51 | 2.59 | 1.00 | 1.76 | 2.00 | 24.89 |
| pi/16 | connected_6 | 29 | 0.1497 | 1.67 | 2.76 | 1.00 | 1.80 | 2.66 | 19.95 |
| pi/12 | pairs | 120 | 0.3800 | 0.78 | 1.97 | 1.00 | 0.93 | 1.51 | 10.09 |
| pi/12 | connected_3 | 18 | 0.3491 | 0.76 | 1.27 | 1.00 | 1.02 | 1.76 | 37.10 |
| pi/12 | connected_4 | 20 | 0.2611 | 0.98 | 1.93 | 1.00 | 1.23 | 1.51 | 35.47 |
| pi/12 | connected_6 | 29 | 0.1622 | 1.15 | 2.29 | 1.00 | 1.32 | 1.75 | 28.35 |
| pi/8 | pairs | 120 | 0.2157 | 0.97 | 2.96 | 1.00 | 1.14 | 1.57 | 12.82 |
| pi/8 | connected_3 | 18 | 0.2492 | 0.74 | 1.80 | 1.00 | 1.09 | 1.62 | 43.51 |
| pi/8 | connected_4 | 20 | 0.1823 | 0.71 | 1.58 | 1.00 | 0.99 | 1.82 | 36.48 |
| pi/8 | connected_6 | 29 | 0.1183 | 0.75 | 2.10 | 1.00 | 0.91 | 1.76 | 25.89 |

## H4: likelihood score (held-out NLL of device samples, nats per sample)

| angle | uniform | independent bits | injected flips only | target | learned | learned minus its own entropy | standard error |
|---|---|---|---|---|---|---|---|
| pi/16 | 11.090 | 7.284 | 7.129 | 7.161 | 7.103 | -0.0215 | 0.0114 |
| pi/12 | 11.090 | 7.923 | 7.664 | 7.666 | 7.646 | -0.0058 | 0.0112 |
| pi/8 | 11.090 | 9.455 | 9.076 | 9.073 | 9.068 | +0.0074 | 0.0093 |

Paired differences, model minus learned (nats per sample; standard error over input strings):

| angle | independent bits | injected flips only | target |
|---|---|---|---|
| pi/16 | +0.1808 +- 0.0051 | +0.0256 +- 0.0021 | +0.0574 +- 0.0038 |
| pi/12 | +0.2763 +- 0.0059 | +0.0175 +- 0.0018 | +0.0200 +- 0.0017 |
| pi/8 | +0.3871 +- 0.0071 | +0.0083 +- 0.0011 | +0.0056 +- 0.0007 |

## H5: closed-form circuit learning from pair ratios

Edges found 15 of 15, false edges 0, missed 0 (50000 samples). Smallest edge z-score 14.6, largest non-edge z-score 2.4.
Angle error: max 0.007701373550926038, rms 0.003990427452162393, fraction within three standard errors 1.0.
Occupations against injected flips composed with the H0 flip rates: max error 0.0115.

## Resources

550000 simulated shots in 7541 s (13.71 ms per shot on the main patch).
