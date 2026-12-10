# E24 - Encode and restore on fake IBM backends

_Generated 2026-11-16T01:28:04+00:00_

Known populations, couplings and geometry are encoded into the input flips and the circuit, run through `IBMBackend.dry_run` (Aer SamplerV2 with the fake backend's calibration-derived noise model and the real coupling map, the code path a QPU session uses) and recovered from the samples. Shots per run: 100000. Angles are swept; nothing is special about pi/8.

## Backend `FakeSherbrooke` (127 qubits)

Patch: 12 device qubits [60, 53, 59, 61, 41, 58, 40, 42, 71, 39, 43, 77], 11 native edges (tree: True), degrees [3, 2, 2, 1, 3, 2, 2, 2, 2, 1, 1, 1]; candidate region of 16 qubits, excluded (q_dev > 0.08): [62, 57, 72, 56]. Compiled pi/8 base circuit: 22 two-qubit gates, depth 46. Device runs: 32 in 4421 s.

### P1 Thermometry: angle dependence of the bare run

| theta | q_dev mean | q_dev max | D2 max | q(singles) vs q(pairs) max | TV(bare, ideal p0) | CI half-width max |
|---|---|---|---|---|---|---|
| pi/16 | 0.0322 | 0.0571 | 0.0266 | 0.0144 | 0.2674 | 0.0070 |
| pi/12 | 0.0324 | 0.0583 | 0.0264 | 0.0182 | 0.2643 | 0.0086 |
| pi/8 | 0.0309 | 0.0561 | 0.0253 | 0.0140 | 0.2575 | 0.0157 |
| pi/6 | 0.0274 | 0.0540 | 0.0372 | 0.0283 | 0.2556 | 0.0444 |

Largest spread of a qubit's q_dev across the four angles: 0.0312. Drift (repeated pi/8 bare run at the end): max |Δq_dev| = 0.0053 against a CI half-width of 0.0157.

### P2 Encode and restore a spectrum (compensated deployment, singleton inversion)

| theta | c_min | max\|q_hat - q*\| | rms | Hoeffding half-width (max) | max\|r_add_hat - r_add\| | TV(dev, learned) | TV(dev, target) | pairs: rms err vs fresh / SE | triples | 4-sets | ideal edge-pair rms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pi/16 | 0.789 | 0.0019 | 0.0011 | 0.0070 | 0.0020 | 0.0437 | 0.0442 | 4.2e-03 / 3.2e-03 | 1.1e-02 | 1.2e-02 | 0.498 |
| pi/12 | 0.650 | 0.0038 | 0.0017 | 0.0086 | 0.0043 | 0.0492 | 0.0511 | 4.3e-03 / 3.2e-03 | 8.9e-03 | 1.0e-02 | 0.422 |
| pi/8 | 0.354 | 0.0066 | 0.0035 | 0.0157 | 0.0068 | 0.0584 | 0.0597 | 4.1e-03 / 3.2e-03 | 6.7e-03 | 6.1e-03 | 0.304 |

Best angle for restoring the spectrum: pi/16 (smallest max error). The untrained parities are predicted from the learned q_hat and the ideal circuit and compared with a fresh device run with freshly drawn inputs; the last column is the size of the ideal edge-pair parities at the target, i.e. how much correlation the setting generates.

### P3 Encode and restore a register (populations and couplings at ten durations)

Tree edges [[0, 1], [0, 2], [0, 3], [1, 4], [2, 5], [4, 6], [4, 7], [5, 8], [6, 9], [7, 10], [8, 11]], encoded J in [3.7, 11.6] Hz, encoded r = [0.25, 0.3, 0.2, 0.28, 0.05, 0.03, 0.22, 0.04, 0.06, 0.02, 0.05, 0.03], 100000 shots at each of 10 durations; withheld [18, 50, 100] ms.

| route | max\|r_hat - r\| raw | corrected by rho_dev | rms r corrected | max\|J_hat - J\| (Hz) | rms J (Hz) | within 3 CR | chi2/pt | full rank | withheld pairs rms err vs fresh (per t) | direct SE | pairs in interval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| numpy | 0.0057 | 0.0057 | 0.0020 | 0.09 | 0.04 | 1.00 | 0.59 | True | 3.8e-03, 3.8e-03, 4.1e-03 | 3.2e-03 | 0.73, 0.64, 0.91 |
| device | 0.0224 | 0.0043 | 0.0018 | 0.09 | 0.05 | 1.00 | 0.74 | True | 2.7e-03, 4.3e-03, 2.3e-03 | 3.2e-03 | 0.73, 0.55, 0.91 |

Device split of the last duration run (direct circuits, post-processed): (28611, 71389). On the device the raw polarisations are the encoded ones times the device polarisation (flips compose); dividing by rho_dev from the pi/8 bare run restores the encoded values. The couplings are read from the modulation of the trajectories and need no correction.

### P4 Two-condition sensing on the device

Condition B = A + 0.05 on sites [0, 4, 8].

| theta | detected sites (95% bootstrap) | max err of Delta r on the sites | max \|Delta r_hat\| off the sites | LLR accuracy per batch size |
|---|---|---|---|---|
| pi/12 | [0, 4, 7, 8] | 0.0109 | 0.0128 | {'10': 0.534, '100': 0.6195, '1000': 0.78} |
| pi/8 | [0, 4, 6, 8] | 0.0200 | 0.0230 | {'10': 0.5185, '100': 0.546, '1000': 0.645} |

### P5 Restore the geometry (per-candidate maximum likelihood on P2 device samples)

theta = pi/12: winner `true` (true geometry wins: True); smallest excess NLL of a wrong candidate 985.0 nats.

| candidate | edges | excess NLL (nats) |
|---|---|---|
| true | 11 | 0.0 |
| plus_0-4 | 12 | 985.0 |
| minus_5-8 | 10 | 1132.3 |
| minus_4-6 | 10 | 1222.4 |
| minus_0-2 | 10 | 1294.2 |
| plus_2-3 | 12 | 1314.4 |
| plus_1-6 | 12 | 1320.0 |
| plus_1-2 | 12 | 1364.0 |
| minus_1-4 | 10 | 1381.7 |
| minus_2-5 | 10 | 1396.6 |
| minus_0-3 | 10 | 1410.6 |
| plus_5-11 | 12 | 1414.2 |
| minus_0-1 | 10 | 1454.8 |
| plus_4-10 | 12 | 1659.9 |
| minus_8-11 | 10 | 1765.9 |
| minus_4-7 | 10 | 2086.1 |
| minus_6-9 | 10 | 2128.6 |
| minus_7-10 | 10 | 4441.7 |
| random_tree_4 | 11 | 24873.5 |
| random_tree_1 | 11 | 25759.1 |
| random_tree_2 | 11 | 26647.2 |
| random_tree_0 | 11 | 27543.2 |
| random_tree_3 | 11 | 29119.5 |

theta = pi/8: winner `true` (true geometry wins: True); smallest excess NLL of a wrong candidate 1382.9 nats.

| candidate | edges | excess NLL (nats) |
|---|---|---|
| true | 11 | 0.0 |
| minus_1-4 | 10 | 1382.9 |
| plus_0-4 | 12 | 1405.4 |
| minus_0-1 | 10 | 1564.8 |
| plus_1-2 | 12 | 1831.1 |
| minus_0-2 | 10 | 1923.5 |
| plus_1-6 | 12 | 2038.7 |
| plus_4-10 | 12 | 2251.4 |
| minus_4-6 | 10 | 2254.6 |
| minus_4-7 | 10 | 2293.4 |
| minus_2-5 | 10 | 2655.4 |
| minus_0-3 | 10 | 2804.2 |
| plus_5-11 | 12 | 2905.5 |
| plus_2-3 | 12 | 2927.1 |
| minus_5-8 | 10 | 2956.3 |
| minus_8-11 | 10 | 4045.4 |
| minus_6-9 | 10 | 4510.7 |
| minus_7-10 | 10 | 5208.8 |
| random_tree_4 | 11 | 34136.1 |
| random_tree_0 | 11 | 35761.5 |
| random_tree_1 | 11 | 36409.8 |
| random_tree_2 | 11 | 39175.7 |
| random_tree_3 | 11 | 39849.4 |

### P6 Moment-level mitigation on the pi/8 bare run

| \|S\| | count | bias raw | rms raw | bias mitigated | rms mitigated | rms ideal size | mean amplification 1/prod rho_dev | direct SE |
|---|---|---|---|---|---|---|---|---|
| 1 | 12 | -0.0341 | 0.0385 | +0.0000 | 0.0000 | 0.5590 | 1.07 | 0.0032 |
| 2 | 21 | -0.0423 | 0.0469 | +0.0035 | 0.0069 | 0.4146 | 1.14 | 0.0032 |
| 3 | 12 | -0.0683 | 0.0702 | +0.0079 | 0.0125 | 0.4507 | 1.21 | 0.0032 |
| 4 | 14 | -0.0857 | 0.0896 | +0.0140 | 0.0185 | 0.4381 | 1.30 | 0.0032 |

## Backend `FakeTorino` (133 qubits)

Patch: 12 device qubits [43, 44, 35, 45, 25, 46, 24, 26, 47, 55, 23, 27], 11 native edges (tree: True), degrees [1, 3, 2, 2, 3, 3, 2, 2, 1, 1, 1, 1]; candidate region of 16 qubits, excluded (q_dev > 0.08): [59, 58, 57, 42, 53, 41]. Compiled pi/8 base circuit: 22 two-qubit gates, depth 63. Device runs: 32 in 6594 s.

### P1 Thermometry: angle dependence of the bare run

| theta | q_dev mean | q_dev max | D2 max | q(singles) vs q(pairs) max | TV(bare, ideal p0) | CI half-width max |
|---|---|---|---|---|---|---|
| pi/16 | 0.0490 | 0.1256 | 0.0247 | 0.0251 | 0.4013 | 0.0070 |
| pi/12 | 0.0498 | 0.1300 | 0.0291 | 0.0245 | 0.3974 | 0.0086 |
| pi/8 | 0.0492 | 0.1219 | 0.0333 | 0.0322 | 0.3789 | 0.0157 |
| pi/6 | 0.0497 | 0.1307 | 0.0653 | 0.0468 | 0.3592 | 0.0444 |

Largest spread of a qubit's q_dev across the four angles: 0.0156. Drift (repeated pi/8 bare run at the end): max |Δq_dev| = 0.0181 against a CI half-width of 0.0157.

### P2 Encode and restore a spectrum (compensated deployment, singleton inversion)

| theta | c_min | max\|q_hat - q*\| | rms | Hoeffding half-width (max) | max\|r_add_hat - r_add\| | TV(dev, learned) | TV(dev, target) | pairs: rms err vs fresh / SE | triples | 4-sets | ideal edge-pair rms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pi/16 | 0.789 | 0.0044 | 0.0021 | 0.0070 | 0.0059 | 0.0474 | 0.0466 | 4.4e-03 / 3.2e-03 | 1.0e-02 | 9.9e-03 | 0.408 |
| pi/12 | 0.650 | 0.0033 | 0.0022 | 0.0086 | 0.0036 | 0.0510 | 0.0533 | 4.2e-03 / 3.2e-03 | 6.0e-03 | 4.1e-03 | 0.357 |
| pi/8 | 0.354 | 0.0110 | 0.0048 | 0.0157 | 0.0144 | 0.0619 | 0.0627 | 3.2e-03 / 3.2e-03 | 5.9e-03 | 6.2e-03 | 0.232 |

Best angle for restoring the spectrum: pi/12 (smallest max error). The untrained parities are predicted from the learned q_hat and the ideal circuit and compared with a fresh device run with freshly drawn inputs; the last column is the size of the ideal edge-pair parities at the target, i.e. how much correlation the setting generates.

### P3 Encode and restore a register (populations and couplings at ten durations)

Tree edges [[0, 1], [1, 2], [1, 3], [2, 4], [3, 5], [4, 6], [4, 7], [5, 8], [5, 9], [6, 10], [7, 11]], encoded J in [3.7, 11.6] Hz, encoded r = [0.25, 0.3, 0.2, 0.28, 0.05, 0.03, 0.22, 0.04, 0.06, 0.02, 0.05, 0.03], 100000 shots at each of 10 durations; withheld [18, 50, 100] ms.

| route | max\|r_hat - r\| raw | corrected by rho_dev | rms r corrected | max\|J_hat - J\| (Hz) | rms J (Hz) | within 3 CR | chi2/pt | full rank | withheld pairs rms err vs fresh (per t) | direct SE | pairs in interval |
|---|---|---|---|---|---|---|---|---|---|---|---|
| numpy | 0.0047 | 0.0047 | 0.0020 | 0.11 | 0.05 | 1.00 | 0.72 | True | 3.9e-03, 2.2e-03, 3.4e-03 | 3.2e-03 | 0.64, 0.91, 0.82 |
| device | 0.0214 | 0.0052 | 0.0023 | 0.20 | 0.09 | 1.00 | 0.75 | True | 2.9e-03, 2.3e-03, 2.9e-03 | 3.2e-03 | 0.73, 0.91, 0.73 |

Device split of the last duration run (direct circuits, post-processed): (28611, 71389). On the device the raw polarisations are the encoded ones times the device polarisation (flips compose); dividing by rho_dev from the pi/8 bare run restores the encoded values. The couplings are read from the modulation of the trajectories and need no correction.

### P4 Two-condition sensing on the device

Condition B = A + 0.05 on sites [0, 4, 8].

| theta | detected sites (95% bootstrap) | max err of Delta r on the sites | max \|Delta r_hat\| off the sites | LLR accuracy per batch size |
|---|---|---|---|---|
| pi/12 | [0, 4, 6, 7, 8] | 0.0133 | 0.0144 | {'10': 0.5396, '100': 0.611, '1000': 0.83} |
| pi/8 | [0, 4, 8] | 0.0108 | 0.0149 | {'10': 0.52705, '100': 0.6025, '1000': 0.8} |

### P5 Restore the geometry (per-candidate maximum likelihood on P2 device samples)

theta = pi/12: winner `true` (true geometry wins: True); smallest excess NLL of a wrong candidate 662.1 nats.

| candidate | edges | excess NLL (nats) |
|---|---|---|
| true | 11 | 0.0 |
| plus_1-5 | 12 | 662.1 |
| minus_1-2 | 10 | 671.3 |
| minus_2-4 | 10 | 686.8 |
| minus_4-7 | 10 | 770.9 |
| minus_4-6 | 10 | 818.5 |
| plus_2-6 | 12 | 848.7 |
| minus_1-3 | 10 | 919.8 |
| plus_0-2 | 12 | 978.2 |
| minus_0-1 | 10 | 986.0 |
| plus_6-7 | 12 | 995.2 |
| plus_4-11 | 12 | 1008.7 |
| minus_3-5 | 10 | 1066.5 |
| minus_5-8 | 10 | 1149.9 |
| plus_3-8 | 12 | 1185.7 |
| minus_6-10 | 10 | 1387.9 |
| minus_7-11 | 10 | 1442.9 |
| minus_5-9 | 10 | 1506.2 |
| random_tree_1 | 11 | 13161.5 |
| random_tree_4 | 11 | 15126.8 |
| random_tree_2 | 11 | 15661.2 |
| random_tree_3 | 11 | 16207.8 |
| random_tree_0 | 11 | 17538.4 |

theta = pi/8: winner `true` (true geometry wins: True); smallest excess NLL of a wrong candidate 888.4 nats.

| candidate | edges | excess NLL (nats) |
|---|---|---|
| true | 11 | 0.0 |
| minus_2-4 | 10 | 888.4 |
| minus_4-7 | 10 | 915.6 |
| minus_4-6 | 10 | 919.8 |
| plus_1-5 | 12 | 1006.3 |
| minus_1-3 | 10 | 1162.5 |
| minus_1-2 | 10 | 1171.8 |
| minus_3-5 | 10 | 1190.2 |
| plus_4-11 | 12 | 1461.8 |
| plus_2-6 | 12 | 1483.2 |
| plus_6-7 | 12 | 1486.1 |
| minus_5-8 | 10 | 1660.5 |
| minus_0-1 | 10 | 1701.4 |
| plus_3-8 | 12 | 1878.5 |
| minus_5-9 | 10 | 1945.4 |
| plus_0-2 | 12 | 2022.2 |
| minus_6-10 | 10 | 2392.5 |
| minus_7-11 | 10 | 2626.3 |
| random_tree_1 | 11 | 16692.8 |
| random_tree_4 | 11 | 20170.9 |
| random_tree_2 | 11 | 20220.5 |
| random_tree_3 | 11 | 21994.6 |
| random_tree_0 | 11 | 24073.9 |

### P6 Moment-level mitigation on the pi/8 bare run

| \|S\| | count | bias raw | rms raw | bias mitigated | rms mitigated | rms ideal size | mean amplification 1/prod rho_dev | direct SE |
|---|---|---|---|---|---|---|---|---|
| 1 | 12 | -0.0506 | 0.0621 | +0.0000 | 0.0000 | 0.5683 | 1.12 | 0.0032 |
| 2 | 21 | -0.0660 | 0.0779 | +0.0030 | 0.0074 | 0.3981 | 1.24 | 0.0032 |
| 3 | 13 | -0.1116 | 0.1219 | +0.0116 | 0.0158 | 0.4494 | 1.42 | 0.0032 |
| 4 | 15 | -0.1343 | 0.1470 | +0.0147 | 0.0186 | 0.4183 | 1.60 | 0.0032 |
