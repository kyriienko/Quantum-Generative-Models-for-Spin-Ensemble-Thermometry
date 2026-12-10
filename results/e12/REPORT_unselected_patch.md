# E12 - Hardware dry run on a fake IBM backend

_Generated 2026-10-18T14:07:24+00:00_

Scope: Training and deployment on `FakeSherbrooke` (127 qubits, calibration-derived Aer noise model) through `IBMBackend` + SamplerV2, the code path a QPU session uses. Patch: 12 device qubits [60, 53, 59, 61, 41, 58, 62, 40, 42, 57, 71, 63], 11 native edges (no routing), c_min = 0.2500. Compiled base circuit: 22 two-qubit gates, depth 43 (ops {'rz': 78, 'sx': 62, 'ecr': 22, 'measure': 12, 'x': 11, 'barrier': 1}).

## Thermometry (bare run)

- q_dev mean 0.0581, max 0.2620; D2 max 0.0661; |q_singles - q_pairs| max 0.0432; TV(bare, ideal p_0) = 0.2195; 1 s for 50000 shots.

## Stage A: classical training on synthetic records

- Training error (exact) TV(p_q̂, p_q*) = 0.0046; parameter L1 = 0.0313; empirical-TV floor at 50000 shots = 0.0940.

## Stage B: deployment and the error triangle

| deployment | added flip mean | TV(device, p_q̂) | TV(device, p_q*) | singles max dev | circuit / post-processed shots |
|---|---|---|---|---|---|
| naive | 0.0948 | 0.1562 | 0.1550 | 0.1891 | (48122, 1878) |
| compensated | 0.0517 | 0.1288 | 0.1280 | 0.1381 | (49951, 49) |

Compensation feasible (q̂ ≥ q_dev componentwise): False.

## Direct preparation versus base-run XOR

- singleton max dev 0.0137, edge-pair max dev 0.0163, 5σ = 0.0316: agree = True.

## Drift (repeated bare run)

- max |q_dev(repeat) − q_dev| = 0.0170 against a CI half-width of 0.0296.