# E12 - Hardware dry run on a fake IBM backend

_Generated 2026-10-18T16:45:43+00:00_

Scope: Training and deployment on `FakeSherbrooke` (127 qubits, calibration-derived Aer noise model) through `IBMBackend` + SamplerV2, the code path a QPU session uses. Patch: 12 device qubits [40, 39, 41, 33, 38, 42, 53, 20, 37, 43, 60, 19], 11 native edges (no routing), c_min = 0.2500. Compiled base circuit: 22 two-qubit gates, depth 41 (ops {'rz': 80, 'sx': 61, 'ecr': 22, 'measure': 12, 'x': 11, 'barrier': 1}).

## Patch selection by thermometry

- Candidate region of 16 device qubits read with one bare run; per-qubit q_dev max 0.500; qubits with q_dev > 0.08 excluded: [58, 62, 57, 72, 56]. The 12-qubit patch is then grown from the best remaining qubit.

## Thermometry (bare run)

- q_dev mean 0.0380, max 0.0596; D2 max 0.0294; |q_singles - q_pairs| max 0.0096; TV(bare, ideal p_0) = 0.1177; 10 s for 100000 shots.

## Stage A: classical training on synthetic records

- Training error (exact) TV(p_q̂, p_q*) = 0.0046; parameter L1 = 0.0314; empirical-TV floor at 100000 shots = 0.0687.

## Stage B: deployment and the error triangle

| deployment | added flip mean | TV(device, p_q̂) | TV(device, p_q*) | singles max dev | circuit / post-processed shots |
|---|---|---|---|---|---|
| naive | 0.0944 | 0.0901 | 0.0885 | 0.0527 | (96235, 3765) |
| compensated | 0.0612 | 0.0694 | 0.0690 | 0.0123 | (99629, 371) |

Compensation feasible (q̂ ≥ q_dev componentwise): False.

## Direct preparation versus base-run XOR

- singleton max dev 0.0100, edge-pair max dev 0.0092, 5σ = 0.0224: agree = True.

## Drift (repeated bare run)

- max |q_dev(repeat) − q_dev| = 0.0065 against a CI half-width of 0.0209.