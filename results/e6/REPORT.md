# E6 - Noisy-simulator (Aer) diagnostics report

_Generated 2026-10-17T19:29:53+00:00_

Scope: experiment, on the Aer simulator. Diagnostics only -- no TV claims. QPU runs are additive (IBMBackend skeleton present).

## E6a - Device thermometry

  | profile | q_dev (mean) | betaE (mean) | D2 max | singles-vs-pairs | X-type? |
  |---|---|---|---|---|---|
  | x_type | 0.0197 | 3.910 | 0.0146 | 0.0062 | yes |
  | full | 0.0342 | 6.817 | 0.1221 | 0.0634 | NO (non-X detected) |

The X-type profile is D2-consistent (prep+readout flips recovered as one effective spectrum); the full profile (2q depolarizing + ZZ miscalibration) **fails D2** -- reported as 'non-X noise detected' (diagnostic D2 of section 6).

## E6b - Compensated deployment

  | profile | q_tgt (mean) | q_eff (mean) | max|q_eff - q_tgt| | added flip (mean) |
  |---|---|---|---|---|
  | x_type | 0.0497 | 0.0492 | 0.0054 | 0.0312 |
  | full | 0.0642 | 0.0587 | 0.0210 | 0.0324 |

Added input flips r_i = (q_tgt - q_dev)/(1 - 2 q_dev) bring the effective spectrum to q_tgt (valid since q_tgt >= q_dev componentwise).

## E6c - Quantum-prepared vs post-processed

- x_type: M=20000, split (circuit, post-processed) = (20000, 0); singleton max dev = 0.0278, pair max dev = 0.0138 (5-sigma = 0.0354). Agreement within CI: yes.
- full: M=20000, split (circuit, post-processed) = (20000, 0); singleton max dev = 0.0263, pair max dev = 0.0238 (5-sigma = 0.0354). Agreement within CI: yes.

Direct hardware-style test of `[U, X_i] = 0` under noise: preparing X^y on the device then U agrees with base samples XOR y.

## E6e - Flag-encoded channel (r=3, 8 logical sites)

- physical rho recovered from same-site flag pairs: est mean 0.7999 vs true 0.8000 (max abs err 0.0017).
- decoded logical error = 0.0280, predicted p_fail = 0.0280, RW bound = 0.2160 (error <= bound: yes).

## E6d - Polarisation restoration (analytic)

Post-processing can only *increase* q (lower polarisation): added flips give rho_eff = rho_dev * (1 - 2 r) <= rho_dev. A target with rho_tgt > rho_dev on any site is infeasible by classical post-processing and requires a genuinely lower-noise run (readout mitigation / error suppression). Feasibility condition: q_tgt >= q_dev componentwise.

## Figures

### E6a: D2 by noise profile

![E6a: D2 by noise profile](figures/d2_profiles.png)

### E6b: compensated deployment

![E6b: compensated deployment](figures/compensation.png)
