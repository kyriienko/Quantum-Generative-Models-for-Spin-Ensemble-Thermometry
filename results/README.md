# Stored output of the numerical experiments

Each script `experiments/eNN_*.py` writes to `results/eNN/`. Every folder holds JSON or NPZ
files with the numbers, and, for the earlier experiments (`e0` to `e25`), a `REPORT.md` that the script writes from them (tables, pass or
fail of its checks). The later experiments (`e26` onward) store the numbers and, where there is one, `tables.md`. The parameters of an experiment are in `configs/eNN.yaml` where the
experiment has one; seeds are fixed in the scripts. Run from the repository root:
`python experiments/e1_pipeline.py`.

| Folder | Script | What was calculated | Paper |
|---|---|---|---|
| `e0` | `e0_moment_gate.py` | Base parity averages of the bare circuit by exact enumeration and by the cut-term formula, for lattice, heavy-hex and Clifford circuits | Numerical checks; coefficients of parity averages |
| `e1` | `e1_pipeline.py` | End-to-end learning on exact instances (3 x 4, 4 x 4, heavy hex of 16 qubits): total variation distance and bounds against training size | Learning curves and exact validation |
| `e3` | `e3_phase_diagram.py` | Distance of the model to the uniform distribution against occupation, for the pi/8 lattice and the Clifford circuit | Which circuits can be learned |
| `e4` | `e4_competitors.py` | Distance of cheap classical surrogates to the model against occupation | same |
| `e5` | `e5_strip.py` | Exact validation on strips of width 4 and length 8 and 16 by the transfer matrix | Learning curves and exact validation |
| `e6` | `e6_aer.py` | Noisy-simulator diagnostics: flip rates, consistency statistic | Deployment on a noisy processor |
| `e7` | `e7_untrained_correlations.py` | Parity averages of sets that the fit never saw, predicted and exact, and the deployed error | Correlations the fit never saw; deployment |
| `e9` | `e9_sparse_regimeL.py` | The sparse family at low temperature | Sparse ensemble |
| `e12` | `e12_hardware_dryrun.py` | The protocol on a fake processor, with a selected and an unselected patch | Deployment |
| `e20` | `e20_molecular.py` | Populations and couplings of a molecular register learned from projective bitstrings (12 and 60 spins) | Molecular register |
| `e21` | `e21_sensing.py` | Registers with unknown connectivity | same |
| `e24` | `e24_fake_hardware.py` | Encoding and restoring a spectrum and a register on fake Sherbrooke and Torino processors | Noisy simulation at small scale |
| `e25` | `e25_rehearsal.py` | The same on a 16-qubit region of a fake Fez processor | same |
| `e26` | `e26_hardness_scaling.py`, `e26_report.py` | Cost drivers of classical samplers against size | What classical sampling costs |
| `e27` | `e27_boundary_entropy.py` | Entanglement of the boundary column in a row sweep | same |
| `e28` | `e28_mps_cost.py` | Entanglement across the best cut of matrix-product simulation, 20 to 100 qubits | same |
| `e32` | `e32_sampling_cost.py`, `e32_contraction_cost.py`, `e32_pilot.py`, `e32_check_ext.py` | Operations per exact sample on random regular graphs | same |
| `e33` | `e33_run_graph_longrange.py` | The 100-qubit graph that was run, with random long-range edges added | same; designed graph |
| `e34` to `e40` | `e34_structure_check.py`, `e35_detection_vs_truncation.py`, `e36_learning_from_checks.py`, `e37_encoded_lattice.py`, `e39_error_model.py`, `e39_zero_angle_checks.py`, `e40_flagged_clifford_lattice.py` | Flag qubits: structure of the parities, learning from flag parities, the lattice with Clifford entanglers, error model; `e39/zero_angle.json` uses the processor runs of `hardware_runs/results` | Flag qubits appendix |
| `e41` | `e41_spoofers.py`, `e41_lowq.py`, `e41_longfit.py`, `e41_*` | Classical samplers fitted to low-order correlations (Bayesian networks, mixtures of products): distances against size, degree and occupation | Classical samplers fitted to low-order correlations |
| `phase1` | `experiments/phase1/*.py` | Closed sets on lattices (smallest closed set has size `L`), the collision bound and the anticoncentration of the sparse family (text output) | Numerical checks; sparse ensemble |

## Repeating an experiment

Every script fixes its seeds, and a second run gives the same numbers. The stored output of `e1`, `e5` and `e7`
was produced with the seeds fixed in this way (an earlier version seeded each instance with Python's `hash()` of a
string, which changes from one run to the next, and its output was replaced), so a rerun of these three reproduces the
stored files and the figures drawn from them. The other experiments were rerun and agree with the stored files to
machine precision. The exception is `e12`, which is only statistically reproducible: the qubits chosen by thermometry
(`dryrun.json`) change from run to run, because several candidates lie close to the exclusion threshold, so its
numbers vary within the spread quoted in the paper. `dryrun_unselected_patch.json` uses fixed qubits and reproduces exactly.

## What is not stored

Files that are large and regenerate exactly from the seed are not kept:

* per-instance files of `e26` (`inst/`), `e41` (`inst/`, `lowq/`): the summaries (`summary.npz`,
  `lowq_summary.npz`, `tables.md`) are stored, and `e26_hardness_scaling.py`,
  `e41_spoofers.py` and `e41_lowq.py` write the per-instance files again;
* the sampled bitstrings of the noisy-simulator runs of `e24` and `e25`
  (`samples_*.npz`); the JSON files hold everything computed from them.

## Reading the files

* `e1/<geometry>/<regime>.json`: the instance (`n`, visibility `c_min`, checks of the exact inversion) and,
  for each training size in `per_M`, the mean and largest total variation distance, the root-mean-square
  error of the occupations, the L1 error and the certified bound.
* `e5/strip_<w>x<L>.json`: one strip, with the relative entropy `kl` (and its interval `kl_ci`) of the learned
  model against the target from the transfer matrix, and the largest block distance.
* `e7/*.json`: for each training size, the error of the predicted parity averages of the held-out families
  (`pairs`, `connected_3`, ...) for each model, with the true values in `true_moments`.
* `e24/e24_<backend>.json`: the patch of the processor, then for each angle the device occupations, learned
  and encoded occupations, the encoded and recovered couplings, and the bootstrap intervals.
* `e32/sampling.json`: one row per random regular graph (`n` qubits, degree `d`): the logarithm (base 2) of the
  operations for one amplitude (`log2_amp`) and for one exact sample (`log2_sample`).
* `e41/summary.npz`: medians over circuits, with keys `<quantity>/<occupation>/<family>/<sampler>/n<size>`
  (families `L1` square lattice, `R3` to `R12` random regular graphs of that degree); `tables.md` shows the same
  as tables.

Each `REPORT.md` states the parameters of its experiment and how to read its tables. Plots are not stored; the figures of
the paper are drawn from these files by `figure_scripts/`.
