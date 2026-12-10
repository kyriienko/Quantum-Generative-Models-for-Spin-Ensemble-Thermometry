# Plotted numbers (`.npz`)

Every figure is drawn from the arrays in this folder and from nothing else. Each file holds
the flat dictionary returned by the `compute()` function of the script named below; the
function `figstyle.cached` loads the file when it exists and calls `compute()` only when it
is missing or the script is run with `--recompute`. Open a file with
`numpy.load(path)`; `.files` lists the array names.

Three kinds of file:

* **From scratch.** The script draws the target, the training strings and the models itself,
  with fixed seeds, using only the `iqpgibbs` package. Nothing is read from other folders.
  The numbers are what the code computed.
* **From stored results.** The script reads JSON files of `results/` (written by the scripts of
  `experiments/`) and reshapes them. `--recompute` rebuilds the file in seconds and gives the
  stored arrays exactly.
* **From processor data.** The script reads the measured averages of `hardware_runs/results/`
  and recomputes occupations, couplings and errors from them. `--recompute` rebuilds the file in
  under a minute and gives the stored arrays exactly. Nothing measured is stored here that is
  not in `hardware_runs/results/`.

Units: relative entropies are stored in nats (natural logarithm) and drawn in bits;
`tv` is the total variation distance; `c` is the visibility (the bare-circuit value of
the single-qubit average, `c_j = cos(2 phi_j) prod cos(2 theta_jk)`); `q` is an occupation; `m`
is a measured or sampled average of Z.

## From scratch

| File(s) | Script | Run time | Content |
|---|---|---|---|
| `fig2_<L>x<L>_<angle>.npz` (6 files; `L` = 4, 6, 8; angle `pi8` or `pi16`) | `make_fig2_training.py` | about 2 h in all | Closed-form training on a square lattice. `q_true` (target occupations), `c` (visibilities), `M_check` (training sizes), `m_check` (single-qubit averages of M samples at each size, cumulative), `coords`, `edges`, `theta`, `phi`. `M_nll`, `kl`, `kl_se`: relative entropy of target to learned model at four sizes and its standard error. 4x4: exact sum over all outcomes (`kl_se` = 0). 6x6 and 8x8: mean over held-out strings, with the raw `logp_true` (shape K) and `logp_hat` (shape 4 x K) per string. The learned occupations are not stored: they are `0.5 (1 - m_check / c)` clipped to [1e-4, 0.5]. |
| `fig2_tv_4x4_<angle>.npz` | `make_fig2_training.py` | seconds | Exact total variation distance `tv` of target and learned model on the 4x4 lattice at every training size, with the two bounds of Eq. (6): `lower` = max_j abs(c_j) abs(dq_j), `upper` = sum_j abs(dq_j). Computed from `fig2_4x4_*.npz`. |
| `fig3_n20_M<M>.npz` (M = 10^2 to 10^6) | `make_fig3_baselines.py` | hours | One 4x5 lattice target and training size M. For each model (`ours`, `mmd_q`, `iqp_graph`, `iqp_all`, `maxent`, `made`, `flow`): `kl_*` (exact relative entropy), `tv_*`, `ord_*` (error of the parity averages by order 0 to 20), `sec_*` (training time). `hist_iqp_*` (loss history), `ord_signal` (size of the parities by order), `q_true`. |
| `fig3_size_<L>.npz` (L = 4, 6, 8) | `make_fig3_baselines.py` | hours | Same models on an L x L lattice at M = 10^4. Exact for L = 4, held-out strings with the exact target likelihood for L = 6, 8. |
| `fig3r_*.npz` (60 files) | `fig3_rerun.py` | many hours | Long reruns for Fig. 3. `iqp_n<n>_M<M>_s<seed>`: the IQP baseline trained on the exact squared MMD with Adam, one file per seed (`kl`, `tv`, `ord`, loss history `hist`, learned `theta`, `phi`, `anc`). `grid_made_*`, `grid_flow_*`: hyperparameter grids for the neural baselines with validation scores. `best_n20_M*`: selected settings at the other sizes. `inst_n20_i*`: further targets. `timing`: timings measured alone on an idle machine. |
| `fig3s_*.npz` | `make_fig3_spoofers.py` | hours | Classical spoofers fitted to the parities of the trained model (Bayesian network with 8 parents `bn8`, mixture of products `mix`): `kl_*`, `klmodel_*` (relative entropy to the trained model), `tv_*`, `ord_*`, `sec_*`. |
| `fig4_collision_large.npz` | `make_fig4_circuits.py` | minutes | `lnZ[n, theta]`: logarithm of the collision sum Z_0 = 2^n sum_x p_0(x)^2 for the bare circuit on square lattices with `n` qubits (exact, by the row sweep of `iqpgibbs.sweep.collision_log`). |
| `fig4_visibility.npz` | `make_fig4_circuits.py` | seconds | `m[theta, qubit]`: single-qubit averages estimated from M samples of the bare 4x4 circuit; `c`: the closed form. |
| `fig6_register.npz`, `fig6_register_square.npz` | `make_fig6_register.py` | about 1 min | Simulated register experiment (12-spin tree and 4x4 lattice): `m1[t, j]`, `m2[t, j, k]` (single-qubit and pair averages at 40 times, finite shots), `withheld` (times left out of the fit), true and fitted couplings `g_true`, `g_fit` and polarizations `r_true`, `r_fit`, `chi2`. |
| `figA_thermometry.npz` | `make_figA_thermometry.py` | seconds | Analytic curves only: occupation against splitting and temperature (`occ`), number of strings for 10 % temperature accuracy (`M_c*`), probe curves (`probe_rho*`). |

## From stored results (`results/`)

| File | Script | Source | Content |
|---|---|---|---|
| `figA_learning.npz` | `make_figA_validation.py` | `results/e1`, `e5` | Mean and largest total variation distance of the learned model against the training size on exact instances of 12 and 16 qubits; relative entropy on strips. |
| `figA_heldout.npz` | `make_figA_validation.py` | `results/e7` | True and predicted parity averages of sets the fit never saw (pairs, connected sets of 3, 6, 8 qubits) for four models, square and heavy-hex lattices, and the root-mean-square error of each. Prefix `sq_`, `hh_`. |
| `figA_sparse.npz` | `make_figA_validation.py` | `results/phase1/p1b_anticoncentration.txt`, `results/e9` | `curve_<gamma>`, `zoom_<gamma>`: the analytic bound `alpha_formula(n, gamma ln n / n)` for four exponents (evaluated by the script, no data read). `mc`: Monte Carlo estimates of Z_0 per row (gamma, n, mean, standard error, min, max, seeds). `inst_n`, `inst_tv`: total variation distance of the learned model on sampled instances at the training sizes `Ms`. |
| `figA_deployment.npz` | `make_figA_validation.py` | `results/e6`, `e7`, `e12` | Total variation distance of generation under noise for four settings (two simulated noise profiles from `e6`/`e7`, two dry runs on a fake processor from `e12`, one with an unselected patch): `naive` (no compensation), `comp` (compensated), `floors` (sampling floor), `d2` (largest consistency statistic of the thermometry). |
| `figA_hardware.npz` | `make_figA_validation.py` | `results/e24` | Noisy-simulator study (prefixes `sh_` Sherbrooke, `to_` Torino): errors and half-widths of learned occupations, recovered minus encoded couplings, polarizations before and after the correction, shifts with bootstrap intervals. |
| `figA_molecular.npz`, `figA_tree60.npz`, `figA_shots.npz` | `make_figA_validation.py` | `results/e20` | Register fits: true, fitted and bounded polarizations and couplings on the 12-spin tree; the 60-spin tree with predicted and true pair averages; accuracy against shots for three coupling scales. |
| `figA_contraction.npz` | `make_figA_contraction.py` | `results/e32/sampling.json` | Mean and spread of the logarithm of the operations per exact sample, by degree and size, with the fits. |
| `figA_cost.npz` | `make_figA_cost.py` | `results/e27`, `e28` | Entanglement of the boundary column in a sweep sampler, of the best qubit ordering, and treewidth bounds, as medians over instances. |
| `figA_lowq.npz` | `make_figA_lowq.py` | `results/e41/lowq_summary.npz` | Distances of classical samplers at low occupation, as aggregates (keys `quantity/family/n/q/setting`; values are medians and counts). Per-circuit files are not stored. |
| `figA_spoofers.npz` | `make_figA_spoofers.py` | `results/e41` | Same for the main spoofer study. Per-circuit files are not stored; `experiments/e41_spoofers.py` regenerates them. |
| `figA_rungraph.npz` | `make_figA_rungraph.py` | `hardware_runs/results/batch28_*`, `design_G.json`, `results/e32`, `e33` | Occupations of the 100-qubit designed graph and the cost of exact sampling when long-range edges are added. |

## From processor data (`hardware_runs/results/`)

| File | Script | Source | Content |
|---|---|---|---|
| `fig5_phoenix_run.npz` | `make_fig5_device.py` | `batch8`, `batch9` | The 102-qubit run: for each arm (`raw`, `mitigated`), the device occupation `q_dev_*`, learned occupations `learned_*`, realised targets `real_*`, confidence half-widths `half_*`, measured and predicted held-out parities `par_meas_*`, `par_pred_*`, and the graph. The script checks them against the summary stored with the run. |
| `fig6_dynamics.npz` | `make_fig6_dynamics.py` | `batch31_chicago_TH` | Single-qubit averages `m1[qubit, time]` with errors `e1`, the fit (`pred`, `pred_fine`), the learned couplings `th` and the programmed ones `th_set`, the occupations `q`. |
| `fig7_thermometry.npz` | `make_fig7_thermometry.py` | `batch29`, `batch30`, `batch31_*`, `design_T.json` | Dynamics of the designed graph (`G_*`), prepared occupations read while interacting (`B_*`, `BT_*`), uncoupled readings and the preparation-and-readout floor (`C_*`), the gradient on the 120-qubit lattice (`L_*`), uniform and heterogeneous couplings (`U_*`, `H_*`), and the device layout. |

## What is and is not recoverable

* The arrays above are enough to redraw every figure and to recompute every number quoted
  from it.
* `--recompute` of "from stored results" and "from processor data" files reproduces the stored
  arrays exactly (checked on 10 Dec 2026).
* The two files built from the study of classical samplers (`figA_spoofers.npz`,
  `figA_lowq.npz`) hold aggregates only. The per-circuit files they came from were large and
  are not stored; run `experiments/e41_spoofers.py` and `experiments/e41_lowq.py`, then `--recompute`.
* The training strings of `fig2_*`, `fig3_*` are not stored, only the statistics derived from them
  (single-qubit averages, held-out likelihoods). They are regenerated exactly from the seeds
  by `--recompute`.
* Measured bitstrings of the processor runs were never stored; only the parity averages that
  the protocol needs (`hardware_runs/README.md`).
