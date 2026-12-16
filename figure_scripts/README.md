# Figure scripts

One script per figure of the paper that shows numbers. Each script has a `compute()` that
produces the plotted arrays and stores them in `data/<name>.npz`, and then draws one plain plot
per dependence from them (default matplotlib style, no annotations). The plots are for checking
the content, not for reproducing the look of the paper; `figstyle.py` only provides the
cache of the arrays and the PNG writer. The diagrams and sketches of the paper (workflow,
circuits, platforms) have no script here. The file names of the scripts keep the figure numbers of
an earlier draft; the column Figure gives the numbers of the paper (`paper/Fig*.pdf`).

```
cd figure_scripts
python make_fig2_training.py              # draws figures/fig2_training.png from data/*.npz
python make_fig2_training.py --recompute  # rebuilds the arrays first
```

Without `--recompute` a script only reads `data/`, so every figure can be drawn in seconds.
`data/README.md` states for each array file what was calculated, by which script, from what, and
what can be restored from it.

| Script | Figure | Arrays | Rebuilt from | Run time of `--recompute` |
|---|---|---|---|---|
| `make_fig2_training.py` | 2: closed-form training on lattices of 16, 36 and 64 qubits | `fig2_*` | nothing (seeds) | 2 h |
| `make_fig3_baselines.py` | 8: against other generative models | `fig3_*`, `fig3r_*`, `fig3s_*` | nothing (seeds) | hours |
| `make_fig3c_average.py` | 8(c): closed-form points of the size panel, averaged over 20 training sets (5 at 64 qubits) | `fig3c_average` | `fig3_size_*`, `fig3_n20_M10000` | 1 h (64 qubits: 20 min per set) |
| `fig3_rerun.py` | 8: seeds of the IQP baseline, tuned neural baselines, timings | `fig3r_*` | nothing (seeds) | many hours; resumes after interruption |
| `make_fig3_spoofers.py` | 8(d): classical samplers fitted to the trained model | `fig3s_*` | nothing (seeds) | hours (`--part n20_M10000`) |
| `make_fig4_circuits.py` | 3: visibility and collision rate | `fig4_*` | nothing | minutes |
| `make_fig5_device.py` | 4 and 10: the 102-qubit run | `fig5_phoenix_run` | `hardware_runs/results/batch8`, `batch9` | seconds |
| `make_fig6_dynamics.py` | 5: dynamics and couplings on 100 qubits | `fig6_dynamics` | `batch31_chicago_TH` | seconds |
| `make_fig7_thermometry.py` | 11 and S9: thermometry on 100 qubits | `fig7_*` | `batch26`, `batch28` to `batch31`, `design_T.json` | seconds |
| `make_fig6_register.py` | S6: register simulation | `fig6_register*` | nothing (seeds) | 1 min |
| `make_figA_validation.py` | 9: learning curves; 7: held-out parities; S1: sparse family; S7: deployment under noise; S8: fake-processor study; S3 to S5: registers; 16: window of the surrogates | `figA_learning`, `heldout`, `sparse`, `deployment`, `hardware`, `molecular`, `tree60`, `shots` | `results/e1, e3, e4, e5, e6, e7, e9, e12, e20, e24, phase1` | seconds |
| `make_figA_contraction.py` | 15: cost of exact sampling | `figA_contraction` | `results/e32` | seconds |
| `make_figA_cost.py` | 14: boundary entropy, treewidth | `figA_cost` | `results/e27`, `e28` | seconds |
| `make_figA_rungraph.py` | 12: the designed graph and the step to hard graphs | `figA_rungraph` | `batch28`, `design_G.json`, `results/e32`, `e33` | seconds |
| `make_figA_spoofers.py`, `make_figA_lowq.py` | 17 and 18: classical samplers fitted to low-order correlations | `figA_spoofers`, `figA_lowq` | `results/e41` (aggregates only; see `data/README.md`) | seconds |
| `make_figA_thermometry.py` | 20: thermometry in numbers | `figA_thermometry` | nothing (formulas) | seconds |

Needs `numpy`, `scipy`, `matplotlib` and the package; `fig3_rerun.py` and `make_fig3_baselines.py`
also need `torch`. Plots are written to `figures/` as PNG files.
