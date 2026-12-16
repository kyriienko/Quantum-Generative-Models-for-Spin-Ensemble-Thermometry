# Quantum generative models for spin-ensemble thermometry

This repo stores the code, data and checks that support the results of the paper "Trained classically, deployed on
100-qubit processors: quantum generative models for spin-ensemble thermometry", [arXiv:2612.23165](https://arxiv.org/abs/2612.23165), with the source in `paper/`.

The model is the thermal state of a spin Hamiltonian dressed by an IQP circuit. Its
parameters, one occupation per qubit, follow from single-qubit averages of the data through a closed
formula, and the same circuit run on a quantum processor generates new samples.

This repository is meant for checking the results.

| Folder | Content |
|---|---|
| `paper/` | LaTeX source `main.tex` and the compiled PDF, figures `Fig1.pdf` to `Fig20.pdf` and `FigS1.pdf` to `FigS9.pdf`: main text, Appendices A to G, and the Supplemental Material (Secs. S1 to S9) |
| `iqpgibbs/` | Python package: closed-form training, exact enumeration, transfer-matrix methods, classical samplers, simulator and processor backends |
| `tests/` | Tests of the package against exact enumeration, and of stored data against fresh calculations |
| `experiments/`, `configs/` | One script per numerical experiment, with fixed seeds |
| `results/` | Output of the experiments (JSON, NPZ) with an index in `results/README.md` |
| `figure_scripts/` | One script per figure. The plotted arrays are in `figure_scripts/data/` and described in its `README.md` |
| `hardware_runs/` | Measured data of the processor runs and the script that recomputes their summary table |
| `verification/` | Mathematica notebook that repeats the derivations of the appendices and of the Supplemental Material step by step, and a second one with pass/fail checks |

## Install

Python 3.12 or later.

```
pip install -e ".[test,sim,ml]"
```

The versions of all dependencies are pinned in `pyproject.toml`. On Windows, create the virtual environment in a
folder with a short path: the PyTorch wheel contains file names that exceed the 260-character limit otherwise.

`sim` adds Qiskit (noisy simulators and processor backends), `ml` adds PyTorch (neural and IQP
baselines, mixtures of products), `cost` adds cotengra (contraction experiments). Without `sim` or
`ml` the tests that need them are skipped, and `pytest` reports how many.

## 1. Run the tests (about 4 minutes)

```
python -m pytest
```

They check the package against exact enumeration of the full distribution on small circuits: the
coefficients of the parity averages, the closed-form training and its total-variation bounds, the
transfer-matrix likelihoods, the exact and classical samplers, the noisy-simulator and processor backends, and
the encoded circuits. They repeat the checks of the coefficients, of the Clifford rule, of the reduction to the all-zero input and of the
transfer-matrix likelihood that Sec. S9 of the Supplemental Material lists.
`tests/test_stored_data.py` also recomputes stored data from their stored inputs: the visibilities and
distances of Figs. 2 and 3, and the flip rates and occupations of two processor runs.

The tests do not rerun the experiments. Statements that need hours of computing, such as the comparison with
other generative models, are checked by the scripts below.

## 2. Check the figures and their numbers

```
cd figure_scripts
python make_fig2_training.py
```

draws a figure from the arrays in `data/`. With `--recompute` the script rebuilds the arrays: from the
stored results in `results/` and `hardware_runs/results/` for most appendix figures and the processor
figures (seconds; this reproduces the stored arrays exactly), or from scratch with fixed seeds for the
training and comparison figures (up to hours). The table in `figure_scripts/README.md` lists, for each
figure, what it is rebuilt from and how long it takes, and `figure_scripts/data/README.md` says what each
array holds.

## 3. Repeat an experiment

```
python experiments/e1_pipeline.py
```

writes to `results/e1/` and prints the report. `results/README.md` lists every experiment, what it
calculated and which part of the paper uses it. Per-instance files of the two largest studies
(`results/e26/inst`, `results/e41/inst`, `results/e41/lowq`) and the bitstrings of the noisy-simulator
runs are not stored; the scripts regenerate them.

## 4. Processor runs

`hardware_runs/results/` holds the measured parity averages of every processor run in the paper
(`hardware_runs/README.md` describes the runs and the file formats). The runs cannot be repeated
exactly, and neither the submission code nor the backend calibration tables are included.

```
cd hardware_runs
python analyse_sweeps.py results/batch14_chicago_n16_v2
```

recomputes the row of the table of angle sweeps for that run.

## 5. Derivations

Open `verification/verification.nb` in Mathematica (version 13 or later) and evaluate it cell by cell, or choose
Evaluation > Evaluate Notebook (about one minute). It follows Appendix A subsection by subsection on a chain of
three qubits, and then the formulas of Appendices C, D and G and of Secs. S1 and S2 of the Supplemental Material.
Every input cell holds one step, and the text above it says what the output should be: a formula to compare with
the paper, numbers quoted in the paper, or a difference that should be 0.
`verification/verification_output.txt` is the transcript of all cells with their outputs (plots excepted), for
reading without Mathematica; `wolframscript -file verification/verification.wls` reproduces it.

`verification/checks.nb` holds the same statements, and those of Secs. S4 and S5, as 48 pass/fail checks, and ends
with a table in which every line should read PASS (`wolframscript -file verification/checks.wls` without the
front end). Each check is named by the appendix or the section of the Supplemental Material that contains the
statement: identities are verified symbolically on a graph of four qubits with a triangle and a four-cycle,
inequalities at random points, and numbers quoted in the text are recomputed.
`verification/make_notebook.py` writes `verification.nb` and `verification.wls` from one list of cells.
`verification/check_rare_events.py` (NumPy only) repeats the numerical example of Appendix A 11 on the 4 x 4
lattice.

## Compiling the paper

```
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The bibliography is in `references.bib`.

## Cite the paper

If you use this code or data, please cite

> O. Kyriienko, "Trained classically, deployed on 100-qubit processors: quantum generative models
> for spin-ensemble thermometry", [arXiv:2612.23165](https://arxiv.org/abs/2612.23165) (2026).

```bibtex
@article{kyriienko2026trained,
  author        = {Kyriienko, Oleksandr},
  title         = {Trained classically, deployed on 100-qubit processors: quantum generative models for spin-ensemble thermometry},
  year          = {2026},
  eprint        = {2612.23165},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2612.23165}
}
```

## License

Mozilla Public License 2.0, see `LICENSE`.
