# Processor runs

Here we store the measured data behind the processor results of the paper (the section "Deployment on a noisy
processor" of the appendix, with its subsections "Lattice run on 102 qubits", "Thermometry
and dynamics on 100 qubits" and "Designed graph on 100 qubits", the subsection "Routed graphs on two
lattice processors" in Sec. S7 of the Supplemental Material, and the figures of these parts). Only results are stored. We do not include
job identifiers, circuits, or submission code as it is done via Haiqu SDK and required API keys. We also do not add backend calibration tables for Nighthawk r2 processors, as these can be requested from IBM directly. Note that the runs cannot be repeated exactly (different calibrations) but batches over 2 weeks of simulations and 2 devices (ibm_phoenix and ibm_chicago) showed very similar and repeatable performance. The files show these records.

Processor P of the paper is `ibm_phoenix` and processor C is `ibm_chicago`. Both are 120-qubit processors with a square-lattice coupling map.
All circuits were compiled to the processor's native gates (controlled-Z) with the qubits pinned to the model. "Gates" and "layers" below count controlled-Z gates and their depth in the compiled circuit.

Every run reports **parity averages** `<Z_S>` of chosen sets `S` of qubits
(all single qubits, and random connected sets of 2 to 5 qubits), averaged over the shots of
the run, together with the input string `Y` (which qubits were flipped before the circuit)
and the angle scale `s` (all entangling angles multiplied by `s`). Individual bitstrings were
not stored. "Raw" is the bare processor, "mitigated" is the same circuit with the provider's error
mitigation. "Symmetrised" runs measure each setting twice, once with all outputs flipped before
readout, and average the two, which removes the bias of the readout towards 0.

## Runs

`results/<folder>/`. In the paper the processors are P and C.

| Folder | Processor | Qubits | What | Paper |
|---|---|---|---|---|
| `batch7` | P | 16 (4 x 4 block) | square lattice, 48 gates, `theta = pi/16`; angle sweep and input sweep, raw and mitigated | table of simulations against devices |
| `batch8` | P | 120 | first pass on all qubits; used to choose the qubits to exclude | section "A run on a 120-qubit processor" |
| `batch9` | P | 102 | lattice minus 18 excluded qubits, 318 gates; the run of Fig. 4 | same, Figs. 4 and 10 |
| `batch11_phoenix_n16`, `batch13_chicago_n16` | P, C | 16 | first design of a random degree-5 graph, least visible qubit `c_min = 0.1`; angle sweep only; this design failed | "Routed graphs" |
| `batch14` to `batch20` | C | 16 | degree 5 with `c_min` 0.3 (14, 20 with two routings), 0.2 (18), 0.5 (19); degree 3 (16), degree 4 (17); the graph of the lattice, native (15) | Table "Angle sweeps on processor C" |
| `batch21`, `batch22` | C | 24, 36 | degree 5 | same |
| `batch23` to `batch25` | C | 16, 24, 36 | degree 5 compiled by a router that minimizes layers | same |
| `batch26_chicago_n120_lattice` | C | 120 | model of the full lattice (graph and angles) and its angle sweep | layout of the 120-qubit run |
| `batch28_chicago_n100_G` | C | 100 | designed graph G (143 couplers, 286 gates, 8 layers): angle sweep and 64 input strings (raw) | "A designed graph on 100 qubits" |
| `batch29_chicago_n100_thermo` | C | 100 | graph G: time sweep (`A_*`), prepared occupations with gates (`B_raw`) and without (`C_raw`) | "Thermometry and dynamics", Fig. S9 |
| `batch30_chicago_n120_lattice_thermo` | C | 120 | time sweep on the full lattice | same |
| `batch31_chicago_TU`, `batch31_chicago_TU_B` | C | 100 | graph T with uniform couplings: time sweep, prepared occupations (`B*`), further sets (`Aext`, `M*`) | same, Figs. 11 and S9 |
| `batch31_chicago_TH` | C | 100 | graph T with heterogeneous couplings (153 couplers): time sweep | same, Fig. 5 |
| `design_G.json`, `design_T.json` | C | 100 | the designed graphs: edges, couplers used, layout in the plane, measured flip rates and occupations | |

## Files

Files of a graph run (`<tag>` is the run tag, for example `graph_n16_d5_c0.3_ibm_chicago_v2`):

| File | Content |
|---|---|
| `<tag>_model.json` | the model: `n`, `edges`, per-edge angles `theta`, vertex phases `phi`, visibilities, the qubits `patch` used on the processor, the coupling map `device_edges`, the qubits excluded from use |
| `<tag>_compile.json` | gates and layers of the compiled circuit (`two_qubit_gates`, `layers`) and the placement of the model qubits on the processor |
| `<tag>_anglesweep.json` | the **angle sweep**: parity averages at angle scales `s = 0` (entangling gates off, so the deviation from 1 is the flip rate of each qubit) and `s = 1`. Not backend calibration data. `scale`, `Y`: setting of each run; `sets`: the qubit sets; `arms.raw.m`, `arms.mitigated.m`: measured averages, one row per set and one column per run; `uncertainty`; `shots` |
| `<tag>_inputs_raw.json`, `<tag>_inputs_mitigated.json` | the input sweep: the same fields for the input strings drawn from the target spectrum |
| `<tag>_summary.json` | the run's analysis as stored when it was taken (learned occupations, confidence half-widths, held-out parity errors) |

Files of the thermometry runs (`A_*`, `B_*`, `C_*`, ...): same fields as above for one stage
each (`A` time sweep, `B` prepared occupations with gates, `C` without gates, `M*`, `Aext`
further times and sets), plus `*_summary.json` with the numbers the paper quotes.
`thermoT_model.json` is the model of graph T.

## Checking the numbers

`analyse_sweeps.py` recomputes the rows of the table of angle sweeps (gates, layers, flip rate
at `s = 0`, device occupation from the closed formula at `s = 1`, held-out parity errors by order):

```
cd hardware_runs
python analyse_sweeps.py results/batch14_chicago_n16_v2 results/batch15_chicago_n16_native
```

For example batch 14 gives a flip rate of 0.110 and an occupation of 0.107 raw, and 0.009 and 0.010 mitigated.
The figure scripts `make_fig5_device.py`, `make_fig6_dynamics.py`, `make_fig7_thermometry.py`
and `make_figA_rungraph.py` in `figure_scripts/` recompute all other quoted numbers from these
files (`--recompute`).
