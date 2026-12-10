"""Summaries of the angle sweeps of the graph runs (Table tab:limits of the paper).

    python analyse_sweeps.py results/batch14_chicago_n16_v2 [more folders ...] [--json out.json]

A angle sweep measures the parity averages <Z_S> of many sets S of qubits at several
angle scales s, for several input strings. Scale s = 0 switches the entangling gates off, so
the deviation of <Z_j> from one is the flip rate of qubit j; scale s = 1 is the circuit of
the model. For every arm the script prints the two-qubit gates and layers of the compiled
circuit, the flip rate at s = 0, the device occupation from the closed form at s = 1, their
correlation over qubits, the bias toward outcome 0 (symmetrised sweeps only), and the
least-squares ratio of measured to predicted held-out parities by order, minus one.

Input files per run: *_anglesweep.json (measured averages, a sweep, not backend calibration
data), *_model.json (graph and angles), *_compile.json (gate counts of the compiled circuit).
"""
import glob
import json
import os
import sys

import numpy as np


def c_coeff_graph(S, edges, theta, phi):
    """Bare-circuit value of <Z_S> for per-edge angles theta and vertex phases phi."""
    S = [int(j) for j in S]
    where = {j: k for k, j in enumerate(S)}
    out = {}                                  # neighbour b -> angles to the members of S
    for (a, b), t in zip(edges, theta):
        if (a in where) != (b in where):
            i, o = (a, b) if a in where else (b, a)
            out.setdefault(o, np.zeros(len(S)))[where[i]] += t
    z = 1.0 - 2.0 * ((np.arange(2 ** len(S))[:, None] >> np.arange(len(S))) & 1)
    val = np.cos(2 * z @ np.asarray(phi, float)[S])
    for vec in out.values():
        val = val * np.cos(2 * z @ vec)
    return float(val.mean())


def analyse(folder):
    out = []
    for cal_path in sorted(glob.glob(os.path.join(folder, "*_anglesweep.json"))):
        base = cal_path[: -len("_anglesweep.json")]
        cal, M, C = json.load(open(cal_path)), json.load(open(base + "_model.json")), json.load(open(base + "_compile.json"))
        n = M["n"]
        sets = [tuple(S) for S in cal["sets"]]
        order = np.array([len(S) for S in sets])
        E = [tuple(e) for e in M["edges"]]
        c_all = np.array([c_coeff_graph(S, E, M["theta"], M["phi"]) for S in sets])
        c = c_all[:n]
        Y = np.array(cal["Y"])
        R = len(cal["scale"])
        sign = np.array([(-1.0) ** Y[:, list(S)].sum(axis=1) for S in sets])
        sb = np.array([(-1.0) ** len(S) for S in sets])[:, None]
        cols = np.array(cal["scale"]) == 1.0
        use = C.get("use", "B")
        gates = (C.get(f"compiled_{use}") or C.get(f"local_{use}") or {})
        for arm, blob in cal["arms"].items():
            m = np.array(blob["m"], float)
            row = dict(run=os.path.basename(base), arm=arm, n=n, edges=len(E), use=use,
                       gates_2q=gates.get("gates_2q"), depth_2q=gates.get("depth_2q"),
                       c_min=float(np.abs(c).min()), c_med=float(np.median(np.abs(c))))
            if cal.get("symmetrised"):
                m0, m1 = m[:, :R], sb * m[:, R:]
                asym = (m0 - m1) / 2
                m = (m0 + m1) / 2
                row["bias_s0"] = float(asym[:n][:, ~cols].mean())
                row["bias_s1"] = float(asym[:n][:, cols].mean())
                row["bias_s1_max"] = float(np.abs(asym[:n][:, cols].mean(axis=1)).max())
            mc = m * sign
            s0 = (1 - mc[:n][:, ~cols].mean(axis=1)) / 2
            q = 0.5 * (1 - mc[:n][:, cols].mean(axis=1) / c)
            se = mc[:n][:, cols].std(axis=1, ddof=1) / np.sqrt(cols.sum()) / (2 * np.abs(c))
            held = order > 1
            pred = np.array([c_all[k] * np.prod(1 - 2 * q[list(sets[k])]) for k in np.where(held)[0]])
            meas = mc[held][:, cols].mean(axis=1)
            oh = order[held]
            # labelling check as in the notebook: runs 1 and 2 flip the first and the last input bit
            raw = np.array(blob["m"], float)
            if cal.get("symmetrised"):
                raw = (raw[:, :R] + sb * raw[:, R:]) / 2
            others = np.concatenate([np.delete(raw[:n, 1], 0), np.delete(raw[:n, 2], n - 1)])
            row.update(labelling=bool(raw[0, 1] < 0 and raw[n - 1, 2] < 0 and (others > 0).mean() > 0.9),
                       flip_s0=float(s0.mean()), flip_s0_max=float(s0.max()),
                       q_mean=float(q.mean()), q_med=float(np.median(q)), q_min=float(q.min()), q_max=float(q.max()),
                       q_se=float(np.median(se)), n_q_above_0p2=int((q > 0.2).sum()),
                       corr_q_s0=float(np.corrcoef(q, s0)[0, 1]),
                       parity={int(k): float((meas[oh == k] * pred[oh == k]).sum() / (pred[oh == k] ** 2).sum() - 1)
                               for k in sorted(set(oh))},
                       q=q.tolist(), s0=s0.tolist())
            out.append(row)
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--json"]
    save = None
    if "--json" in sys.argv:
        save = args.pop(sys.argv[1:].index("--json"))
    rows = [r for f in args for r in analyse(f)]
    for r in rows:
        par = " ".join(f"{k}:{100 * v:+.0f}%" for k, v in r["parity"].items())
        bias = f" bias {r['bias_s1']:+.3f}" if "bias_s1" in r else ""
        print(f"{r['run'][:44]:44s} {r['arm']:9s} n={r['n']:2d} CZ={r['gates_2q']} depth={r['depth_2q']} c_min={r['c_min']:.2f} "
              f"label={'ok' if r['labelling'] else 'FAIL'} | s0 flip {r['flip_s0']:.3f} (max {r['flip_s0_max']:.2f}) | "
              f"q {r['q_mean']:+.3f} [{r['q_min']:+.2f},{r['q_max']:+.2f}] se {r['q_se']:.3f} corr {r['corr_q_s0']:+.2f}{bias} | {par}")
    if save:
        json.dump(rows, open(save, "w"), indent=1)
