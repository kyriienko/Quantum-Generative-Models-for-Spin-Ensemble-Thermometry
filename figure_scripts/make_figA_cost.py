"""Appendix figure: what classical sampling costs (plain plots).

    python make_figA_cost.py [--recompute]

Plots: boundary entropy against lattice width for five entangling angles (E27); worst-cut
entropy (median, quartiles) against qubits for four graph families (E28); treewidth bound against
qubits for lattice and random graphs of degree 4, 6, 12 (E28, degree sweep).
Sources: results/e27, results/e28; plot data in data/figA_cost.npz.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figures")
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ANGLES = [("0.0625", r"$\pi/16$"), ("0.125", r"$\pi/8$"), ("0.15625", r"$5\pi/32$"),
          ("0.1875", r"$3\pi/16$"), ("0.25", r"$\pi/4$")]
FAMS_B = [("L1", "square lattice"), ("C1c", "lattice + $n/2$ chords"), ("R4", "degree 4"), ("R5", "degree 5")]
SIZES = [20, 30, 40, 60, 100]


def compute():
    out = {}
    e27 = json.load(open(os.path.join(ROOT, "results", "e27", "summary.json")))
    for key, _ in ANGLES:
        d = e27[f"uniform|{float(key)}"]
        out[f"a_w_{key}"] = np.array(d["w"])
        out[f"a_S_{key}"] = np.array(d["S"])
        out[f"a_e_{key}"] = np.array(d["sem"])
    rows = json.load(open(os.path.join(ROOT, "results", "e28", "scale.json")))

    def med(fam, tg, n, key):
        v = [r[key] for r in rows if r["family"] == fam and r["target"] == tg and r["n"] == n
             and r.get(key) is not None and np.isfinite(r[key])]
        return (np.median(v), np.percentile(v, 25), np.percentile(v, 75), len(v)) if v else (np.nan,) * 3 + (0,)

    for fam, _ in FAMS_B:
        out[f"b_{fam}"] = np.array([med(fam, 0.2, n, "mps_S") for n in SIZES])
    for fam in ("L1", "R4", "R6"):
        out[f"c_{fam}"] = np.array([med(fam, 0.2, n, "treewidth_ub") for n in SIZES])
    sweep = json.load(open(os.path.join(ROOT, "results", "e28", "degree_sweep.json")))
    for d in (8, 12):
        out[f"c_d{d}"] = np.array([np.median([r["treewidth_ub"] for r in sweep
                                              if r["d"] == d and r["n"] == n and r["target"] == 0.2]) for n in (40, 100)])
    out["sizes"] = np.array(SIZES)
    return out


def main():
    fs.use()
    D = fs.cached("figA_cost", compute)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3))

    for key, lab in ANGLES:
        a.errorbar(D[f"a_w_{key}"], D[f"a_S_{key}"], yerr=D[f"a_e_{key}"], fmt="o-", label="theta/pi=" + key)
    a.set_xlabel("lattice width (qubits)")
    a.set_ylabel("boundary entropy (bits)")
    a.set_title("boundary entropy of sweep sampler")
    a.legend(fontsize=6)

    n = D["sizes"]
    for fam, lab in FAMS_B:
        v = D[f"b_{fam}"]
        b.errorbar(n, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o-", label=fam)
    b.set_xlabel("qubits n")
    b.set_ylabel("worst-cut entropy (bits)")
    b.set_title("worst-cut entropy (median, quartiles)")
    b.legend(fontsize=6)

    for fam in ("L1", "R4", "R6"):
        c.plot(n, D[f"c_{fam}"][:, 0], "o-", label=fam)
    c.plot([40, 100], D["c_d12"], "o-", label="degree 12")
    c.set_xlabel("qubits n")
    c.set_ylabel("treewidth bound")
    c.set_title("treewidth bound")
    c.legend(fontsize=6)

    fig.tight_layout()
    fs.save(fig, FIGS, "figA_cost.png")


if __name__ == "__main__":
    main()
