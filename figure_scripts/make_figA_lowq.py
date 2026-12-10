"""Classical samplers at low occupation (E41 extension).

Source: results/e41/lowq_summary.npz (medians of experiments/e41_lowq_plot.py); the needed entries
are stored in data/figA_lowq.npz.  Plots (figures/figA_lowq.png): distance to the model against
occupation q at 24 qubits (network with twelve parents, solid; independent bits, dotted; converged
mixture, stars); the same distance relative to q = 0 for degree 12 and all sizes; distance
against the mean number of flips for uniform, spread and "warm qubit" occupations.

    python make_figA_lowq.py [--recompute]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402

FAMS = ["L1", "R3", "R5", "R8", "R12"]
LABEL = {"L1": "square lattice", "R3": "degree 3", "R5": "degree 5", "R8": "degree 8",
         "R12": "degree 12"}
U = [0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
SIZES = [16, 18, 20, 22, 24, 26]
DEV = [0.005, 0.01, 0.02, 0.05]
HOT = [1, 2, 4, 8]


def compute():
    S = np.load(os.path.join(ROOT, "results", "e41", "lowq_summary.npz"))
    keep = ("tv/bn12/", "tv/indep/", "sum_q/", "count/", "mix_tv/")
    return {k: S[k] for k in S.files if k.startswith(keep) and ("/0.2/" in k or k.startswith("mix_tv/"))}


if __name__ == "__main__":
    D = fs.cached("figA_lowq", compute)

    def get(qty, fam, n, prof):
        k = "%s/%s/%d/0.2/%s" % (qty, fam, n, prof)
        return float(D[k]) if k in D else np.nan

    up = ["u%g" % q for q in U]
    xq = np.array(U)
    xp = np.where(xq == 0, 0.00125, xq)  # q = 0 drawn at the left edge of the log axis

    import matplotlib.pyplot as plt
    fs.use()
    fig, axs = plt.subplots(1, 3, figsize=(12, 3))

    ax = axs[0]
    for i, f in enumerate(FAMS):
        ax.plot(xp, [get("tv/bn12", f, 24, p) for p in up], "o-", color="C%d" % i, label=LABEL[f] + ", network")
        ax.plot(xp, [get("tv/indep", f, 24, p) for p in up], ":", color="C%d" % i, label=LABEL[f] + ", independent")
        qm = [q for q in U if "mix_tv/%s/24/u%g" % (f, q) in D]
        if f != "L1" and qm:
            ax.plot(qm, [float(D["mix_tv/%s/24/u%g" % (f, q)]) for q in qm], "*", color="C%d" % i)
    ax.set(xscale="log", xlabel="occupation q (0 drawn at 0.00125)", ylabel="distance to the model",
           title="distance against occupation, 24 qubits")
    ax.legend(fontsize=5, ncol=2)

    ax = axs[1]
    for n in SIZES:
        y = np.array([get("tv/bn12", "R12", n, p) for p in up])
        ok = np.isfinite(y[1:])
        ax.plot(xq[1:][ok], (y[1:] / y[0])[ok], "o-", label="%d qubits" % n)
    ax.set(xscale="log", xlabel="occupation q", ylabel="distance relative to q = 0",
           title="relative distance, degree 12")
    ax.legend()

    ax = axs[2]
    for i, f in zip((0, 4), ("L1", "R12")):
        ax.plot(xq[1:] * 24, [get("tv/bn12", f, 24, p) for p in up[1:]], "-", color="C%d" % i,
                label=LABEL[f] + ", uniform")
        ax.plot([get("sum_q", f, 24, "dev%g" % g) for g in DEV], [get("tv/bn12", f, 24, "dev%g" % g) for g in DEV],
                "s", color="C%d" % i, label=LABEL[f] + ", spread by a factor 6")
        ax.plot([get("sum_q", f, 24, "hot%d" % k) for k in HOT], [get("tv/bn12", f, 24, "hot%d" % k) for k in HOT],
                "^", color="C%d" % i, label=LABEL[f] + ", 1, 2, 4, 8 warm qubits")
    ax.set(xscale="log", xlabel="mean number of flips sum_j q_j", ylabel="distance to the model",
           title="distance against mean number of flips")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fs.save(fig, os.path.join(HERE, "figures"), "figA_lowq.png")
