"""Classical samplers fitted to low-order correlations (E41).

Source: results/e41/inst (experiments/e41_spoofers.py) and results/e41/longfit (e41_longfit.py);
medians over circuits are stored in data/figA_spoofers.npz.  Plots (figures/figA_spoofers.png):
distance to the model against qubit number (network with 8 parents, q = 0 and q = 0.05), relative
entropy per qubit against the number of parents at 24 qubits, and the distance of the best sampler
(dotted: independent bits) against occupation q at 24 qubits.

    python make_figA_spoofers.py [--recompute]
"""
import glob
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
SIZES = [12, 14, 16, 18, 20, 22, 24]
QS = ["q0", "q0.02", "q0.05", "q0.1"]
KS = [2, 4, 8, 12]


def compute():
    out = {}
    for fam in FAMS:
        for n in SIZES:
            files = sorted(glob.glob(os.path.join(ROOT, "results", "e41", "inst",
                                                  "main_%s_n%d_*.npz" % (fam, n))))
            if not files:
                continue
            ds = [np.load(f, allow_pickle=True) for f in files]
            out["count/%s/%d" % (fam, n)] = len(ds)
            for q in QS:
                names = ["indep", "deg4"] + ["bn%d" % k for k in KS if k < n]
                if q != "q0.02":
                    names.append("mixK10_R1000")
                for nm in names:
                    for qty in ("tv", "kl_bits_per_qubit"):
                        v = [float(d["%s/%s/%s" % (q, nm, qty)]) for d in ds]
                        out["%s/%s/%d/%s/%s" % (qty, fam, n, q, nm)] = np.median(v)
            lf = sorted(glob.glob(os.path.join(ROOT, "results", "e41", "longfit",
                                               "%s_n%d_*.npz" % (fam, n))))
            for q in ("q0", "q0.05"):
                if lf:
                    ls = [np.load(f, allow_pickle=True) for f in lf]
                    for qty in ("tv", "kl_bits_per_qubit", "half_cut_information_bits", "fit_seconds"):
                        out["long/%s/%s/%d/%s" % (qty, fam, n, q)] = np.median(
                            [float(d["%s/%s" % (q, qty)]) for d in ls])
    return out


if __name__ == "__main__":
    D = fs.cached("figA_spoofers", compute)
    fams = [f for f in FAMS if "count/%s/24" % f in D]

    import matplotlib.pyplot as plt
    fs.use()
    fig, axs = plt.subplots(1, 3, figsize=(12, 3))

    def get(key):
        return float(D[key]) if key in D else np.nan

    ax = axs[0]
    for i, f in enumerate(fams):
        ns = [n for n in SIZES if "count/%s/%d" % (f, n) in D]
        ax.plot(ns, [get("tv/%s/%d/q0/bn8" % (f, n)) for n in ns], "o-", color="C%d" % i, label=LABEL[f] + ", q = 0")
        ax.plot(ns, [get("tv/%s/%d/q0.05/bn8" % (f, n)) for n in ns], "o--", color="C%d" % i, label=LABEL[f] + ", q = 0.05")
    ax.set(xlabel="qubits n", ylabel="distance to the model", title="distance against size, 8 parents")
    ax.legend(fontsize=5, ncol=2)

    ax = axs[1]
    for i, f in enumerate(fams):
        ax.plot(KS, [get("kl_bits_per_qubit/%s/24/q0/bn%d" % (f, k)) for k in KS], "o-", color="C%d" % i, label=LABEL[f] + ", q = 0")
        ax.plot(KS, [get("kl_bits_per_qubit/%s/24/q0.05/bn%d" % (f, k)) for k in KS], "o--", color="C%d" % i,
                label=LABEL[f] + ", q = 0.05")
    ax.set(yscale="log", xlabel="parents per qubit", ylabel="relative entropy per qubit (bits)",
           title="relative entropy against parents, 24 qubits")
    ax.legend(fontsize=5, ncol=2)

    ax = axs[2]
    qv = [0.0, 0.02, 0.05, 0.10]
    for i, f in enumerate(fams):
        y = [np.nanmin([get("tv/%s/24/%s/bn12" % (f, q)), get("tv/%s/24/%s/mixK10_R1000" % (f, q)),
                        get("long/tv/%s/24/%s" % (f, q))]) for q in QS]
        ax.plot(qv, y, "o-", color="C%d" % i, label=LABEL[f] + ", best sampler")
        ax.plot(qv, [get("tv/%s/24/%s/indep" % (f, q)) for q in QS], ":", color="C%d" % i, label=LABEL[f] + ", independent")
    ax.set(xlabel="occupation q", ylabel="distance of sampler", title="best sampler against occupation, 24 qubits")
    ax.legend(fontsize=5, ncol=2)
    fig.tight_layout()
    fs.save(fig, os.path.join(HERE, "figures"), "figA_spoofers.png")
