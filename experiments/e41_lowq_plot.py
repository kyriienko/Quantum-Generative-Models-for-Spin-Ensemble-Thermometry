"""Summary figure and table for the low-occupation spoofer runs (e41_lowq.py).

Medians over circuits are stored in results/e41/lowq_summary.npz, so restyling
needs no recalculation; pass --recompute after new files have arrived.

    python experiments/e41_lowq_plot.py [--recompute]
"""
import glob
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "figure_scripts"))
import figstyle as fs  # noqa: E402

RES = os.path.join(ROOT, "results", "e41")
FAMS = ["L1", "R3", "R5", "R8", "R12"]
LABEL = {"L1": "square lattice", "R3": "degree 3", "R5": "degree 5", "R8": "degree 8",
         "R12": "degree 12"}
COL = {"L1": fs.MUTE, "R3": fs.BLUES[0], "R5": fs.BLUES[1], "R8": fs.BLUES[2], "R12": fs.BLUES[3]}
SPOOF = ["indep", "deg4", "bn4", "bn8", "bn12"]
U = [0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15]
LAM = [0.125, 0.25, 0.5, 1.0, 2.0]
DEV = [0.005, 0.01, 0.02, 0.05]
HOT = [1, 2, 4, 8]


def compute():
    groups = {}
    for f in sorted(glob.glob(os.path.join(RES, "lowq", "*.npz"))):
        if f.endswith(".tmp.npz"):
            continue
        d = np.load(f, allow_pickle=True)
        key = "%s/%d/%g/%s" % (str(d["family"]), int(d["n"]), float(d["target"]), str(d["profile"]))
        groups.setdefault(key, []).append(d)
    out = {}
    for key, ds in groups.items():
        out["count/" + key] = len(ds)
        out["sum_q/" + key] = np.median([float(d["sum_q"]) for d in ds])
        out["H/" + key] = np.median([float(d["H_bits_per_qubit"]) for d in ds])
        n = int(ds[0]["n"])
        Wk = np.array([d["W_by_order"] for d in ds])
        tot = Wk[:, 1:].sum(1)
        out["high4/" + key] = np.median(Wk[:, 5:].sum(1) / tot)
        for s in SPOOF:
            out["tv/%s/%s" % (s, key)] = np.median([float(d[s + "/tv"]) for d in ds])
            out["kl/%s/%s" % (s, key)] = np.median([float(d[s + "/kl_bits_per_qubit"]) for d in ds])
            # samples for a likelihood-ratio test at 5% error: ln(20) / (-ln BC)
            out["lr/%s/%s" % (s, key)] = np.median(
                [np.log(20.0) / max(-np.log(float(d[s + "/bhatt"])), 1e-300) for d in ds])
        curve = np.array([np.min([d["klcurve_" + o] for o in ("chowliu", "bfs", "natural")], axis=0)
                          for d in ds])
        out["klcurve/" + key] = np.median(curve, axis=0)
        out["kl_total_bits/bn12/" + key] = np.median(
            [float(d["bn12/kl_bits_per_qubit"]) * n for d in ds])
    # converged mixtures of products (e41_lowq_mix.py), one circuit each
    for f in sorted(glob.glob(os.path.join(RES, "lowq_mix", "*.npz"))):
        d = np.load(f, allow_pickle=True)
        out["mix_tv/%s/%d/u%g" % (str(d["family"]), int(d["n"]), float(d["q"]))] = float(d["tv"])
    return out


def main():
    D = fs.cached("lowq_summary", compute, folder=RES)

    def get(qty, fam, n, prof, t=0.2):
        k = "%s/%s/%d/%g/%s" % (qty, fam, n, t, prof)
        return float(D[k]) if k in D else np.nan

    def has(fam, n, prof, t=0.2):
        return "count/%s/%d/%g/%s" % (fam, n, t, prof) in D

    sizes = [n for n in (16, 18, 20, 22, 24, 26) if any(has(f, n, "u0") for f in FAMS)]
    nmax = max(n for n in sizes if all(has(f, n, "u0.01") for f in FAMS))
    up = ["u%g" % q for q in U]
    xq = np.array(U)
    xq_plot = np.where(xq == 0, 0.00125, xq)  # q = 0 drawn at the left edge of the log axis

    import matplotlib.pyplot as plt
    fs.use()
    kw = dict(marker="o", ms=3.2, mec="white", mew=0.35, lw=1.1)
    op = dict(marker="o", ms=2.8, mfc="white", mew=0.7, lw=0.9, ls=(0, (3, 1.6)))
    fig, axs = plt.subplots(2, 4, figsize=(fs.FULLW * 1.45, 4.9),
                            gridspec_kw=dict(wspace=0.50, hspace=0.50))

    def qaxis(ax):
        ax.set_xscale("log")
        ax.set_xticks([0.00125, 0.005, 0.02, 0.05, 0.15])
        ax.set_xticklabels(["0", "0.005", "0.02", "0.05", "0.15"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xlabel(r"occupation $q$")

    # (a) best network against occupation, largest complete size
    ax = axs[0, 0]
    for f in FAMS:
        ax.plot(xq_plot, [get("tv/bn12", f, nmax, p) for p in up], color=COL[f], label=LABEL[f], **kw)
        ax.plot(xq_plot, [get("tv/indep", f, nmax, p) for p in up], color=COL[f], ls=(0, (1, 1.5)), lw=0.9)
    for f in FAMS:
        qm = [q for q in U if "mix_tv/%s/%d/u%g" % (f, nmax, q) in D]
        ax.plot(qm, [float(D["mix_tv/%s/%d/u%g" % (f, nmax, q)]) for q in qm], ls="none", marker="*",
                ms=6.5, mfc=COL[f], mec=fs.TRUTH, mew=0.4, zorder=5,
                label="product mixture" if f == "R12" else None)
    qaxis(ax)
    ax.set_ylim(0, 0.66)
    ax.set_ylabel("distance to the model (TV)")
    ax.set_title("%d qubits; dotted: independent bits" % nmax, fontsize=7)
    ax.legend(loc="upper right", handlelength=1.3, labelspacing=0.2, borderaxespad=0.0, ncol=2,
              columnspacing=0.6, fontsize=6.3)
    fs.panel(ax, "(a)")

    # (b, c) one family, all sizes: against q, and against the number of excitations n q
    ramp = plt.cm.viridis(np.linspace(0.05, 0.85, len(sizes)))
    for ax, scale, lab in ((axs[0, 1], False, r"occupation $q$"),
                           (axs[0, 2], True, r"thermal excitations $nq$")):
        for c, n in zip(ramp, sizes):
            y = np.array([get("tv/bn12", "R12", n, p) for p in up])
            x = xq[1:] * (n if scale else 1.0)
            ax.plot(x, y[1:] / y[0], color=c, label="%d" % n, **kw)
        ax.set_xscale("log")
        ax.set_xlabel(lab)
        ax.set_ylabel("distance relative to $q=0$")
        ax.set_ylim(0, 1.05)
    axs[0, 1].legend(title="qubits", loc="lower left", handlelength=1.2, labelspacing=0.2, ncol=2,
                     columnspacing=0.8)
    axs[0, 1].set_title("degree 12, 12 parents", fontsize=7)
    axs[0, 2].set_title("degree 12, 12 parents", fontsize=7)
    fs.panel(axs[0, 1], "(b)")
    fs.panel(axs[0, 2], "(c)")

    # (d) against size: fixed q (filled) and fixed number of excitations (open)
    ax = axs[0, 3]
    cq = {0.0: fs.TRUTH, 0.01: fs.BLUES[3], 0.02: fs.BLUES[2], 0.05: fs.BLUES[1]}
    for q, c in cq.items():
        ns = [n for n in sizes if has("R12", n, "u%g" % q)]
        ax.plot(ns, [get("tv/bn12", "R12", n, "u%g" % q) for n in ns], color=c,
                label=r"$q=%g$" % q, **kw)
    cl = {0.25: fs.CBASE[0], 0.5: fs.CBASE[1], 1.0: fs.CBASE[2]}
    for lam, c in cl.items():
        ns = [n for n in sizes if has("R12", n, "lam%g" % lam)]
        ax.plot(ns, [get("tv/bn12", "R12", n, "lam%g" % lam) for n in ns], color=c, mec=c,
                label=r"$nq=%g$" % lam, **op)
    ax.set_xticks(sizes)
    ax.set_ylim(0, 0.62)
    ax.legend(loc="upper left", ncol=2, handlelength=1.6, labelspacing=0.2, columnspacing=0.8,
              borderaxespad=0.1)
    ax.set_xlabel(r"qubits $n$")
    ax.set_ylabel("distance to the model (TV)")
    ax.set_title("degree 12, 12 parents", fontsize=7)
    fs.panel(ax, "(d)")

    # (e) non-uniform occupations against the uniform curve at the same total
    ax = axs[1, 0]
    for f in ("L1", "R12"):
        ax.plot(xq[1:] * nmax, [get("tv/bn12", f, nmax, p) for p in up[1:]], color=COL[f], lw=1.1,
                label=LABEL[f] + ", uniform")
        ax.plot([get("sum_q", f, nmax, "dev%g" % g) for g in DEV],
                [get("tv/bn12", f, nmax, "dev%g" % g) for g in DEV], ls="none", marker="s", ms=4,
                mfc="white", mec=COL[f], mew=0.9, label="spread by a factor 6" if f == "R12" else None)
        ax.plot([get("sum_q", f, nmax, "hot%d" % k) for k in HOT],
                [get("tv/bn12", f, nmax, "hot%d" % k) for k in HOT], ls="none", marker="^", ms=4.2,
                mfc=fs.CLIFF, mec="white", mew=0.4, alpha=1.0 if f == "R12" else 0.55,
                label="1, 2, 4, 8 warm qubits" if f == "R12" else None)
    ax.set_xscale("log")
    ax.set_ylim(0, 0.42)
    ax.set_xlabel(r"thermal excitations $\sum_j q_j$")
    ax.set_ylabel("distance to the model (TV)")
    ax.set_ylim(0, 0.62)
    ax.set_title("%d qubits, 12 parents" % nmax, fontsize=7)
    ax.legend(loc="upper right", handlelength=1.4, labelspacing=0.25, borderaxespad=0.1)
    fs.panel(ax, "(e)")

    # (f) relative entropy per qubit against the number of parents
    ax = axs[1, 1]
    qs = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10]
    r2 = plt.cm.plasma(np.linspace(0.0, 0.85, len(qs)))
    for c, q in zip(r2, qs):
        k = "klcurve/R12/%d/0.2/u%g" % (nmax, q)
        if k in D:
            ax.plot(np.arange(1, 13), D[k], color=c, label="%g" % q, **kw)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 8, 12])
    ax.set_xlabel("parents per qubit")
    ax.set_ylabel("rel. entropy per qubit (bits)")
    ax.set_title("degree 12, %d qubits" % nmax, fontsize=7)
    ax.set_ylim(1e-4, 6e-2)
    ax.legend(title=r"$q$", loc="lower left", ncol=3, handlelength=1.2, labelspacing=0.2,
              columnspacing=0.8, borderaxespad=0.1)
    fs.panel(ax, "(f)")

    # (g) visibility of the circuit, 20 qubits
    ax = axs[1, 2]
    for f, c3 in (("R5", fs.BLUES[1:]), ("R12", fs.CBASE)):
        for t, c in zip((0.1, 0.2, 0.4), c3):
            if has(f, 20, "u0", t):
                ax.plot(xq_plot, [get("tv/bn12", f, 20, p, t) for p in up], color=c,
                        label="%s, %g" % (LABEL[f], t), **kw)
    qaxis(ax)
    ax.set_ylim(0, 0.62)
    ax.set_ylabel("distance to the model (TV)")
    ax.set_title("20 qubits; label: visibility", fontsize=7)
    ax.legend(loc="upper right", handlelength=1.2, labelspacing=0.2, ncol=2, columnspacing=0.6,
              fontsize=5.8, borderaxespad=0.0)
    fs.panel(ax, "(g)")

    # (h) samples that tell the network from the model with all likelihoods known
    ax = axs[1, 3]
    for f in FAMS:
        ax.plot(xq_plot, [get("lr/bn12", f, nmax, p) for p in up], color=COL[f], **kw)
    qaxis(ax)
    ax.set_yscale("log")
    ax.set_ylabel("samples to tell them apart")
    ax.set_title("%d qubits, likelihood-ratio limit" % nmax, fontsize=7)
    fs.panel(ax, "(h)")

    fs.save(fig, RES, "lowq_figure.pdf")

    # table
    lines = ["# Low-occupation spoofer runs: medians over circuits", "",
             "Total-variation distance of the 12-parent network to the model (visibility 0.2).", ""]
    for n in sizes:
        fams = [f for f in FAMS if has(f, n, "u0")]
        lines += ["## n = %d" % n, "", "| profile | sum q | " + " | ".join(LABEL[f] for f in fams) + " |",
                  "|---|---|" + "---|" * len(fams)]
        profs = up + ["lam%g" % x for x in LAM] + ["dev%g" % g for g in DEV] + ["hot%d" % k for k in HOT]
        for p in profs:
            if not any(has(f, n, p) for f in fams):
                continue
            sq = np.nanmedian([get("sum_q", f, n, p) for f in fams])
            lines.append("| %s | %.3f | " % (p, sq) + " | ".join(
                "%.3f (%d)" % (get("tv/bn12", f, n, p), int(get("count", f, n, p))) if has(f, n, p)
                else "–" for f in fams) + " |")
        lines.append("")
    with open(os.path.join(RES, "lowq_tables.md"), "w", encoding="utf8") as fh:
        fh.write("\n".join(lines))
    print("wrote lowq_tables.md")


if __name__ == "__main__":
    main()
