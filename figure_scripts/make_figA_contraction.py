"""Appendix figure: cost of exact classical sampling by contraction (plain plots).

    python make_figA_contraction.py [--recompute]

Plots: log10 operations per exact sample against qubits for random regular graphs (points with
spread, fitted lines, one day and one year at 1e18 operations/s); fitted cost growth per qubit
against degree with the fitted model; qubits at which 1e4 samples take a day or a year, against degree.
Source: results/e32/sampling.json (E32); plot data in data/figA_contraction.npz.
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

SHOW = [3, 5, 8, 12, 16, 24]
RATE = 1e18           # operations per second
SHOTS = 1e4
L2 = np.log10(2.0)


def compute():
    rows = json.load(open(os.path.join(ROOT, "results", "e32", "sampling.json")))["rows"]
    rng = np.random.default_rng(0)
    degs = np.array(sorted({r["d"] for r in rows}))
    sizes = np.array(sorted({r["n"] for r in rows}))
    mean = np.full((len(degs), len(sizes)), np.nan)
    std = np.full_like(mean, np.nan)
    amp = np.full_like(mean, np.nan)
    slope, slope_err, icpt = [], [], []
    for a, d in enumerate(degs):
        sub = [r for r in rows if r["d"] == d]
        for b, n in enumerate(sizes):
            v = np.array([r["log2_sample"] for r in sub if r["n"] == n])
            if len(v):
                mean[a, b], std[a, b] = v.mean(), v.std(ddof=1)
                amp[a, b] = np.mean([r["log2_amp"] for r in sub if r["n"] == n])
        x = np.array([r["n"] for r in sub], float)
        y = np.array([r["log2_sample"] for r in sub])
        s, i = np.polyfit(x, y, 1)
        boot = []
        for _ in range(500):
            idx = rng.integers(len(x), size=len(x))
            boot.append(np.polyfit(x[idx], y[idx], 1)[0])
        slope.append(s)
        icpt.append(i)
        slope_err.append(np.std(boot))
    slope, icpt = np.array(slope), np.array(icpt)
    from scipy.optimize import curve_fit

    (c, g), _ = curve_fit(lambda d, c, g: 1 - c / d ** g, degs, slope, p0=[1.5, 0.5])
    need_year = np.log2(RATE * 3.156e7 / SHOTS)
    need_day = np.log2(RATE * 86400 / SHOTS)
    return dict(degs=degs, sizes=sizes, log2_sample_mean=mean, log2_sample_std=std,
                log2_amp_mean=amp, slope=slope, slope_err=np.array(slope_err), intercept=icpt,
                model_c=c, model_g=g, need_year=need_year, need_day=need_day,
                n_year=(need_year - icpt) / slope, n_day=(need_day - icpt) / slope)


def main():
    fs.use()
    D = fs.cached("figA_contraction", compute)
    degs, sizes = D["degs"], D["sizes"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3))

    xs = np.array([30, 158])
    for d in SHOW:
        i = int(np.flatnonzero(degs == d)[0])
        l = a.errorbar(sizes, L2 * D["log2_sample_mean"][i], yerr=L2 * D["log2_sample_std"][i], fmt="o",
                       label="d=%d" % d)
        a.plot(xs, L2 * (D["slope"][i] * xs + D["intercept"][i]), color=l[0].get_color())
    a.axhline(L2 * float(D["need_day"]), color="k", ls="--", label="one day")
    a.axhline(L2 * float(D["need_year"]), color="k", ls=":", label="one year")
    a.set_xlabel("qubits n")
    a.set_ylabel("log10 operations per sample")
    a.set_title("cost per exact sample")
    a.legend(fontsize=6)

    dd = np.linspace(3, 26, 200)
    b.errorbar(degs, D["slope"], yerr=D["slope_err"], fmt="o", label="random graphs")
    b.plot(dd, 1 - float(D["model_c"]) / dd ** float(D["model_g"]), label="fit 1 - c/d^g")
    b.axhline(1.0, color="k", ls="--", label="full state vector")
    b.set_xlabel("degree d")
    b.set_ylabel("cost growth (bits per qubit)")
    b.set_title("cost growth vs degree")
    b.legend(fontsize=6)

    sel = degs >= 5
    c.plot(degs[sel], D["n_year"][sel], "o-", label="one year")
    c.plot(degs[sel], D["n_day"][sel], "o-", label="one day")
    c.set_xlabel("degree d")
    c.set_ylabel("qubits for 1e4 samples")
    c.set_title("qubits reachable vs degree")
    c.legend(fontsize=6)

    fig.tight_layout()
    fs.save(fig, FIGS, "figA_contraction.png")
    for d in (12, 16, 20):
        i = int(np.flatnonzero(degs == d)[0])
        print(d, "slope %.3f+-%.3f" % (D["slope"][i], D["slope_err"][i]), "n_day %.0f n_year %.0f" %
              (D["n_day"][i], D["n_year"][i]), "n=100: log10 ops %.2f" % (L2 * D["log2_sample_mean"][i][list(sizes).index(100)]))
    print("model", float(D["model_c"]), float(D["model_g"]))


if __name__ == "__main__":
    main()
