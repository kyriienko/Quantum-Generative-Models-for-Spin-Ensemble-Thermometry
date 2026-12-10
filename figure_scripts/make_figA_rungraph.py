"""Appendix figure: the 100-qubit designed graph as run, and the step to hard graphs (plain plots).

    python make_figA_rungraph.py [--recompute]

Plots: measured device occupation of each qubit (no mitigation); learned against realized
occupation of all 100 qubits with y = x and the certified half-width; log10 operations per exact
sample against degree when long-range edges are added to the graph (E33) and for random graphs (E32).
Sources: hardware_runs/results/batch28_chicago_n100_G, hardware_runs/results/design_G.json,
results/e33/longrange.json, results/e32/sampling.json; plot data in data/figA_rungraph.npz.
"""
import glob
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

RATE, SHOTS = 1e18, 1e4
L2 = np.log10(2.0)
VMAX = 0.06


def compute():
    run = os.path.join(ROOT, "hardware_runs", "results", "batch28_chicago_n100_G")
    S = json.load(open(glob.glob(os.path.join(run, "*_summary.json"))[0]))
    G = json.load(open(os.path.join(ROOT, "hardware_runs", "results", "design_G.json")))
    a = S["arms"]["raw"]
    rows = json.load(open(os.path.join(ROOT, "results", "e33", "longrange.json")))["rows"]
    e32 = json.load(open(os.path.join(ROOT, "results", "e32", "sampling.json")))["rows"]
    degs = np.array(sorted({r["d"] for r in rows}))
    col = lambda key, d: np.array([r[key] for r in rows if r["d"] == d])
    rdeg = np.array(sorted({r["d"] for r in e32 if r["n"] == 100}))
    ref = [np.array([r["log2_sample"] for r in e32 if r["n"] == 100 and r["d"] == d]) for d in rdeg]
    return dict(xy=np.array(G["xy_graph"]), edges=np.array(G["EDGE_LIST"]), patch=np.array(G["used"]),
                q_dev=np.array(a["q_dev_sweep"]), learned=np.array(a["q_learned"]),
                real=np.array(a["q_realised_target"]), half=np.array(a["half_width"]),
                degs=degs, deg_mean=np.array([col("deg_mean", d).mean() for d in degs]),
                log2_mean=np.array([col("log2_sample", d).mean() for d in degs]),
                log2_std=np.array([col("log2_sample", d).std(ddof=1) if len(col("log2_sample", d)) > 1 else 0.0 for d in degs]),
                theta0=np.array([col("theta0_over_pi", d).mean() for d in degs]),
                vis_median=np.array([col("vis_median", d).mean() for d in degs]),
                ref_degs=rdeg, ref_mean=np.array([v.mean() for v in ref]), ref_std=np.array([v.std(ddof=1) for v in ref]),
                need_day=np.log2(RATE * 86400 / SHOTS), need_year=np.log2(RATE * 3.156e7 / SHOTS))


def main():
    fs.use()
    D = fs.cached("figA_rungraph", compute)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12, 3))

    a.plot(np.arange(len(D["q_dev"])), D["q_dev"], "o", ms=3)
    a.set_xlabel("qubit index")
    a.set_ylabel("device occupation")
    a.set_title("measured occupation per qubit")

    lo, hi = 0.0, 0.22
    hw = float(np.median(D["half"]))
    b.plot(D["real"], D["learned"], "o", ms=3, label="qubits")
    b.plot([lo, hi], [lo, hi], label="y = x")
    b.plot([lo, hi], [lo + hw, hi + hw], "k--", label="median half-width")
    b.plot([lo, hi], [lo - hw, hi - hw], "k--")
    b.set_xlabel("realized target occupation")
    b.set_ylabel("learned occupation")
    b.set_title("learned vs realized")
    b.legend(fontsize=6)

    c.errorbar(D["deg_mean"], L2 * D["log2_mean"], yerr=L2 * D["log2_std"], fmt="o-", label="with long-range edges")
    c.errorbar(D["ref_degs"], L2 * D["ref_mean"], yerr=L2 * D["ref_std"], fmt="s", label="random graphs")
    c.axhline(L2 * float(D["need_day"]), color="k", ls="--", label="one day")
    c.axhline(L2 * float(D["need_year"]), color="k", ls=":", label="one year")
    c.set_xlabel("degree d")
    c.set_ylabel("log10 operations per sample")
    c.set_title("cost per exact sample vs degree")
    c.legend(fontsize=6)

    fig.tight_layout()
    fs.save(fig, FIGS, "figA_rungraph.png")

    dq = D["learned"] - D["real"]
    print("occupations: rms %.4f, inside %d of %d" % (np.sqrt((dq ** 2).mean()), (np.abs(dq) <= D["half"]).sum(), len(dq)))
    for d, m, lg, sd, t0, v in zip(D["degs"], D["deg_mean"], D["log2_mean"], D["log2_std"], D["theta0"], D["vis_median"]):
        sec = 2 ** lg * SHOTS / RATE
        print(f"d={d}: mean degree {m:.2f}, log2 ops {lg:.1f}+-{sd:.1f} ({2 ** lg:.2g}), 1e4 samples {sec:.3g} s = "
              f"{sec / 86400:.3g} days = {sec / 3.156e7:.3g} years; angle scale {t0:.4f} pi, median visibility {v:.2f}")


if __name__ == "__main__":
    main()
