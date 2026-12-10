"""Dynamics of 100 interacting qubits on ibm_chicago (graph T, 19 evolution times, no mitigation).

Source: hardware_runs/results/batch31_chicago_TH; arrays stored in data/fig6_dynamics.npz.
Plots (figures/fig6_dynamics.png): single-qubit average against evolution time for one qubit of
each of three degrees (points: measured, line: prediction from the learned couplings; five times are
withheld from the fit), and learned against programmed coupling angle (identity line).

    python make_fig6_dynamics.py [--recompute]
"""
import json
import os

import numpy as np

import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "hardware_runs", "results")
H_DIR = os.path.join(RES, "batch31_chicago_TH")
WITHHELD = [3, 6, 9, 12, 15]          # indices of the evolution times kept out of every fit
SHOW_DEG = (1, 3, 4)                  # one qubit of each of these degrees is shown


def _load(path):
    return json.load(open(path, encoding="utf-8"))


def _c(n, edges, theta, phi, s):
    s = np.atleast_1d(s)
    c = np.cos(2 * np.asarray(phi)[:, None] * s[None, :])
    for (a, b), t in zip(edges, theta):
        f = np.cos(2 * t * s)
        c[a] *= f
        c[b] *= f
    return c


def compute():
    model = _load(os.path.join(H_DIR, "thermoT_model.json"))
    blob = _load(os.path.join(H_DIR, "A_raw.json"))
    n, edges = model["n"], [tuple(e) for e in model["edges"]]
    th_set, phi = np.abs(np.array(model["theta"])), np.array(model["phi"])
    s = np.array(blob["scale"], float)
    sets = [tuple(S) for S in blob["sets"]]
    M = np.array(blob["m"], float)
    R = M.shape[1] // 2
    sb = np.array([(-1.0) ** len(S) for S in sets])[:, None]
    m = (M[:, :R] + sb * M[:, R:]) / 2                       # symmetrized readout
    err = np.sqrt(np.clip(1 - m ** 2, 1e-9, None) / (2 * blob["shots_per_run"]))
    m1, e1 = m[:n], err[:n]
    held = np.zeros(len(s), bool)
    held[WITHHELD] = True
    fit = ~held
    fit[0] = False                                           # t = 0 carries no coupling

    # couplings, edge by edge, from <Z_j><Z_k> = <Z_j Z_k> cos^2(2 theta_jk s) at the times of the fit
    pair = {S: k for k, S in enumerate(sets) if len(S) == 2}
    grid = np.linspace(0, np.pi / 4, 2001)
    cos2 = np.cos(2 * grid[:, None] * s[None, fit]) ** 2
    th = np.zeros(len(edges))
    for e, (a, b) in enumerate(edges):
        k = pair.get((a, b), pair.get((b, a)))
        mj, mk, mjk = m1[a, fit], m1[b, fit], m[k, fit]
        sig = np.sqrt((mk * e1[a, fit]) ** 2 + (mj * e1[b, fit]) ** 2 + err[k, fit] ** 2)
        th[e] = grid[np.argmin(((((mj * mk)[None, :] - mjk[None, :] * cos2) / sig[None, :]) ** 2).sum(1))]

    # one occupation per qubit, with the learned couplings, from the same times
    c = _c(n, edges, th, phi, s)
    w = 1 / e1[:, fit] ** 2
    r = (w * m1[:, fit] * c[:, fit]).sum(1) / (w * c[:, fit] ** 2).sum(1)
    pred = r[:, None] * c
    fine = np.linspace(0, s.max(), 300)
    deg = np.bincount(np.array(edges).ravel(), minlength=n)
    res = m1 - pred
    return dict(s=s, held=held, fit=fit, m1=m1, e1=e1, th=th, th_set=th_set, q=(1 - r) / 2, pred=pred, fine=fine,
                pred_fine=r[:, None] * _c(n, edges, th, phi, fine), deg=deg, edges=np.array(edges),
                q0=(1 - m1[:, 0]) / 2, rms_fit=np.sqrt((res[:, fit] ** 2).mean(1)), rms_held=np.sqrt((res[:, held] ** 2).mean(1)),
                chi2_held=((res[:, held] / e1[:, held]) ** 2).mean(1), shots=2 * blob["shots_per_run"],
                # the same prediction with the programmed couplings, for reference
                rms_held_set=np.sqrt(((m1 - _fit_r(m1, e1, _c(n, edges, th_set, phi, s), fit))[:, held] ** 2).mean(1)))


def _fit_r(m1, e1, c, fit):
    w = 1 / e1[:, fit] ** 2
    return ((w * m1[:, fit] * c[:, fit]).sum(1) / (w * c[:, fit] ** 2).sum(1))[:, None] * c


def chosen(d):
    """One qubit per degree: the one that carries the strongest programmed coupling (a rule on the
    model, not on the results)."""
    mx = np.zeros(len(d["q"]))
    for (a, b), t in zip(d["edges"], d["th_set"]):
        mx[a], mx[b] = max(mx[a], t), max(mx[b], t)
    return [int(max(np.where(d["deg"] == k)[0], key=lambda j: mx[j])) for k in SHOW_DEG]


def main():
    import matplotlib.pyplot as plt
    fs.use()
    d = fs.cached("fig6_dynamics", compute)
    show = chosen(d)
    s, held, fit = d["s"], d["held"], ~d["held"]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8, 3))
    for k, j in enumerate(show):
        line, = ax.plot(d["fine"], d["pred_fine"][j], label="degree %d, prediction" % d["deg"][j])
        ax.errorbar(s[fit], d["m1"][j, fit], yerr=d["e1"][j, fit], fmt="o", ms=3, color=line.get_color(),
                    label="degree %d, fitted times" % d["deg"][j])
        ax.plot(s[held], d["m1"][j, held], "s", ms=4, mfc="none", color=line.get_color(),
                label="degree %d, withheld times" % d["deg"][j])
    ax.set(xlabel="evolution time t/t0", ylabel="average m_j(t)", title="single-qubit average in time")
    ax.legend(fontsize=6)

    bx.plot(d["th_set"] / np.pi, d["th"] / np.pi, "o", ms=3, label="couplings")
    bx.plot([0, 0.2], [0, 0.2], "k-", label="identity")
    bx.set(xlabel="programmed coupling g t0 / pi", ylabel="learned coupling g t0 / pi", title="learned against programmed coupling")
    bx.legend()
    fig.tight_layout()
    fs.save(fig, os.path.join(HERE, "figures"), "fig6_dynamics.png")

    # ---- numbers for the text
    rel = (d["th"] - d["th_set"]) / d["th_set"]
    print("shown qubits (model index):", show, "degrees", d["deg"][show].tolist())
    print("couplings: %d edges, range %.3f..%.3f pi, corr %.3f, median |rel| %.1f%%, rms %.3f rad, within 10%%: %d"
          % (len(rel), d["th_set"].min() / np.pi, d["th_set"].max() / np.pi, np.corrcoef(d["th"], d["th_set"])[0, 1],
             100 * np.median(np.abs(rel)), np.sqrt(((d["th"] - d["th_set"]) ** 2).mean()), (np.abs(rel) < 0.1).sum()))
    print("occupations: mean %.4f median %.4f; flip rate at t=0 mean %.4f" % (d["q"].mean(), np.median(d["q"]), d["q0"].mean()))
    print("residual of single-qubit averages: fit times rms %.4f (median over qubits %.4f); withheld rms %.4f (median %.4f); "
          "withheld with programmed couplings %.4f; shot noise %.4f; median chi2 withheld %.2f"
          % (np.sqrt((d["rms_fit"] ** 2).mean()), np.median(d["rms_fit"]), np.sqrt((d["rms_held"] ** 2).mean()),
             np.median(d["rms_held"]), np.sqrt((d["rms_held_set"] ** 2).mean()), d["e1"].mean(), np.median(d["chi2_held"])))
    print("times:", d["s"].tolist(), "withheld:", d["s"][d["held"]].tolist(), "shots per time", int(d["shots"]))


if __name__ == "__main__":
    main()
