"""Thermometry of interacting qubits on ibm_chicago (4-5 Dec 2026): plain plots of the stored numbers.

Source: hardware_runs/results/batch29_chicago_n100_thermo (design G), batch30 (120 qubits),
batch31_chicago_TU and batch31_chicago_TH (graph T); arrays stored in data/fig7_thermometry.npz.
Plots (figures/fig7_thermometry.png): graph T, prepared gradient pattern: expected against read occupation,
and read occupation per qubit; design G: single-qubit average in time for four degrees; read occupation
against coupling angle (graph T, model U); mean average against angle up to the Clifford point;
prepared against read occupation (interacting) and against the uncoupled read; low occupations;
learned against programmed couplings (model H); 120-qubit flip rate per qubit.

    python make_fig7_thermometry.py [--recompute]
"""
import json
import os

import numpy as np

import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "hardware_runs", "results")
G_DIR, L_DIR = os.path.join(RES, "batch29_chicago_n100_thermo"), os.path.join(RES, "batch30_chicago_n120_lattice_thermo")
U_DIR, H_DIR = os.path.join(RES, "batch31_chicago_TU"), os.path.join(RES, "batch31_chicago_TH")
G_SRC = os.path.join(RES, "batch28_chicago_n100_G", "graph_n100_dlist_c0.3_ibm_chicago_v2")
COLS = 10


def _load(path):
    return json.load(open(path, encoding="utf-8"))


def _folded(blob):
    M = np.array(blob["m"], float)
    R = M.shape[1] // 2
    sb = np.array([(-1.0) ** len(S) for S in blob["sets"]])[:, None]
    m0, m1 = M[:, :R], sb * M[:, R:]
    m = (m0 + m1) / 2
    return m, np.sqrt(np.clip(1 - m ** 2, 1e-9, None) / (2 * blob["shots_per_run"]))


def _c(model, s):
    n, s = model["n"], np.atleast_1d(s)
    c = np.cos(2 * np.array(model["phi"])[:, None] * s[None, :])
    for (a, b), t in zip(model["edges"], model["theta"]):
        f = np.cos(2 * t * s)
        c[a] *= f
        c[b] *= f
    return c


def compute():
    d = {}
    # ---- design G: curves, prepared occupations, uncoupled reference
    mg = _load(G_SRC + "_model.json")
    n = mg["n"]
    blob = _load(os.path.join(G_DIR, "A_raw.json"))
    s = np.array(blob["scale"], float)
    m, e = _folded(blob)
    c = _c(mg, s)
    w = 1 / e[:n, 1:] ** 2
    r = (w * m[:n, 1:] * c[:, 1:]).sum(1) / (w * c[:, 1:] ** 2).sum(1)
    deg = np.zeros(n, int)
    for a, b in mg["edges"]:
        deg[a] += 1
        deg[b] += 1
    pick = [int(np.argmax(deg == k)) for k in (1, 2, 3, 4)]
    fine = np.linspace(0, s.max(), 400)
    d.update(G_s=s, G_curves=m[pick], G_curves_err=e[pick], G_fine=fine, G_model=r[pick, None] * _c(mg, fine)[pick],
             G_deg=deg[pick], G_theta0=mg["theta0"], G_start=np.array(blob["start"]),
             G_edges=np.array(mg["edges"]))
    bc = _load(os.path.join(G_DIR, "BC_summary.json"))
    names = bc["B"]["names"]
    d.update(B_names=np.array(names), B_prep=np.array(bc["B"]["q_prep"]), B_rel=np.array(bc["B"]["q_rel"]),
             B_se=np.array(bc["B"]["se_rel"]), B_abs=np.array(bc["B"]["q_abs"]), B_dev=np.array(bc["B"]["q_dev_s1"]),
             C_unc=np.array(bc["C"]["q_unc"]), C_floor=np.array(bc["C"]["floor"]))
    # ---- graph T, model U: occupation read at each angle
    mu = _load(os.path.join(U_DIR, "thermoT_model.json"))
    for key in ("A", "Aext"):
        blob = _load(os.path.join(U_DIR, f"{key}_raw.json"))
        s = np.array(blob["scale"], float)
        m, e = _folded(blob)
        c = _c(mu, s)
        vis = np.abs(c) > 0.2
        q = np.where(vis, 0.5 * (1 - m[:100] / np.where(vis, c, 1)), np.nan)
        keep = vis.sum(0) >= 90
        d[f"U{key}_theta"] = s[keep] * np.pi / 8
        d[f"U{key}_q"] = np.array([np.nanpercentile(q[:, k], [25, 50, 75]) for k in np.where(keep)[0]])
        d[f"U{key}_qmean"] = np.array([np.nanmean(q[:, k]) for k in np.where(keep)[0]])
        d[f"U{key}_s"], d[f"U{key}_mean_m"] = s, m[:100].mean(0)
        d[f"U{key}_mean_c"] = c.mean(0)
    su = _load(os.path.join(U_DIR, "A_summary.json"))["raw"]
    d.update(U_q=np.array(su["q_all"]), U_theta_pair=np.array(su["theta_pair"], float))
    # ---- graph T, model H: couplings
    sh = _load(os.path.join(H_DIR, "A_summary.json"))["raw"]
    des = _load(os.path.join(RES, "design_T.json"))
    d.update(H_q=np.array(sh["q_all"]), H_theta_pair=np.array(sh["theta_pair"], float),
             H_theta=np.array(sh["theta_true_abs"]), T_xy=np.array(des["xy_graph"]), T_used=np.array(des["used"]),
             T_edges=np.array(des["edges"]))
    # ---- prepared patterns on graph T at pi/8
    bt = _load(os.path.join(U_DIR, "BC_summary.json"))["B"]
    d.update(BT_names=np.array(bt["names"]), BT_prep=np.array(bt["q_prep"]), BT_abs=np.array(bt["q_abs"]),
             BT_expect=np.array(bt["expect"]), BT_dev=np.array(bt["q_dev_s1"]), BT_half=np.array(bt["halfwidth"]),
             BT_se=np.array(bt["se_rel"]))
    # ---- low occupations (graph T, model U at pi/8)
    lz_path = os.path.join(U_DIR, "LZ_summary.json")
    lz = _load(lz_path) if os.path.exists(lz_path) else dict(q_prep=[], q_rel=[], se=[], k=[], q_dev=[])
    d.update(L_prep=np.array(lz["q_prep"]), L_rel=np.array(lz["q_rel"]), L_se=np.array(lz["se"]), L_k=np.array(lz["k"]),
             L_dev=np.array(lz["q_dev"]))
    # ---- 120 qubits
    ml = _load(os.path.join(RES, "batch26_chicago_n120_lattice", "graph_n120_dlist_c0.3_ibm_chicago_v2_model.json"))
    blob = _load(os.path.join(L_DIR, "A_raw.json"))
    m, e = _folded(blob)
    flip = np.zeros(120)
    flip[np.array(blob["start"])] = (1 - m[:120, 0]) / 2
    d.update(L120_flip=flip)
    return d


def main():
    import matplotlib.pyplot as plt
    fs.use()
    d = fs.cached("fig7_thermometry", compute)
    kg = [str(v) for v in d["BT_names"]].index("grad")
    kG = [str(v) for v in d["B_names"]].index("grad")

    fig, axs = plt.subplots(3, 4, figsize=(16, 9))
    axs = axs.ravel()

    ax = axs[0]
    ax.errorbar(d["BT_expect"][kg], d["BT_abs"][kg], yerr=d["BT_se"][kg], fmt="o", ms=3, label="qubits")
    ax.plot([0, 0.4], [0, 0.4], "k-", label="identity")
    ax.set(xlabel="expected q_j", ylabel="read q_j", title="graph T, gradient pattern: read against expected")
    ax.legend()

    ax = axs[1]
    ax.plot(d["BT_expect"][kg], "o", ms=3, label="expected")
    ax.plot(d["BT_abs"][kg], "o", ms=3, label="read")
    ax.plot(d["BT_dev"], "o", ms=3, label="device part")
    ax.set(xlabel="qubit index j", ylabel="occupation q_j", title="graph T, gradient pattern per qubit")
    ax.legend()

    ax = axs[2]
    for k in range(4):
        line, = ax.plot(d["G_fine"], d["G_model"][k], label="degree %d, prediction" % d["G_deg"][k])
        ax.errorbar(d["G_s"], d["G_curves"][k], d["G_curves_err"][k], fmt="o", ms=3, color=line.get_color())
    ax.set(xlabel="evolution time t/t0", ylabel="<Z_j>", title="design G: single-qubit average in time")
    ax.legend(fontsize=6)

    ax = axs[3]
    x, q = d["UA_theta"] / np.pi, d["UA_q"]
    ax.errorbar(x, q[:, 1], [q[:, 1] - q[:, 0], q[:, 2] - q[:, 1]], fmt="o-", label="median, quartiles")
    ax.set(xlabel="coupling angle theta / pi", ylabel="read q_j", title="graph T, model U: read against angle")
    ax.legend()

    ax = axs[4]
    ax.plot(d["UAext_s"] / 8, d["UAext_mean_c"], "-", label="bare circuit")
    ax.plot(d["UAext_s"] / 8, d["UAext_mean_m"], "o", label="measured")
    ax.set(xlabel="coupling angle theta / pi", ylabel="mean of <Z_j> over qubits", title="mean average against angle")
    ax.legend()

    ax = axs[5]
    for k, name in enumerate(d["B_names"]):
        ax.plot(d["B_prep"][k], d["B_rel"][k], ".", label=str(name))
    ax.plot(d["L_prep"], d["L_rel"], ".", label="low occupations")
    ax.plot([0, 0.3], [0, 0.3], "k-", label="identity")
    ax.set(xlabel="prepared occupation", ylabel="read while interacting", title="design G: read against prepared")
    ax.legend(fontsize=6)

    ax = axs[6]
    floor = d["C_floor"][None, :]
    unc = (d["C_unc"] - floor) / (1 - 2 * floor)
    ax.plot(unc.ravel(), d["B_rel"].ravel(), ".", label="qubits")
    ax.plot([0, 0.33], [0, 0.33], "k-", label="identity")
    ax.set(xlabel="read with no gates (uncoupled)", ylabel="read while interacting", title="design G: interacting against uncoupled")
    ax.legend()

    ax = axs[7]
    for kk in (1, 2, 3):
        mk = d["L_k"] == kk
        ax.hist(d["L_rel"][mk], bins=np.linspace(-0.005, 0.07, 31), alpha=0.6, label="prepared %d/64" % kk)
        ax.axvline(kk / 64, color="C%d" % (kk - 1))
    ax.set(xlabel="read q_j", ylabel="qubits", title="graph T, model U: low occupations")
    ax.legend()

    ax = axs[8]
    ax.plot(d["H_theta"] / np.pi, d["H_theta_pair"] / np.pi, "o", ms=3, label="couplings")
    ax.plot([0, 0.2], [0, 0.2], "k-", label="identity")
    ax.set(xlabel="programmed coupling theta / pi", ylabel="learned coupling theta / pi",
           title="graph T, model H: learned against programmed couplings")
    ax.legend()

    ax = axs[9]
    ax.plot(d["L120_flip"], "o", ms=3)
    ax.set(xlabel="qubit index", ylabel="flip rate", title="120 qubits: flip rate per qubit")

    ax = axs[10]
    ax.plot(d["B_prep"][kG], "o", ms=3, label="prepared")
    ax.plot(d["B_abs"][kG], "o", ms=3, label="read while interacting")
    ax.set(xlabel="qubit index", ylabel="occupation", title="design G, gradient pattern per qubit")
    ax.legend()
    axs[11].axis("off")
    fig.tight_layout()
    fs.save(fig, os.path.join(HERE, "figures"), "fig7_thermometry.png")
    inside = np.abs(d["BT_abs"][kg] - d["BT_expect"][kg]) < d["BT_half"]
    print("gradient at pi/8: inside interval %d of %d" % (inside.sum(), len(inside)))


if __name__ == "__main__":
    main()
