"""Model on a processor (ibm_phoenix, 102 qubits, theta = pi/16): plain plots of the stored numbers.

Source: hardware_runs/results/batch9/ (102-qubit run) and batch8/ (120-qubit run); the arrays are
recomputed from the stored expectation values, checked against the run summary and stored in
data/fig5_phoenix_run.npz.  Plots (figures/fig5_device.png):
device occupation per qubit (raw / mitigated), learned against realized occupation, parity
excess against order, measured against predicted parity, flip rate for input bit 1 against 0,
and the 120-qubit device occupation per qubit.  The numbers quoted in the paper go to
data/fig5_phoenix_numbers.json.

    python make_fig5_device.py [--recompute]
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402
import deviceutils as U  # noqa: E402

RUN = os.path.join(ROOT, "hardware_runs", "results", "batch9", "device_nall_x18_ibm_phoenix_v4_")
RUN_FULL = os.path.join(ROOT, "hardware_runs", "results", "batch8", "device_nall_ibm_phoenix_v4_")
ANGLE = "pi/16"
ARMS = ["raw", "mitigated"]
N_SHOW = 12                    # qubits shown in the main text: evenly spaced in label order
DELTA = 0.05
LN = dict(raw="no mitigation", mitigated="with mitigation")


def load(prefix, name):
    with open(prefix + name + ".json") as f:
        return json.load(f)


def analyse(prefix):
    """Recompute everything from the stored expectation values of one run."""
    cal, summ = load(prefix, "anglesweep"), load(prefix, "summary")
    n, shots, th = summ["n"], summ["shots"], summ["angles"][ANGLE]
    sets = [tuple(s) for s in cal["sets"]]
    edges = [tuple(e) for e in cal["edges"]]
    order = np.array([len(s) for s in sets])
    held = order > 1
    hsets = [s for s in sets if len(s) > 1]
    c = np.array([U.c_coeff(S, edges, th) for S in sets])
    c1 = c[:n]
    Yc, thc = np.array(cal["Y"]), np.array(cal["theta"])
    sign_c = np.array([(-1.0) ** Yc[:, list(S)].sum(axis=1) for S in sets])
    cols, ref = np.isclose(thc, th), np.isclose(thc, 0)
    flagged = set(summ.get("flagged_qubits", []))          # same sets for both arms
    out = dict(par_clean=np.array([not (set(S) & flagged) for S in hsets]), n=n, shots=shots, cal_shots=cal["shots"], cal_runs=int(cols.sum()), theta=th, order=order[held],
               c1=c1, c_held=c[held], q_target=np.array(summ["q_target"]), patch=np.array(cal["patch"]),
               edges=np.array(edges), deg=np.bincount(np.array(edges).ravel(), minlength=n))
    for arm in ARMS:
        a = cal["arms"][arm]
        m = np.array(a["m"], float)
        u = np.array(a["uncertainty"], float).reshape(m.shape)
        mc = m * sign_c
        q_dev = U.q_from_m(mc[:n, cols].mean(axis=1), c1)
        e_mean = np.sqrt((u[:, cols] ** 2).sum(axis=1)) / cols.sum()
        pred0 = np.array([c[k] * np.prod(1 - 2 * q_dev[list(sets[k])]) for k in np.where(held)[0]])
        out.update({f"q_spam_{arm}": (1 - mc[:n, ref].mean(axis=1)) / 2, f"q_dev_{arm}": q_dev,
                    f"se_dev_{arm}": e_mean[:n] / (2 * c1), f"cal_meas_{arm}": mc[held][:, cols].mean(axis=1),
                    f"cal_pred_{arm}": pred0, f"cal_single_ratio_{arm}": mc[:n, cols].mean(axis=1) / c1,
                    f"label_ok_{arm}": bool(m[0, 1] < 0 and m[n - 1, 2] < 0)})
        # input sweep
        b = load(prefix, "inputs_" + arm)
        M = np.array(b["arms"][arm]["m"], float)
        E = np.array(b["arms"][arm]["uncertainty"], float).reshape(M.shape)
        Y = np.array(b["Y"])
        w = np.array(summ["input_runs"][arm]["weights"][0], float) if "input_runs" in summ else np.ones(len(Y))
        assert np.array_equal(Y, np.array(summ["input_runs"][arm]["Y"][0])) if "input_runs" in summ else True
        wm = lambda x: (x * w).sum(axis=-1) / w.sum()
        k_eff = w.sum() ** 2 / (w ** 2).sum()
        sign = np.array([(-1.0) ** Y[:, list(S)].sum(axis=1) for S in sets])
        corr = M * sign
        learned = U.q_from_m(wm(M[:n]), c1)
        q_run = U.q_from_m(wm(corr[:n]), c1)
        real = U.compose(q_dev, wm(Y.T))
        half = U.hoeffding_halfwidth(c1, n, shots * k_eff, DELTA) + U.hoeffding_halfwidth(c1, n, cal["shots"] * cols.sum(), DELTA)
        pred = np.array([c[k] * np.prod(1 - 2 * q_run[list(sets[k])]) for k in np.where(held)[0]])
        meas = wm(corr[held])
        sem = np.sqrt(((corr - wm(corr)[:, None]) ** 2 * w ** 2).sum(axis=1) * len(w) / (len(w) - 1)) / w.sum()
        sem = np.maximum(sem, np.sqrt((E ** 2 * w ** 2).sum(axis=1)) / w.sum())
        err = np.hypot(sem[held], U.prediction_error(pred, q_run, sem[:n] / (2 * c1), hsets))
        q = 0.5 * (1 - corr[:n] / c1[:, None])
        q0 = np.array([q[j, Y[:, j] == 0].mean() for j in range(n)])
        q1 = np.array([q[j, Y[:, j] == 1].mean() if (Y[:, j] == 1).any() else np.nan for j in range(n)])
        out.update({f"learned_{arm}": learned, f"real_{arm}": real, f"half_{arm}": half, f"q_run_{arm}": q_run,
                    f"se_learned_{arm}": sem[:n] / (2 * c1), f"ybar_{arm}": wm(Y.T), f"par_meas_{arm}": meas,
                    f"par_pred_{arm}": pred, f"par_err_{arm}": err, f"runs_{arm}": len(w), f"k_eff_{arm}": k_eff,
                    f"q_bit0_{arm}": q0, f"q_bit1_{arm}": q1,
                    })
        s = summ["arms"][arm][ANGLE]                      # the stored summary numbers must agree
        for key, mine in (("q_dev_sweep", q_dev), ("q_learned", learned), ("q_realised_target", real),
                          ("half_width", half), ("parity_meas", meas), ("parity_pred", pred), ("parity_err", err)):
            assert np.allclose(s[key], mine, atol=1e-9), (arm, key)
    return out, summ


def compute():
    d, summ = analyse(RUN)
    lat = load(RUN, "lattice")
    n = d["n"]
    xy_dev = np.array(lat["device_xy"], float)
    # free drawing of the model graph, frozen here 
    import rustworkx as rx
    G = rx.PyGraph()
    G.add_nodes_from(range(n))
    G.add_edges_from_no_data([tuple(int(v) for v in e) for e in d["edges"]])
    rng = np.random.default_rng(4)
    xy0 = xy_dev[d["patch"]]
    xy0 = (xy0 - xy0.mean(axis=0)) / np.ptp(xy0)
    pos = rx.spring_layout(G, pos={j: (xy0[j] + 0.04 * rng.normal(size=2)).tolist() for j in range(n)},
                           k=0.9 / math.sqrt(n), num_iter=600, seed=4, scale=1.0)
    d["xy_graph"] = np.array([pos[j] for j in range(n)])
    d["xy_dev"] = xy_dev
    d["dev_edges"] = np.array(lat["device_edges"])
    d["excluded"] = np.array(lat["excluded_qubits"])
    d["flagged"] = np.array(summ["flagged_qubits"], int)
    # the 120-qubit run: device occupations only
    full = load(RUN_FULL, "summary")
    for arm in ARMS:
        d[f"full_q_dev_{arm}"] = np.array(full["arms"][arm][ANGLE]["q_dev_sweep"])
        d[f"full_q_spam_{arm}"] = np.array(full["q_spam"][arm])
    d["full_flagged"] = np.array(sorted(set(np.where((d["full_q_dev_raw"] > 0.05) | (np.abs(d["full_q_dev_mitigated"]) > 0.05)
                                                     | (d["full_q_spam_raw"] > 0.05) | (np.abs(d["full_q_spam_mitigated"]) > 0.05))[0])))
    return {k: (np.asarray(v) if not isinstance(v, (int, float, bool, str)) else v) for k, v in d.items()}


def numbers(D):
    """Every number quoted in the text, from the cached data."""
    n, o = int(D["n"]), D["order"]
    N = dict(n=n, couplers=int(len(D["edges"])), cz=2 * int(len(D["edges"])),
             degree_counts=np.bincount(D["deg"]).tolist(), excluded=D["excluded"].tolist(),
             full_flagged=D["full_flagged"].tolist(), flagged_this_run_physical=D["patch"][D["flagged"]].tolist(),
             shots=int(D["shots"]), cal_shots=int(D["cal_shots"]), cal_runs=int(D["cal_runs"]),
             held_sets={int(k): int((o == k).sum()) for k in sorted(set(o))},
             q_target_range=[float(D["q_target"].min()), float(D["q_target"].max())],
             c_min=float(D["c1"].min()), c_max=float(D["c1"].max()))
    for arm in ARMS:
        dq = D[f"learned_{arm}"] - D[f"real_{arm}"]
        rel = D[f"par_meas_{arm}"] / D[f"par_pred_{arm}"] - 1
        z = (D[f"par_meas_{arm}"] - D[f"par_pred_{arm}"]) / D[f"par_err_{arm}"]
        b = D[f"q_bit1_{arm}"] - D[f"q_bit0_{arm}"]
        ok = np.isfinite(b)
        keep = D["par_clean"]                         # sets without a flagged qubit
        N[arm] = dict(
            labelling_ok=bool(D[f"label_ok_{arm}"]), input_runs=int(D[f"runs_{arm}"]),
            q_theta0_mean=float(D[f"q_spam_{arm}"].mean()),
            q_dev_mean=float(D[f"q_dev_{arm}"].mean()), q_dev_median=float(np.median(D[f"q_dev_{arm}"])),
            q_dev_min=float(D[f"q_dev_{arm}"].min()), q_dev_max=float(D[f"q_dev_{arm}"].max()),
            q_dev_se=float(D[f"se_dev_{arm}"].mean()),
            single_over_ideal=float(D[f"cal_single_ratio_{arm}"].mean()),
            cal_parity_over_ideal={int(k): float((D[f"cal_meas_{arm}"] / D["c_held"])[o == k].mean()) for k in sorted(set(o))},
            cal_parity_over_flipmodel={int(k): float((D[f"cal_meas_{arm}"] / D[f"cal_pred_{arm}"])[o == k].mean()) for k in sorted(set(o))},
            spectrum_rms=float(np.sqrt((dq ** 2).mean())), spectrum_max=float(np.abs(dq).max()),
            spectrum_mean=float(dq.mean()), half_width_max=float(D[f"half_{arm}"].max()),
            half_width_min=float(D[f"half_{arm}"].min()),
            inside=int((np.abs(dq) <= D[f"half_{arm}"]).sum()),
            outside_physical=D["patch"][np.abs(dq) > D[f"half_{arm}"]].tolist(),
            nominal_rms=float(np.sqrt(((D[f"learned_{arm}"] - D["q_target"]) ** 2).mean())),
            parity_excess_mean={int(k): float(rel[keep & (o == k)].mean()) for k in sorted(set(o))},
            parity_excess_mean_all_sets={int(k): float(rel[o == k].mean()) for k in sorted(set(o))},
            parity_excess_median=float(np.median(rel[keep])), parity_excess_max=float(rel[keep].max()),
            parity_frac_above_5pct=float((rel[keep] > 0.05).mean()),
            parity_rms_z={int(k): float(np.sqrt((z[keep & (o == k)] ** 2).mean())) for k in sorted(set(o))},
            parity_sets_used=int(keep.sum()),
            input_bit_effect=float(b[ok].mean()), input_bit_effect_se=float(b[ok].std(ddof=1) / math.sqrt(ok.sum())),
            drift_rms=float(np.sqrt(((D[f"q_run_{arm}"] - D[f"q_dev_{arm}"]) ** 2).mean())))
    return N



def main():
    import matplotlib.pyplot as plt
    fs.use()
    D = fs.cached("fig5_phoenix_run", compute)
    N = numbers(D)
    with open(os.path.join(HERE, "data", "fig5_phoenix_numbers.json"), "w") as f:
        json.dump(N, f, indent=1)
    n, o = int(D["n"]), D["order"]
    keep = D["par_clean"]
    ks = np.array(sorted(set(o)))

    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    ax = axs[0, 0]
    for arm in ARMS:
        ax.plot(np.arange(n), D[f"q_dev_{arm}"], "o", ms=3, label=LN[arm])
    ax.set(xlabel="qubit index j", ylabel="device occupation q_dev", title="device occupation per qubit")
    ax.legend()

    ax = axs[0, 1]
    for arm in ARMS:
        ax.errorbar(D[f"real_{arm}"], D[f"learned_{arm}"], yerr=D[f"se_learned_{arm}"], fmt="o", ms=3, label=LN[arm])
    lim = [0.03, 0.2]
    ax.plot(lim, lim, "k-", label="identity")
    ax.set(xlabel="realized target q_j", ylabel="learned q_j", title="learned against realized occupation")
    ax.legend()

    ax = axs[0, 2]
    for arm in ARMS:
        rel = 100 * (D[f"par_meas_{arm}"] / D[f"par_pred_{arm}"] - 1)
        ax.plot(ks, [np.median(rel[keep & (o == k)]) for k in ks], "o-", label=LN[arm])
    ax.set(xlabel="order |S|", ylabel="median parity excess (%)", title="parity excess against order")
    ax.legend()

    ax = axs[1, 0]
    for arm in ARMS:
        ax.errorbar(D[f"par_pred_{arm}"][keep], D[f"par_meas_{arm}"][keep], yerr=D[f"par_err_{arm}"][keep], fmt="o", ms=3,
                    label=LN[arm])
    lim = [0.25, 0.85]
    ax.plot(lim, lim, "k-", label="identity")
    ax.set(xlabel="predicted <Z_S>", ylabel="measured <Z_S>", title="measured against predicted parity")
    ax.legend()

    ax = axs[1, 1]
    for arm in ARMS:
        ok = np.isfinite(D[f"q_bit1_{arm}"])
        ax.plot(D[f"q_bit0_{arm}"][ok], D[f"q_bit1_{arm}"][ok], "o", ms=3, label=LN[arm])
    lim = [-0.03, 0.09]
    ax.plot(lim, lim, "k-", label="identity")
    ax.set(xlabel="flip rate, input bit y_j = 0", ylabel="flip rate, input bit y_j = 1", title="flip rate for input bit 1 against 0")
    ax.legend()

    ax = axs[1, 2]
    for arm in ARMS:
        ax.plot(np.arange(120), D[f"full_q_dev_{arm}"], "o", ms=3, label=LN[arm])
    ax.set(xlabel="qubit index (120-qubit run)", ylabel="device occupation q_dev", title="device occupation, all 120 qubits")
    ax.legend()
    fig.tight_layout()
    fs.save(fig, os.path.join(HERE, "figures"), "fig5_device.png")


if __name__ == "__main__":
    main()
