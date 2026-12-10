"""Appendix checks of the model against exact results and simulations: plain plots of the stored numbers.

Each group computes its arrays from the stored results (results/<folder>), keeps them in
data/<file>.npz, and draws one plain axes per dependence into figures/<file>.png.

    learning     figA_learning (results/e1, e5): total variation (exact error and upper bound) against
                 training samples for three lattices; relative entropy of the 4x8 and 4x16 strips
    window       figA_window (read directly from results/e3, e4): distance to uniform against occupation
                 q (pi/8 and Clifford circuits); distance of the best classical surrogate against q
    heldout      figA_heldout (results/e7): predicted against true parity averages for the square and
                 heavy-hex lattices; rms prediction error against size of the qubit set
    sparse       figA_sparse (results/e9, results/phase1): collision ratio against qubits (formula),
                 formula against sampled circuits, learning error against training samples
    deployment   figA_deployment (results/e6, e7, e12): error under noise (sampling floor, direct,
                 compensated) and consistency D2 for four noise cases
    hardware     figA_hardware (results/e24): occupation error against angle, coupling residuals,
                 polarization residuals, and shift between two preparations (processor noise models)
    molecular    figA_molecular (results/e20): true and learned polarizations and couplings, 12 spins
    tree60       figA_tree60 (results/e20): predicted against true pair averages at withheld times,
                 polarization error per site, coupling error against Cramer-Rao bound (60 spins)
    shots        figA_shots (results/e20): TVD at withheld times, rms coupling error and pair-average
                 error against total samples, for three coupling scales

    python make_figA_validation.py [name ...] [--recompute]
"""
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

fs.use()
FIGS = os.path.join(HERE, "figures")
LN2 = math.log(2)
G0 = 12.0                   # largest coupling of the register simulations (stored in Hz); figures show g/g0


def load(*parts):
    with open(os.path.join(RES, *parts), encoding="utf-8") as f:
        return json.load(f)


def grid(n, nrow=1):
    """Figure with n axes in rows of about 4 inches by 3 inches per axes."""
    ncol = -(-n // nrow)
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    return fig, list(axes.ravel())


def errs(hat, lo, hi):
    return [np.clip(hat - lo, 0, None), np.clip(hi - hat, 0, None)]


# ---------------------------------------------------------------------------
# prediction beyond the fit
# ---------------------------------------------------------------------------
FAMS = ["pairs", "connected_3", "connected_6", "connected_8"]
SIZES = [2, 3, 6, 8]
MODELS = ["learned_singles_only", "pairwise_maxent", "fourier_l4_given_qhat", "independent_bits"]


def heldout_data():
    out = {}
    for tag, fname in (("sq", "e7a_square_4x4.json"), ("hh", "e7a_heavyhex_16.json")):
        d = load("e7", fname)
        b = d["per_M"]["1000000"]
        out[tag + "_radius"] = b["hoeffding_moment_radius"]
        out[tag + "_signal"] = np.array([d["true_moments"][f]["rms_true"] for f in FAMS])
        for f in FAMS:
            out["%s_true_%s" % (tag, f)] = np.array(d["true_moments"][f]["true"])
        for m in MODELS:
            fam = b["models"][m]["families"]
            out["%s_rms_%s" % (tag, m)] = np.array([fam[f]["rms_err"] for f in FAMS])
            for f in FAMS:
                out["%s_pred_%s_%s" % (tag, m, f)] = np.array([np.nan if v is None else v for v in (fam[f]["pred"] or [])], dtype=float)
    return out


def fig_heldout():
    D = fs.cached("figA_heldout", heldout_data)
    fig, axes = grid(4, 2)
    lim = (1e-3, 0.4)
    for ax, tag, name in zip(axes[:2], ("sq", "hh"), ("4x4 square", "16-qubit heavy hexagon")):
        ax.plot(lim, lim, "k-", lw=0.8, label="exact")
        for m, lab in (("learned_singles_only", "this model"), ("pairwise_maxent", "pairwise model")):
            t, p = [], []
            for f in FAMS:
                tt, pp = D["%s_true_%s" % (tag, f)], D["%s_pred_%s_%s" % (tag, m, f)]
                if len(pp) == len(tt) and len(tt):
                    t.append(tt)
                    p.append(pp)
            t, p = np.concatenate(t), np.concatenate(p)
            ok = np.isfinite(p) & (p > 0)
            ax.plot(t[ok], p[ok], "o", ms=3, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_xlabel("true parity average")
        ax.set_ylabel("predicted parity average")
        ax.set_title("prediction, " + name)
        ax.legend()
    for ax, tag, name in zip(axes[2:], ("sq", "hh"), ("4x4 square", "16-qubit heavy hexagon")):
        x = np.arange(len(SIZES))
        ax.plot(x, D[tag + "_signal"], "k-", label="size of true averages")
        ax.axhline(float(D[tag + "_radius"]), color="gray", ls=":", label="sampling resolution")
        for m in MODELS:
            ax.plot(x, D["%s_rms_%s" % (tag, m)], "o-", ms=3, label=m)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([str(s) for s in SIZES])
        ax.set_xlabel("size of qubit set |S|")
        ax.set_ylabel("rms prediction error")
        ax.set_title("error by set size, " + name)
        ax.legend(fontsize=6)
    fig.tight_layout()
    fs.save(fig, FIGS, "figA_heldout.png")


# ---------------------------------------------------------------------------
# sparse family
# ---------------------------------------------------------------------------
def alpha_formula(n, p):
    from scipy.special import gammaln
    ms = np.arange(n + 1)
    logbin = gammaln(n + 1) - gammaln(ms + 1) - gammaln(n - ms + 1) - n * math.log(2)
    out, l1p = 0.0, math.log1p(-p)
    for m, lw in zip(ms, logbin):
        if lw < -60:
            continue
        ks = np.arange(m + 1)
        out += math.exp(lw) * np.exp(gammaln(m + 1) - gammaln(ks + 1) - gammaln(m - ks + 1)
                                     + ks * (m - ks) * l1p).sum()
    return out


GAMMAS = [1.5, 2.0, 2.5, 3.0]


def sparse_data():
    ns = np.unique(np.round(np.logspace(math.log10(8), math.log10(4096), 60)).astype(int))
    nz = np.arange(8, 33)
    out = dict(ns=ns, nz=nz)
    for g in GAMMAS:
        out["curve_%g" % g] = np.array([alpha_formula(int(n), g * math.log(n) / n) for n in ns])
        out["zoom_%g" % g] = np.array([alpha_formula(int(n), g * math.log(n) / n) for n in nz])
    mc = []
    with open(os.path.join(RES, "phase1", "p1b_anticoncentration.txt"), encoding="utf-8") as f:
        for line in f:
            m = re.match(r"gamma=([\d.]+) n=(\d+): MC mean Z0 = ([\d.]+) \+/- ([\d.]+) "
                         r"\(min ([\d.]+), max ([\d.]+), (\d+) seeds", line)
            if m:
                mc.append([float(v) for v in m.groups()])
    out["mc"] = np.array(mc)            # gamma, n, mean, standard error, min, max, seeds
    inst = load("e9", "instances.json")
    Ms = sorted(int(k) for k in inst[0]["per_M"])
    out["Ms"] = np.array(Ms)
    out["inst_n"] = np.array([r["n"] for r in inst])
    out["inst_tv"] = np.array([[r["per_M"][str(M)]["tv"] for M in Ms] for r in inst])
    return out


def fig_sparse():
    D = fs.cached("figA_sparse", sparse_data)
    fig, (ax, zx, bx) = grid(3)
    for g in GAMMAS:
        ax.plot(D["ns"], D["curve_%g" % g], label="gamma = %g" % g)
    ax.axhline(2.0, color="gray", ls=":", label="Porter-Thomas")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("qubits n")
    ax.set_ylabel("collision ratio, ensemble mean")
    ax.set_title("exact formula")
    ax.legend()

    mc = D["mc"]
    for k, g in enumerate((2.5, 3.0)):
        zx.plot(D["nz"], D["zoom_%g" % g], color="C%d" % k, label="formula, gamma = %g" % g)
        rows = mc[np.abs(mc[:, 0] - g) < 1e-9]
        zx.errorbar(rows[:, 1], rows[:, 2], yerr=rows[:, 3], fmt="o", ms=3, color="C%d" % k, capsize=2,
                    label="sampled circuits, gamma = %g" % g)
    zx.axhline(2.0, color="gray", ls=":", label="Porter-Thomas")
    zx.set_xlabel("qubits n")
    zx.set_ylabel("collision ratio Z0")
    zx.set_title("formula and sampled circuits")
    zx.legend(fontsize=6, loc="upper right")

    Ms = D["Ms"]
    for k, n in enumerate((12, 16, 20, 24)):
        rows = D["inst_tv"][D["inst_n"] == n]
        bx.plot(Ms, rows.mean(axis=0), "o-", ms=3, color="C%d" % k, label="n = %d (mean of instances)" % n)
    g = np.array([1e5, 4e6])
    bx.plot(g, 0.012 * (g / 1e5) ** -0.5, "k--", label="M^-1/2")
    bx.axhline(0.147, color="gray", ls=":", label="target to base distribution")
    bx.set_xscale("log")
    bx.set_yscale("log")
    bx.set_xlabel("training samples M")
    bx.set_ylabel("error of learned model (TV)")
    bx.set_title("learning at low temperature")
    bx.legend(fontsize=6)
    fig.tight_layout()
    fs.save(fig, FIGS, "figA_sparse.png")


# ---------------------------------------------------------------------------
# generation under noise
# ---------------------------------------------------------------------------
def deployment_data():
    e7 = load("e7", "e7b_triangle.json")
    e12 = load("e12", "dryrun.json")
    e12b = load("e12", "dryrun_unselected_patch.json")
    e6 = load("e6", "results.json")

    def get_e7(profile, dep, field):
        b = e7
        for k in ("triangle", "profiles", "rows"):
            if isinstance(b, dict) and k in b:
                b = b[k]
        if isinstance(b, dict) and profile in b:
            return b[profile][dep][field]
        for row in b:
            if row.get("profile") == profile and row.get("deployment") == dep:
                return row[field]
        raise KeyError((profile, dep, field))

    def e7_floor():
        keys = ("empirical_tv_floor_at_M_dev", "empirical_tv_floor", "floor", "tv_floor")
        for k in keys:
            if k in e7:
                return e7[k]
        for v in e7.values():
            if isinstance(v, dict):
                for k in keys:
                    if k in v:
                        return v[k]
        raise KeyError("floor")

    naive, comp, floors, d2 = [], [], [], []
    for prof, src in [("x_type", None), ("full", None), (None, e12b), (None, e12)]:
        if prof is not None:
            naive.append(get_e7(prof, "naive", "deployment_tv_vs_learned"))
            comp.append(get_e7(prof, "compensated", "deployment_tv_vs_learned"))
            floors.append(e7_floor())
            d2.append(e6["thermometry"][prof]["d2_max"])
        else:
            naive.append(src["stageB"]["naive"]["deployment_tv_vs_learned"])
            comp.append(src["stageB"]["compensated"]["deployment_tv_vs_learned"])
            floors.append(src["stageA"]["empirical_tv_floor"])
            d2.append(src["thermometry"]["d2_max"])
    return dict(naive=np.array(naive), comp=np.array(comp), floors=np.array(floors), d2=np.array(d2))


def fig_deployment():
    D = fs.cached("figA_deployment", deployment_data)
    names = ["flip noise", "other noise", "blind patch", "selected patch"]
    fig, (ax, bx) = grid(2)
    x = np.arange(4)
    w = 0.27
    ax.bar(x - w, D["floors"], width=w, label="sampling floor")
    ax.bar(x, D["naive"], width=w, label="direct")
    ax.bar(x + w, D["comp"], width=w, label="compensated")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=6)
    ax.set_ylabel("error (TV)")
    ax.set_title("error under noise")
    ax.legend()
    bx.bar(x, D["d2"])
    bx.axhline(0.03, color="k", ls="--", label="threshold 0.03")
    bx.set_xticks(x)
    bx.set_xticklabels(names, fontsize=6)
    bx.set_ylabel("consistency D2")
    bx.set_title("consistency with flip noise")
    bx.legend()
    fig.tight_layout()
    fs.save(fig, FIGS, "figA_deployment.png")


# ---------------------------------------------------------------------------
# accuracy against data
# ---------------------------------------------------------------------------
GEOMS = [("square_3x4", r"$3\times4$", "s"), ("square_4x4", r"$4\times4$", "o"),
         ("heavyhex_16", "heavy hex.", "h")]


def learning_data():
    out = {}
    for key, _, _ in GEOMS:
        d = load("e1", key, "mixed.json")
        Ms = sorted(int(k) for k in d["per_M"])
        out[key + "_M"] = np.array(Ms)
        for q in ("tv_mean", "tv_max", "l1_mean"):
            out["%s_%s" % (key, q)] = np.array([d["per_M"][str(M)][q] for M in Ms])
    rows = [load("e5", "strip_4x8.json"), load("e5", "strip_4x16.json")]
    out["strip_n"] = np.array([r["n"] for r in rows])
    out["strip_kl_nats"] = np.array([r["kl"] for r in rows])
    out["strip_kl_ci_nats"] = np.array([r["kl_ci"] for r in rows])
    out["strip_block_tv_max"] = np.array([r["block_tv_max"] for r in rows])
    out["strip_block_tv_mean"] = np.array([r["block_tv_mean"] for r in rows])
    return out


def fig_learning():
    D = fs.cached("figA_learning", learning_data)
    fig, (ax, bx) = grid(2)
    for k, (key, lab, mk) in enumerate(GEOMS):
        M = D[key + "_M"]
        ax.plot(M, D[key + "_l1_mean"], marker=mk, ls="--", color="C%d" % k, label=lab + ", upper bound")
        ax.plot(M, D[key + "_tv_mean"], marker=mk, color="C%d" % k, label=lab + ", exact error")
    xs = np.array([1e4, 1e6])
    ax.plot(xs, 0.0125 * (xs / 1e4) ** -0.5, "k:", label="M^-1/2")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training samples M")
    ax.set_ylabel("total variation")
    ax.set_title("error against training samples")
    ax.legend(fontsize=6)
    bx.errorbar(D["strip_n"], D["strip_kl_nats"] / LN2, yerr=D["strip_kl_ci_nats"] / LN2, fmt="o", capsize=3)
    bx.set_xticks(D["strip_n"])
    bx.set_xlabel("qubits n")
    bx.set_ylabel("relative entropy (bits)")
    bx.set_title("relative entropy of the strips")
    fig.tight_layout()
    fs.save(fig, FIGS, "figA_learning.png")


# ---------------------------------------------------------------------------
# tests on processor noise models
# ---------------------------------------------------------------------------
RUNS = [("sh", "Sherbrooke", "e24_FakeSherbrooke.json"), ("to", "Torino", "e24_FakeTorino.json")]
ANGS = ["pi/16", "pi/12", "pi/8"]


def hardware_data():
    out = {}
    for tag, _, fname in RUNS:
        d = load("e24", fname)
        out[tag + "_err"] = np.array([d["P2"]["by_angle"][a]["max_abs_err_q"] for a in ANGS])
        out[tag + "_rms"] = np.array([d["P2"]["by_angle"][a]["rms_err_q"] for a in ANGS])
        out[tag + "_half"] = np.array([d["P2"]["by_angle"][a]["hoeffding_half_width_max"] for a in ANGS])
        p3 = d["P3"]
        out[tag + "_J_enc"] = np.array(p3["J_enc_hz"])
        out[tag + "_J_hat"] = np.array(p3["device"]["J_hat_hz"])
        out[tag + "_J_se"] = np.array(p3["device"]["cr_se_J_hz"])
        out[tag + "_r_enc"] = np.array(p3["r_enc"])
        out[tag + "_r_raw"] = np.array(p3["device"]["r_hat"])
        out[tag + "_r_cor"] = np.array(p3["device"]["r_hat_corrected"])
        p4 = d["P4"]
        v = p4["pi/12"]
        out[tag + "_shift"] = np.array(v["delta_r_hat"])
        out[tag + "_shift_lo"] = np.array(v["delta_lo"])
        out[tag + "_shift_hi"] = np.array(v["delta_hi"])
        out[tag + "_shift_sites"] = np.array(v["true_sites"])
        out[tag + "_shift_enc"] = p4["delta_r"]
    return out


def fig_hardware():
    D = fs.cached("figA_hardware", hardware_data)
    fig, (ax, bx, cx, dx) = grid(4)
    ang = np.arange(3)
    for k, (tag, name, _) in enumerate(RUNS):
        ax.plot(ang, D[tag + "_err"], "o-", color="C%d" % k, label=name + ", largest error")
        ax.plot(ang, D[tag + "_half"], "s--", color="C%d" % k, label=name + ", certified half-width")
        Je, Jh, se = D[tag + "_J_enc"], D[tag + "_J_hat"], D[tag + "_J_se"]
        order = np.argsort(Je)
        bx.errorbar(np.arange(len(Je)), ((Jh - Je) / G0)[order], yerr=3 * se[order] / G0, fmt="o", ms=3,
                    capsize=2, label=name)
    ax.set_xticks(ang)
    ax.set_xticklabels(ANGS)
    ax.set_xlabel("entangling angle theta")
    ax.set_ylabel("error of occupation q")
    ax.set_title("occupation error")
    ax.legend(fontsize=6)
    bx.axhline(0, color="k", lw=0.6)
    bx.set_xlabel("edge, ordered by coupling")
    bx.set_ylabel("recovered - encoded coupling (g0)")
    bx.set_title("coupling residuals (bars: 3 standard errors)")
    bx.legend(fontsize=6)

    re_ = D["sh_r_enc"]
    order = np.argsort(re_, kind="stable")
    x = np.arange(len(re_))
    cx.plot(x, (D["sh_r_raw"] - re_)[order], "o", ms=3, label="as measured")
    cx.plot(x, (D["sh_r_cor"] - re_)[order], "s", ms=3, label="corrected")
    cx.axhline(0, color="k", lw=0.6)
    cx.set_xlabel("site, ordered by encoded r")
    cx.set_ylabel("measured - encoded polarization")
    cx.set_title("polarization residuals (Sherbrooke)")
    cx.legend()

    dh = D["sh_shift"]
    sites = np.arange(len(dh))
    dx.errorbar(sites, dh, yerr=[dh - D["sh_shift_lo"], D["sh_shift_hi"] - dh], fmt="o", ms=3, capsize=2,
                label="measured shift")
    dx.plot(D["sh_shift_sites"], np.full(len(D["sh_shift_sites"]), float(D["sh_shift_enc"])), "r_", ms=10,
            label="encoded shift")
    dx.axhline(0, color="k", lw=0.6)
    dx.set_xlabel("site j (0-based)")
    dx.set_ylabel("shift of polarization")
    dx.set_title("shift between two preparations (Sherbrooke)")
    dx.legend(fontsize=6)
    fig.tight_layout()
    fs.save(fig, FIGS, "figA_hardware.png")


# ---------------------------------------------------------------------------
# spin registers
# ---------------------------------------------------------------------------
def molecular_data():
    from iqpgibbs import molecular as mol
    A = load("e20", "e20_partA.json")
    r = [x for x in A if x["scale"] == 0.3 and x["shots_total"] == 10 ** 6 and x["short_fraction"] is None][0]
    out = {"n": r["n"], "edges": np.array(mol.tree_edges(r["n"] // 2))}
    for k in ("r_true", "r_hat", "r_lo", "r_hi", "J_true", "J_hat", "J_lo", "J_hi"):
        out[k] = np.array(r[k], float)
    return out


def fig_molecular():
    D = fs.cached("figA_molecular", molecular_data)
    n = int(D["n"])
    fig, (bx, cx) = grid(2)
    x = np.arange(n)
    e = errs(D["r_hat"], D["r_lo"], D["r_hi"])
    bx.plot(x, D["r_true"], "o", label="true")
    bx.errorbar(x, D["r_hat"], yerr=e, fmt="s", ms=3, capsize=2, label="learned")
    bx.set_xlabel("site j (0-based)")
    bx.set_ylabel("polarization r_j")
    bx.set_title("polarizations, %d spins" % n)
    bx.legend()
    xe = np.arange(len(D["J_true"]))
    e = errs(D["J_hat"] / G0, D["J_lo"] / G0, D["J_hi"] / G0)
    cx.plot(xe, D["J_true"] / G0, "o", label="true")
    cx.errorbar(xe, D["J_hat"] / G0, yerr=e, fmt="s", ms=3, capsize=2, label="learned")
    cx.set_xlabel("edge e (0-based)")
    cx.set_ylabel("coupling g_e / g0")
    cx.set_title("couplings")
    cx.legend()
    fig.tight_layout()
    fs.save(fig, FIGS, "figA_molecular.png")


def tree60_data():
    from iqpgibbs import molecular as mol
    B = load("e20", "e20_partB.json")
    r = B[-1]
    n = r["n"]
    edges = mol.tree_edges(n // 2)
    out = {"n": n, "edges": np.array(edges), "shots_total": r["shots_total"]}
    for k in ("r_true", "r_hat", "r_lo", "r_hi", "J_true", "J_hat", "J_crb_se"):
        out[k] = np.array(r[k], float)
    out["held_ms"] = np.array([h["t_ms"] for h in r["held"]])
    for i, h in enumerate(r["held"]):
        t = h["t_ms"] * 1e-3
        out["pair_true_%d" % i] = mol.predict_edge_pairs(out["r_true"], np.pi * out["J_true"], [t], edges, n)[0]
        out["pair_pred_%d" % i] = mol.predict_edge_pairs(out["r_hat"], np.pi * out["J_hat"], [t], edges, n)[0]
    return out


def fig_tree60():
    D = fs.cached("figA_tree60", tree60_data)
    edges = [tuple(e) for e in D["edges"]]
    r_true, r_hat, J_true, J_hat = D["r_true"], D["r_hat"], D["J_true"], D["J_hat"]
    fig, (ax, bx, cx) = grid(3)
    lim = (-5e-3, 4.5e-3)
    ax.plot(lim, lim, "k-", lw=0.8, label="exact")
    for i in range(len(D["held_ms"])):
        ax.plot(D["pair_true_%d" % i], D["pair_pred_%d" % i], "o", ms=3,
                label="g0 t = %.2g" % (math.pi * G0 * 1e-3 * float(D["held_ms"][i])))
    ax.set_xlabel("true pair average")
    ax.set_ylabel("predicted pair average")
    ax.set_title("pair averages at withheld times")
    ax.legend()

    order = np.argsort(r_true, kind="stable")
    e = errs(r_hat, D["r_lo"], D["r_hi"])
    bx.errorbar(np.arange(len(r_true)), (r_hat - r_true)[order], yerr=[e[0][order], e[1][order]], fmt="o", ms=3,
                capsize=0, elinewidth=0.5)
    bx.axhline(0, color="k", lw=0.6)
    bx.set_xlabel("site, ordered by true polarization")
    bx.set_ylabel("learned - true polarization")
    bx.set_title("polarization error (bootstrap intervals)")

    rmin = np.array([min(abs(r_true[a]), abs(r_true[b])) for a, b in edges])
    weak = rmin < 0.02
    err = np.maximum(np.abs(J_hat - J_true), 1e-3) / G0
    se = D["J_crb_se"] / G0
    g = np.array([8e-3, 1.0]) / G0
    cx.plot(g, g, "k-", lw=0.8, label="1 sigma")
    cx.plot(g, 3 * g, "k--", lw=0.8, label="3 sigma")
    cx.plot(se[~weak], err[~weak], "o", ms=3, label="both ends polarized")
    cx.plot(se[weak], err[weak], "s", ms=3, label="weak end")
    cx.set_xscale("log")
    cx.set_yscale("log")
    cx.set_xlabel("Cramer-Rao bound (g0)")
    cx.set_ylabel("coupling error (g0)")
    cx.set_title("coupling error against bound")
    cx.legend(fontsize=6)
    fig.tight_layout()
    fs.save(fig, FIGS, "figA_tree60.png")


# ---------------------------------------------------------------------------
# sample budget at twelve spins
# ---------------------------------------------------------------------------
SCALES = [1.0, 0.3, 0.1]


def shots_data():
    A = load("e20", "e20_partA.json")
    out = {}
    for scale in SCALES:
        for sf, tag in ((None, "eq"), (0.5, "half")):
            key = "s%g_%s" % (scale, tag)
            cols = {k: [] for k in ("M", "tv", "je", "crb", "pe", "ds")}
            for total in sorted({q["shots_total"] for q in A}):
                rows = [q for q in A if q["scale"] == scale and q["shots_total"] == total
                        and q["short_fraction"] == sf]
                if not rows:
                    continue
                cols["M"].append(total)
                cols["tv"].append(np.mean([max(h["TV"] for h in q["held"]) for q in rows]))
                cols["je"].append(np.mean([q["J_err_rms_hz"] for q in rows]))
                cols["crb"].append(np.mean([np.sqrt(np.mean(np.array(q["J_crb_se"]) ** 2)) for q in rows]))
                cols["pe"].append(np.mean([q["held"][0]["err_pair_max"] for q in rows]))
                cols["ds"].append(np.mean([q["direct_SE"] for q in rows]))
            for k, v in cols.items():
                out[key + "_" + k] = np.array(v, dtype=float)
    return out


def fig_shots():
    D = fs.cached("figA_shots", shots_data)
    fig, axes = grid(3)
    for i, scale in enumerate(SCALES):
        c = "C%d" % i
        for tag, ls, nm in (("eq", "-", "equal split"), ("half", "--", "short fraction 0.5")):
            k = "s%g_%s_" % (scale, tag)
            M = D[k + "M"]
            if not len(M):
                continue
            lab = "scale %g, %s" % (scale, nm)
            axes[0].loglog(M, D[k + "tv"], ls, marker="o", ms=3, color=c, label=lab)
            axes[1].loglog(M, D[k + "je"] / G0, ls, marker="o", ms=3, color=c, label=lab)
            if tag == "eq":
                axes[1].loglog(M, D[k + "crb"] / G0, ":", color=c, label="scale %g, Cramer-Rao bound" % scale)
                axes[2].loglog(M, D[k + "pe"], "-", marker="o", ms=3, color=c, label="scale %g" % scale)
                axes[2].loglog(M, D[k + "ds"], ":", color=c, label="scale %g, direct standard error" % scale)
    axes[0].set_ylabel("TVD at withheld times")
    axes[1].set_ylabel("rms coupling error (g0)")
    axes[2].set_ylabel("pair-average error at g0 t = 0.68")
    for ax in axes:
        ax.set_xlabel("total samples M")
        ax.legend(fontsize=5)
    fig.tight_layout()
    fs.save(fig, FIGS, "figA_shots.png")


def fig_window():
    fig, (ax, bx) = grid(2)
    geoms = [("square_4x4", "4x4", "o"), ("square_4x5", "4x5", "s"), ("heavyhex_20", "heavy-hex 20", "h")]
    for k, (key, lab, mk) in enumerate(geoms):
        a = load("e3", key, "fpi8.json")["sweep"]
        b = load("e3", key, "rw_cz_t.json")["sweep"]
        ax.plot([r["q"] for r in a], [r["tv_uniform"] for r in a], marker=mk, ms=3, color="C%d" % k,
                label=lab + ", pi/8")
        ax.plot([r["q"] for r in b], [r["tv_uniform"] for r in b], marker=mk, ms=3, color="C%d" % k, ls="--",
                label=lab + ", Clifford")
    ax.set_yscale("log")
    ax.set_xlabel("occupation q")
    ax.set_ylabel("distance to uniform")
    ax.set_title("distance to uniform")
    ax.legend(fontsize=6)

    for k, (key, n) in enumerate([("square_4x4", 16), ("square_4x5", 20), ("square_4x6", 24)]):
        d = load("e4", key + ".json")
        bx.plot([r["q"] for r in d["rows"]], [r["min_cheap"] for r in d["rows"]], "o-", ms=3, color="C%d" % k,
                label="best surrogate, n = %d" % n)
    d = load("e4", "square_4x4.json")
    bx.plot([r["q"] for r in d["rows"]], [r["tv"]["pairwise_maxent"] for r in d["rows"]], "-.", color="C3",
            label="pairwise max-ent, n = 16")
    bx.axhline(0.2, color="gray", ls=":", label="0.2")
    bx.set_xlabel("occupation q")
    bx.set_ylabel("distance of best surrogate")
    bx.set_title("best classical surrogate")
    bx.legend(fontsize=6)
    fig.tight_layout()
    fs.save(fig, FIGS, "figA_window.png")


if __name__ == "__main__":
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    todo = dict(learning=fig_learning, window=fig_window, heldout=fig_heldout, sparse=fig_sparse,
                deployment=fig_deployment, hardware=fig_hardware, molecular=fig_molecular,
                tree60=fig_tree60, shots=fig_shots)
    for k, f in todo.items():
        if not only or k in only:
            f()
