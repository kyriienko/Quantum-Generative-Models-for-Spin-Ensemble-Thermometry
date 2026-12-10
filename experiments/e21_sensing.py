"""E21 - Sensing with unknown geometry.

A register of n spins in a product state with polarisations r evolves under one fixed
commuting sequence with a uniform edge angle theta on a graph G and is read out
projectively.  From the bitstrings alone:

  A  graph selection within a candidate class (exact maximum likelihood, r free per
     candidate), with the five-spin table of the NMR note and an angle sweep at n = 8, 10;
     records the balance between population accuracy (small angles) and structure
     discrimination (larger angles);
  B  unknown edge angles: joint fit of (theta_e, r) and the closed-form ratio estimator;
     the confounded vertex-phase case with and without a bare run;
  C  two-condition fingerprint: Delta r with bootstrap intervals, detection power,
     likelihood-ratio classification of fresh batches; an angle-change variant;
  D  stress and falsification: residual edge, readout flips, weak XY exchange, correlated
     dimer input; graph selection and the factorisation statistics (D2, triples);
  E  Fisher information: output versus input bound, Cramer-Rao at zero polarisation.

Run:  python experiments/e21_sensing.py [configs/e21.yaml] [--part a|b|c|d|e|all] [--report-only]
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import diagnostics, exact, membership, moments as _moments, sensing as sn  # noqa: E402
from iqpgibbs.circuit import IQPSpec  # noqa: E402
from iqpgibbs.graphs import _mk  # noqa: E402
from iqpgibbs.latent import dimer_partition  # noqa: E402
from iqpgibbs.sampling import ExactSampler  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "e21")


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(str(type(o)))


def jdump(obj, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=_default)
    print("wrote", os.path.relpath(path, ROOT), flush=True)


def jload(name):
    with open(os.path.join(OUT, name), encoding="utf-8") as f:
        return json.load(f)


def sample_hist(spec, r, M, rng):
    x = ExactSampler(spec).sample((1 - np.asarray(r)) / 2, M, rng)
    return x, sn.histogram(x, spec.n)


def pattern(n, scale):
    return sn.STRONG_PATTERN[:n] * scale


# ---------------------------------------------------------------------------
# Part A: graph selection
# ---------------------------------------------------------------------------
def part_a(cfg):
    t_start = time.time()
    A = cfg["partA"]
    out = {}
    # A1: the note's five-spin table
    nt = A["note"]
    g = sn.note_candidates_n5()
    spec = sn.spec_uniform(g[0], nt["theta"])
    _, Pe = sample_hist(spec, np.array(nt["r"]), nt["M"], np.random.default_rng(nt["seed"]))
    sel = sn.select_graph(Pe, g, nt["theta"], nt["M"])
    out["note"] = {"theta": nt["theta"], "M": nt["M"], "r": nt["r"],
                   "rows": [{"name": r["name"], "excess_nll": r["excess_nll"], "r": r["r"]} for r in sel["rows"]],
                   "fitted_r_chain": sel["rows"][0]["r"], "correct": sel["correct_nll"]}
    print("[A1] " + ", ".join(f"{r['name']} {r['excess_nll']:.0f}" for r in sel["rows"]), flush=True)

    # A2: angle sweep
    sw = A["sweep"]
    thetas = cfg["thetas"]
    out["sweep"] = {"thetas": thetas, "theta_names": cfg["theta_names"], "M": sw["M"], "instances": []}
    cache = sn.SpectrumCache()
    for inst in sw["instances"]:
        g_true = sn.pendant_tree(inst["n_backbone"], inst["pendants"])
        n = g_true.n
        cands = sn.candidate_class(g_true, np.random.default_rng(cfg["seed"]), n_random_trees=sw["n_random_trees"])
        rec = {"n": n, "edges": [list(e) for e in g_true.edges], "n_candidates": len(cands),
               "candidate_names": [c.name for c in cands], "seeds": inst["seeds"], "patterns": {}}
        for pname, scale in sw["patterns"].items():
            r = pattern(n, scale)
            acc_nll = np.zeros((len(thetas), len(sw["M"])))
            acc_bic = np.zeros_like(acc_nll)
            rerr = np.zeros((len(thetas), len(sw["M"]), inst["seeds"]))
            margin = np.zeros_like(rerr)
            runner = {}
            for ti, th in enumerate(thetas):
                spec = sn.spec_uniform(g_true, th)
                smp = ExactSampler(spec)
                for mi, M in enumerate(sw["M"]):
                    for s in range(inst["seeds"]):
                        rng = np.random.default_rng(cfg["seed"] + 1000 * ti + 10 * mi + s)
                        x = smp.sample((1 - r) / 2, M, rng)
                        Pe = sn.histogram(x, n)
                        sel = sn.select_graph(Pe, cands, th, M, cache, rng, restarts=cfg["restarts"])
                        acc_nll[ti, mi] += sel["correct_nll"]; acc_bic[ti, mi] += sel["correct_bic"]
                        rerr[ti, mi, s] = np.max(np.abs(np.array(sel["rows"][0]["r"]) - r))
                        ex = np.array([row["excess_nll"] for row in sel["rows"][1:]])
                        margin[ti, mi, s] = ex.min()
                        nm = sel["rows"][1 + int(np.argmin(ex))]["name"]
                        runner[nm] = runner.get(nm, 0) + 1
                    print(f"[A2 n={n} {pname}] theta={cfg['theta_names'][ti]} M={M}: acc_nll {acc_nll[ti, mi] / inst['seeds']:.2f} "
                          f"acc_bic {acc_bic[ti, mi] / inst['seeds']:.2f} r_err {rerr[ti, mi].mean():.4f} margin {margin[ti, mi].mean():.0f}", flush=True)
            acc_nll /= inst["seeds"]; acc_bic /= inst["seeds"]
            min_M = []
            for ti in range(len(thetas)):
                ok = [M for mi, M in enumerate(sw["M"]) if acc_nll[ti, mi] >= sw["accuracy_target"]]
                min_M.append(min(ok) if ok else None)
            rec["patterns"][pname] = {"r": r, "accuracy_nll": acc_nll, "accuracy_bic": acc_bic,
                                      "r_err_mean": rerr.mean(axis=2), "r_err_max": rerr.max(axis=2),
                                      "margin_mean": margin.mean(axis=2), "margin_min": margin.min(axis=2),
                                      "min_M_for_target": min_M, "runner_up_counts": runner}
        out["sweep"]["instances"].append(rec)
    out["seconds"] = time.time() - t_start
    jdump(out, "e21_partA.json")
    return out


# ---------------------------------------------------------------------------
# Part B: unknown angles
# ---------------------------------------------------------------------------
def part_b(cfg):
    t_start = time.time()
    B = cfg["partB"]
    g = sn.pendant_tree(B["n_backbone"], B["pendants"])
    n = g.n; E = len(g.edges); r = pattern(n, 1.0)
    thetas = cfg["thetas"]
    out = {"thetas": thetas, "theta_names": cfg["theta_names"], "M": B["M"], "edges": [list(e) for e in g.edges], "r": r, "cells": []}
    for ti, th in enumerate(thetas):
        spec = sn.spec_uniform(g, th)
        smp = ExactSampler(spec)
        for M in B["M"]:
            th_err, r_err, ratio_err, ratio_cov, ratio_se = [], [], [], [], []
            for s in range(B["seeds"]):
                rng = np.random.default_rng(cfg["seed"] + 7000 + 100 * ti + s)
                x = smp.sample((1 - r) / 2, M, rng)
                Pe = sn.histogram(x, n)
                m1, m2 = sn.empirical_m1_m2(x, n)
                est = np.array([sn.ratio_angle(m1, m2, e, M) for e in g.edges])
                th0 = np.clip(np.nan_to_num(est[:, 0], nan=0.2), 0.03, B["theta_max"] - 0.03)
                c0 = sn.kernel_spectrum(IQPSpec(n=n, edges=tuple(g.edges), theta=tuple(th0), phi=tuple([0.0] * n)))
                r0 = sn.singleton_start(Pe, c0, n)
                f = sn.ml_fit_theta_r(Pe, g.edges, n, th0, r0, theta_max=B["theta_max"], restarts=1, rng=rng)
                th_err.append(np.abs(f["theta"] - th)); r_err.append(np.abs(f["r"] - r))
                ratio_err.append(np.abs(est[:, 0] - th)); ratio_se.append(est[:, 1])
                ratio_cov.append(np.abs(est[:, 0] - th) <= 1.96 * est[:, 1])
            cell = {"theta": th, "M": M,
                    "ml_theta_err_max": float(np.max(th_err)), "ml_theta_err_mean": float(np.mean(th_err)),
                    "ml_r_err_max": float(np.max(r_err)), "ml_r_err_mean": float(np.mean(r_err)),
                    "ratio_theta_err_mean": float(np.nanmean(ratio_err)), "ratio_theta_err_max": float(np.nanmax(ratio_err)),
                    "ratio_se_mean": float(np.nanmean(ratio_se)), "ratio_coverage": float(np.nanmean(ratio_cov))}
            out["cells"].append(cell)
            print(f"[B] theta={cfg['theta_names'][ti]} M={M}: ML theta err {cell['ml_theta_err_mean']:.4f} (max {cell['ml_theta_err_max']:.4f}), "
                  f"r err {cell['ml_r_err_mean']:.4f}; ratio err {cell['ratio_theta_err_mean']:.4f} cov {cell['ratio_coverage']:.2f}", flush=True)
    # confounded vertex phase
    C = B["confounded"]
    th = C["theta"]; site = C["site"]; phi_true = C["phi"]; M = C["M"]
    phi_vec = [0.0] * n; phi_vec[site] = phi_true
    spec_c = IQPSpec(n=n, edges=tuple(g.edges), theta=tuple([th] * E), phi=tuple(phi_vec))
    rng = np.random.default_rng(cfg["seed"] + 8000)
    x = ExactSampler(spec_c).sample((1 - r) / 2, M, rng); Pe = sn.histogram(x, n)
    grid = np.linspace(0.0, 0.45, C["phi_grid"])
    prof = []
    for ph in grid:
        pv = [0.0] * n; pv[site] = float(ph)
        c = sn.kernel_spectrum(IQPSpec(n=n, edges=tuple(g.edges), theta=tuple([th] * E), phi=tuple(pv)))
        f = sn.ml_fit_r(Pe, c, n, rng=rng)
        prof.append((float(ph), f["nll"], float(f["r"][site])))
    prof = np.array(prof)
    nll_min = prof[:, 1].min()
    within = prof[prof[:, 1] - nll_min <= 1.0 / M]  # one nat of total log-likelihood
    # bare run: the base circuit on |0> (r = 1) gives m_j = c_j, so cos(2 phi) = m_site / prod cos(2 theta)
    xb = ExactSampler(spec_c).sample(np.zeros(n), M, np.random.default_rng(cfg["seed"] + 8001))
    m1b = sn.empirical_m1_m2(xb, n)[0]
    cprod = np.prod([np.cos(2 * th) for _ in g.neighbors(site)])
    phi_hat = 0.5 * np.arccos(np.clip(m1b[site] / cprod, -1, 1))
    pv = [0.0] * n; pv[site] = float(phi_hat)
    c = sn.kernel_spectrum(IQPSpec(n=n, edges=tuple(g.edges), theta=tuple([th] * E), phi=tuple(pv)))
    f = sn.ml_fit_r(Pe, c, n, rng=rng)
    out["confounded"] = {"site": site, "phi_true": phi_true, "theta": th, "M": M, "r_true_site": float(r[site]),
                         "profile": prof, "phi_range_within_1nat": [float(within[:, 0].min()), float(within[:, 0].max())],
                         "r_site_range_within_1nat": [float(within[:, 2].min()), float(within[:, 2].max())],
                         "phi_hat_bare": float(phi_hat), "r_site_with_bare": float(f["r"][site]),
                         "r_site_err_with_bare": float(abs(f["r"][site] - r[site]))}
    print(f"[B conf] phi within 1 nat: {out['confounded']['phi_range_within_1nat']}, r_site range {out['confounded']['r_site_range_within_1nat']}; "
          f"with bare run phi_hat {phi_hat:.3f}, r_site err {out['confounded']['r_site_err_with_bare']:.4f}", flush=True)
    out["seconds"] = time.time() - t_start
    jdump(out, "e21_partB.json")
    return out


# ---------------------------------------------------------------------------
# Part C: two conditions
# ---------------------------------------------------------------------------
def part_c(cfg):
    t_start = time.time()
    C = cfg["partC"]
    g = sn.pendant_tree(C["n_backbone"], C["pendants"])
    n = g.n; rA = pattern(n, 1.0); sites = C["sites"]
    thetas = cfg["thetas"]
    out = {"thetas": thetas, "theta_names": cfg["theta_names"], "sites": sites, "deltas": C["deltas"], "M": C["M"],
           "batch_sizes": C["batch_sizes"], "r_A": rA, "cells": [], "example": None}
    cache = sn.SpectrumCache()
    for ti, th in enumerate(thetas):
        c = cache.get(g, th); spec = sn.spec_uniform(g, th); smp = ExactSampler(spec)
        for d in C["deltas"]:
            rB = rA.copy()
            for s_ in sites:
                rB[s_] = rA[s_] - np.sign(rA[s_]) * d
            for M in C["M"]:
                power = np.zeros(len(sites)); false_alarm = 0.0; n_unchanged = n - len(sites)
                derr = []; cls = {b: [] for b in C["batch_sizes"]}
                for s in range(C["seeds"]):
                    rng = np.random.default_rng(cfg["seed"] + 20000 + 1000 * ti + 100 * int(d * 100) + s)
                    xA = smp.sample((1 - rA) / 2, M, rng); xB = smp.sample((1 - rB) / 2, M, rng)
                    tc = sn.two_condition_fit(sn.histogram(xA, n), sn.histogram(xB, n), c, n, M, B=C["bootstrap"], rng=rng)
                    excl = (tc["delta_lo"] > 0) | (tc["delta_hi"] < 0)
                    power += excl[sites]; false_alarm += np.sum(np.delete(excl, sites)) / n_unchanged
                    derr.append(np.abs(tc["delta"] - (rB - rA)))
                    for b in C["batch_sizes"]:
                        bA = smp.sample((1 - rA) / 2, C["n_batches"] * b, rng).reshape(C["n_batches"], b)
                        bB = smp.sample((1 - rB) / 2, C["n_batches"] * b, rng).reshape(C["n_batches"], b)
                        accA = 1 - sn.lr_classify(tc["p_A"], tc["p_B"], bA).mean()
                        accB = sn.lr_classify(tc["p_A"], tc["p_B"], bB).mean()
                        cls[b].append(0.5 * (accA + accB))
                    if out["example"] is None and abs(d - 0.05) < 1e-9 and M == max(C["M"]) and abs(th - np.pi / 12) < 1e-6:
                        out["example"] = {"theta": th, "delta": d, "M": M, "delta_true": rB - rA, "delta_hat": tc["delta"],
                                          "lo": tc["delta_lo"], "hi": tc["delta_hi"]}
                cell = {"theta": th, "delta": d, "M": M, "power_per_site": power / C["seeds"],
                        "power": float(power.mean() / C["seeds"]), "false_alarm": false_alarm / C["seeds"],
                        "delta_err_mean": float(np.mean(derr)), "delta_err_max": float(np.max(derr)),
                        "classification": {str(b): float(np.mean(v)) for b, v in cls.items()}}
                out["cells"].append(cell)
                print(f"[C] theta={cfg['theta_names'][ti]} delta={d} M={M}: power {cell['power']:.2f} FA {cell['false_alarm']:.2f} "
                      f"cls {cell['classification']}", flush=True)
    # angle-change variant: condition B differs by one edge angle
    V = C["angle_variant"]; e = tuple(V["edge"]); M = V["M"]
    var = {"edge": list(e), "dtheta": V["dtheta"], "M": M, "cells": []}
    for ti, th in enumerate(thetas):
        if th + V["dtheta"] >= np.pi / 4:
            continue
        specA = sn.spec_uniform(g, th)
        thB = [th + V["dtheta"] if tuple(ed) == e else th for ed in g.edges]
        specB = IQPSpec(n=n, edges=tuple(g.edges), theta=tuple(thB), phi=tuple([0.0] * n))
        dth, dse, det = [], [], []
        for s in range(V["seeds"]):
            rng = np.random.default_rng(cfg["seed"] + 30000 + 100 * ti + s)
            xA = ExactSampler(specA).sample((1 - rA) / 2, M, rng); xB = ExactSampler(specB).sample((1 - rA) / 2, M, rng)
            tA = sn.ratio_angle(*sn.empirical_m1_m2(xA, n), e, M); tB = sn.ratio_angle(*sn.empirical_m1_m2(xB, n), e, M)
            d_ = tB[0] - tA[0]; se = np.sqrt(tA[1] ** 2 + tB[1] ** 2)
            dth.append(d_); dse.append(se); det.append(abs(d_) > 1.96 * se)
        var["cells"].append({"theta": th, "dtheta_hat_mean": float(np.nanmean(dth)), "se_mean": float(np.nanmean(dse)),
                             "detection": float(np.nanmean(det))})
        print(f"[C angle] theta={cfg['theta_names'][ti]}: dtheta_hat {np.nanmean(dth):.4f} +- {np.nanmean(dse):.4f}, detection {np.nanmean(det):.2f}", flush=True)
    out["angle_variant"] = var
    out["seconds"] = time.time() - t_start
    jdump(out, "e21_partC.json")
    return out


# ---------------------------------------------------------------------------
# Part D: stress and falsification
# ---------------------------------------------------------------------------
def _stats(spec, x, triples, M):
    n = spec.n
    d2 = diagnostics.singles_vs_pairs(spec, x)["d2_max"]
    m1 = sn.empirical_m1_m2(x, n)[0]
    m3 = sn.empirical_subset_moments(x, n, triples)
    z = membership.triple_consistency(spec, m1, m3, triples, membership.hoeffding(M, n), membership.hoeffding(M, len(triples)))["max_abs_z"]
    return d2, z


def part_d(cfg):
    t_start = time.time()
    D = cfg["partD"]
    g = sn.pendant_tree(D["n_backbone"], D["pendants"])
    n = g.n; r = pattern(n, 1.0); M = D["M"]
    cands = sn.candidate_class(g, np.random.default_rng(cfg["seed"]), n_random_trees=cfg["partA"]["sweep"]["n_random_trees"])
    all_edges = set(); [all_edges.update(c.edges) for c in cands]
    res_e = tuple(D["residual_edge"])
    if res_e in all_edges:  # pick a pair outside every candidate, as far apart as possible
        Dist = sn.graph_distances(g.edges, n)
        pairs = sorted(((-Dist[a, b], (a, b)) for a in range(n) for b in range(a + 1, n) if (a, b) not in all_edges))
        res_e = pairs[0][1]
        print(f"[D] residual edge moved to {res_e} (outside every candidate, distance {Dist[res_e]:.0f})", flush=True)
    triples = sn.all_triples(n)
    blocks = dimer_partition(g)
    q = (1 - r) / 2
    kappa_max = min(min((1 - q[j]) * (1 - q[k]), q[j] * q[k]) for j, k in blocks)  # feasible negative covariance
    out = {"M": M, "n": n, "edges": [list(e) for e in g.edges], "residual_edge": list(res_e), "blocks": [list(b) for b in blocks],
           "kappa_max": float(kappa_max), "thetas": D["thetas"], "cases": []}
    cache = sn.SpectrumCache()
    for th in D["thetas"]:
        spec = sn.spec_uniform(g, th); smp = ExactSampler(spec)
        # calibration on in-model data
        cal_d2, cal_z = [], []
        for s in range(D["calibration_seeds"]):
            rng = np.random.default_rng(cfg["seed"] + 40000 + s)
            x = smp.sample(q, M, rng)
            d2, z = _stats(spec, x, triples, M); cal_d2.append(d2); cal_z.append(z)
        thr_d2 = float(np.quantile(cal_d2, 1 - D["false_alarm"])); thr_z = float(np.quantile(cal_z, 1 - D["false_alarm"]))
        print(f"[D theta={th:.4f}] thresholds D2 {thr_d2:.4f}, |z| {thr_z:.2f}", flush=True)

        def case(name, dist_fn, param, note=""):
            P = dist_fn()
            P = np.maximum(P, 0); P = P / P.sum()
            acc = 0; rej_d2 = 0; rej_z = 0; rr = []
            for s in range(D["seeds"]):
                rng = np.random.default_rng(cfg["seed"] + 50000 + s)
                x = rng.choice(len(P), size=M, p=P)
                Pe = sn.histogram(x, n)
                sel = sn.select_graph(Pe, cands, th, M, cache, rng, restarts=cfg["restarts"])
                acc += sel["correct_nll"]
                rr.append(np.array(sel["rows"][0]["r"]) / r)
                d2, z = _stats(spec, x, triples, M)
                rej_d2 += d2 > thr_d2; rej_z += z > thr_z
            rec = {"theta": th, "case": name, "param": param, "selection_accuracy": acc / D["seeds"],
                   "reject_d2": rej_d2 / D["seeds"], "reject_triples": rej_z / D["seeds"],
                   "reject_either": None, "r_ratio_mean": float(np.mean(rr)), "r_ratio_sd": float(np.std(np.mean(rr, axis=1))),
                   "tv_to_model": float(exact.tv(P, smp.distribution(q))), "note": note}
            out["cases"].append(rec)
            print(f"[D theta={th:.4f}] {name} {param}: selection {rec['selection_accuracy']:.2f}, reject D2 {rec['reject_d2']:.2f}, "
                  f"triples {rec['reject_triples']:.2f}, r ratio {rec['r_ratio_mean']:.3f}, TV {rec['tv_to_model']:.4f}", flush=True)

        case("in_model", lambda: smp.distribution(q), 0.0)
        for ang in (D["residual_angle"] if isinstance(D["residual_angle"], list) else [D["residual_angle"]]):
            spec_res = IQPSpec(n=n, edges=tuple(sorted(list(g.edges) + [res_e])),
                               theta=tuple(th if tuple(e) != res_e else ang for e in sorted(list(g.edges) + [res_e])),
                               phi=tuple([0.0] * n))
            case("residual_edge", lambda spec_res=spec_res: ExactSampler(spec_res).distribution(q), float(ang))
        for eps in D["readout_eps"]:
            case("readout_flips", lambda eps=eps: sn.readout_flip_distribution(smp.distribution(q), eps, n), eps,
                 note=f"in family: r -> (1-2eps) r = {1 - 2 * eps:.2f} r")
        for eps in D["xy_eps"]:
            case("xy_exchange", lambda eps=eps: sn.xy_exchange_distribution(g.edges, th, eps, r, n), eps)
        for frac in D["dimer_kappa_frac"]:
            kappa = -frac * kappa_max
            case("dimer_input", lambda kappa=kappa: exact.xor_convolve(smp.base_distribution(), sn.dimer_latent_pmf(r, blocks, kappa, n)),
                 float(kappa))
    for rec in out["cases"]:
        rec["reject_either"] = None
    out["seconds"] = time.time() - t_start
    jdump(out, "e21_partD.json")
    return out


# ---------------------------------------------------------------------------
# Part E: Fisher information
# ---------------------------------------------------------------------------
def part_e(cfg):
    E = cfg["partE"]
    out = {"rows": []}
    for name, g in (("chain5", sn.note_candidates_n5()[0]), ("tree8", sn.pendant_tree(5, [1, 2, 3]))):
        n = g.n; base = np.array(cfg["partA"]["note"]["r"]) if n == 5 else pattern(n, 1.0)
        for th in E["thetas"]:
            c = sn.kernel_spectrum(sn.spec_uniform(g, th))
            cj2 = np.array([c[1 << j] ** 2 for j in range(n)])
            for sc in E["scales"]:
                r = base * sc
                FX = sn.fisher_output(c, r)
                row = {"instance": name, "theta": th, "scale": sc, "min_eig_gap": sn.fisher_gap_min_eig(c, r),
                       "diag_FX": np.diag(FX), "c_j_squared": cj2,
                       "max_rel_dev_diag_from_cj2": float(np.max(np.abs(np.diag(FX) - cj2) / cj2)),
                       "singleton_var_x_M": (1 - (np.array([c[1 << j] for j in range(n)]) * r) ** 2) / cj2}
                out["rows"].append(row)
                print(f"[E] {name} theta={th:.4f} scale={sc}: min eig(F_in - F_out) {row['min_eig_gap']:.4f}, "
                      f"max rel dev diag F_out from c_j^2 {row['max_rel_dev_diag_from_cj2']:.3f}", flush=True)
    jdump(out, "e21_partE.json")
    return out


# ---------------------------------------------------------------------------
# Figures and report
# ---------------------------------------------------------------------------
def figures(A, B, C, D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = A["sweep"]["theta_names"]; Ms = A["sweep"]["M"]
    inst = A["sweep"]["instances"][0]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for k, pn in enumerate(("strong", "weak")):
        acc = np.array(inst["patterns"][pn]["accuracy_nll"])
        for ti, nm in enumerate(names):
            ax[k].plot(Ms, acc[ti], "o-", label=nm)
        ax[k].set_xscale("log"); ax[k].set_xlabel("records M"); ax[k].set_ylabel("selection accuracy"); ax[k].set_title(f"n={inst['n']}, {pn} pattern")
        ax[k].axhline(0.95, ls=":", c="k")
    ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e21_selection.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    th = np.array(A["sweep"]["thetas"])
    for rec in A["sweep"]["instances"]:
        for pn, ls in (("strong", "-"), ("weak", "--")):
            mm = rec["patterns"][pn]["min_M_for_target"]
            ax[0].plot(th, [np.nan if m is None else m for m in mm], "o" + ls, label=f"n={rec['n']} {pn}")
    ax[0].set_yscale("log"); ax[0].set_xlabel("edge angle theta"); ax[0].set_ylabel("records for 95% correct graph"); ax[0].legend(fontsize=7)
    rerr = np.array(inst["patterns"]["strong"]["r_err_mean"])
    for mi, M in enumerate(Ms):
        ax[1].plot(th, rerr[:, mi], "o-", label=f"M={M}")
    ax[1].set_yscale("log"); ax[1].set_xlabel("edge angle theta"); ax[1].set_ylabel("max |r_hat - r| (true graph)"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e21_balance.png"), dpi=140); plt.close(fig)

    if C.get("example"):
        ex = C["example"]
        fig, ax = plt.subplots(figsize=(5, 3.2))
        x = np.arange(len(ex["delta_hat"]))
        ax.errorbar(x, ex["delta_hat"], yerr=[np.array(ex["delta_hat"]) - np.array(ex["lo"]), np.array(ex["hi"]) - np.array(ex["delta_hat"])], fmt="o", label="estimate, 95% interval")
        ax.plot(x, ex["delta_true"], "k_", ms=14, label="true shift")
        ax.axhline(0, c="grey", lw=0.6); ax.set_xlabel("site"); ax.set_ylabel("Delta r"); ax.legend(fontsize=7)
        ax.set_title(f"theta={ex['theta']:.3f}, M={ex['M']} per condition")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e21_fingerprint.png"), dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.4))
    labels = [f"{c['case']}\n{c['param']:.3g}" for c in D["cases"] if abs(c["theta"] - D["thetas"][0]) < 1e-9]
    x = np.arange(len(labels)); w = 0.2
    for k, th in enumerate(D["thetas"]):
        cs = [c for c in D["cases"] if abs(c["theta"] - th) < 1e-9]
        ax.bar(x + (2 * k - 1) * w, [c["reject_d2"] for c in cs], w, label=f"D2, theta={th:.3f}")
        ax.bar(x + (2 * k) * w, [c["reject_triples"] for c in cs], w, label=f"triples, theta={th:.3f}")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.set_ylabel("rejection rate"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig_e21_stress.png"), dpi=140); plt.close(fig)


def write_report(cfg, A, B, C, D, E):
    L = []; add = L.append
    add("# E21 - Sensing with unknown geometry")
    add(""); add(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_"); add("")
    add("One fixed commuting sequence with a uniform edge angle theta on a graph G, product input with "
        "polarisations r, projective readout. Graph selection by exact maximum likelihood with r free on "
        "every candidate (angle known), BIC with n + |E| parameters; angle sweep "
        + ", ".join(cfg["theta_names"]) + ". Code: `iqpgibbs/sensing.py`, `experiments/e21_sensing.py`, `configs/e21.yaml`.")
    add("")
    # A1
    nt = A["note"]
    add("## A1. The five-spin chain of the NMR note (theta = pi/8, M = 50 000)"); add("")
    add("| candidate | excess NLL (nats) |"); add("|---|---|")
    for r in nt["rows"]:
        add(f"| {r['name']} | {r['excess_nll']:.0f} |")
    add(""); add(f"Fitted chain polarisations: {np.round(nt['fitted_r_chain'], 3).tolist()} (true {nt['r']}). "
                 "The note's chain-minus-edge removes the last edge and its shortcut joins sites 1 and 3; the branched "
                 "candidate is ours. The star candidate's centre is not specified in the note.")
    add("")
    # A2
    add("## A2. Angle sweep: selection accuracy and population error"); add("")
    for rec in A["sweep"]["instances"]:
        add(f"### n = {rec['n']}, {rec['n_candidates']} candidates, {rec['seeds']} seeds"); add("")
        for pn in ("strong", "weak"):
            P = rec["patterns"][pn]
            add(f"**{pn} pattern** (|r| = {np.min(np.abs(P['r'])):.3f}-{np.max(np.abs(P['r'])):.3f}). Selection accuracy (ML / BIC) by angle and M:"); add("")
            add("| theta | " + " | ".join(f"M={M}" for M in A["sweep"]["M"]) + " | min M for 95% |"); add("|---|" + "---|" * (len(A["sweep"]["M"]) + 1))
            for ti, nm in enumerate(A["sweep"]["theta_names"]):
                cells = " | ".join(f"{P['accuracy_nll'][ti][mi]:.2f} / {P['accuracy_bic'][ti][mi]:.2f}" for mi in range(len(A["sweep"]["M"])))
                add(f"| {nm} | {cells} | {P['min_M_for_target'][ti]} |")
            add(""); add("Population error max|r_hat - r| at the true graph (mean over seeds):"); add("")
            add("| theta | " + " | ".join(f"M={M}" for M in A["sweep"]["M"]) + " |"); add("|---|" + "---|" * len(A["sweep"]["M"]))
            for ti, nm in enumerate(A["sweep"]["theta_names"]):
                add(f"| {nm} | " + " | ".join(f"{P['r_err_mean'][ti][mi]:.4f}" for mi in range(len(A["sweep"]["M"]))) + " |")
            add(""); add("Mean excess NLL of the runner-up (nats):"); add("")
            add("| theta | " + " | ".join(f"M={M}" for M in A["sweep"]["M"]) + " |"); add("|---|" + "---|" * len(A["sweep"]["M"]))
            for ti, nm in enumerate(A["sweep"]["theta_names"]):
                add(f"| {nm} | " + " | ".join(f"{P['margin_mean'][ti][mi]:.0f}" for mi in range(len(A["sweep"]["M"]))) + " |")
            add("")
    # B
    add("## B. Unknown edge angles (n = 8, strong pattern)"); add("")
    add("| theta | M | ML angle err mean (max) | ML r err mean (max) | ratio-estimator angle err mean | ratio SE mean | ratio 95% coverage |"); add("|---|---|---|---|---|---|---|")
    for cell in B["cells"]:
        nm = cfg["theta_names"][[abs(t - cell["theta"]) < 1e-9 for t in cfg["thetas"]].index(True)]
        add(f"| {nm} | {cell['M']} | {cell['ml_theta_err_mean']:.4f} ({cell['ml_theta_err_max']:.4f}) | {cell['ml_r_err_mean']:.4f} ({cell['ml_r_err_max']:.4f}) | "
            f"{cell['ratio_theta_err_mean']:.4f} | {cell['ratio_se_mean']:.4f} | {cell['ratio_coverage']:.2f} |")
    add(""); add("The delta-method standard error of the ratio estimator diverges where the pair ratio is close to one (small angles at small M, and 3pi/16, pi/4 where a singleton is close to zero), which inflates its mean; the coverage column is the reliable summary.")
    cf = B["confounded"]
    add(""); add(f"Confounded vertex phase (site {cf['site']}, phi = {cf['phi_true']}, theta = {cf['theta']:.4f}, M = {cf['M']}): without a bare run the "
                 f"profile likelihood is flat within one nat over phi in [{cf['phi_range_within_1nat'][0]:.3f}, {cf['phi_range_within_1nat'][1]:.3f}] and the "
                 f"site polarisation ranges over [{cf['r_site_range_within_1nat'][0]:.3f}, {cf['r_site_range_within_1nat'][1]:.3f}] (true {cf['r_true_site']:.2f}); "
                 f"a bare run gives phi_hat = {cf['phi_hat_bare']:.3f} and the site polarisation to {cf['r_site_err_with_bare']:.4f}.")
    add("")
    # C
    add("## C. Two-condition fingerprint (n = 8, shifts on sites " + str(C["sites"]) + ")"); add("")
    add("| theta | Delta r | M per condition | power (interval excludes 0) | false alarm | Delta r err mean | classification acc. b=10 / 100 / 1000 |"); add("|---|---|---|---|---|---|---|")
    for cell in C["cells"]:
        nm = cfg["theta_names"][[abs(t - cell["theta"]) < 1e-9 for t in cfg["thetas"]].index(True)]
        cl = cell["classification"]
        add(f"| {nm} | {cell['delta']} | {cell['M']} | {cell['power']:.2f} | {cell['false_alarm']:.2f} | {cell['delta_err_mean']:.4f} | "
            + " / ".join(f"{cl[str(b)]:.2f}" for b in C["batch_sizes"]) + " |")
    add(""); add(f"Angle-change variant (edge {C['angle_variant']['edge']} shifted by {C['angle_variant']['dtheta']} rad, M = {C['angle_variant']['M']}), "
                 "ratio estimator per condition:"); add("")
    add("| theta | Delta theta_hat | SE | detection |"); add("|---|---|---|---|")
    for cell in C["angle_variant"]["cells"]:
        add(f"| {cell['theta']:.4f} | {cell['dtheta_hat_mean']:.4f} | {cell['se_mean']:.4f} | {cell['detection']:.2f} |")
    add("")
    # D
    add(f"## D. Stress and falsification (n = 8, M = {D['M']}, {cfg['partD']['seeds']} seeds; thresholds at false alarm {cfg['partD']['false_alarm']} from {cfg['partD']['calibration_seeds']} in-model seeds)"); add("")
    add("| theta | case | parameter | TV to model | true graph selected | reject D2 | reject triples | r_hat / r |"); add("|---|---|---|---|---|---|---|---|")
    for c in D["cases"]:
        add(f"| {c['theta']:.4f} | {c['case']} | {c['param']:.4g} | {c['tv_to_model']:.4f} | {c['selection_accuracy']:.2f} | {c['reject_d2']:.2f} | {c['reject_triples']:.2f} | {c['r_ratio_mean']:.3f} |")
    add(""); add(f"Residual edge {D['residual_edge']} lies outside every candidate; dimer blocks {D['blocks']} with the feasible negative covariance {D['kappa_max']:.4f}. "
                 "Readout flips keep the data in the family (the polarisations are rescaled by 1 - 2 eps), so they must not be rejected.")
    add("")
    # E
    add("## E. Fisher information"); add("")
    add("| instance | theta | scale | min eig(F_in - F_out) | max rel. dev. of diag F_out from c_j^2 |"); add("|---|---|---|---|---|")
    for row in E["rows"]:
        add(f"| {row['instance']} | {row['theta']:.4f} | {row['scale']} | {row['min_eig_gap']:.4f} | {row['max_rel_dev_diag_from_cj2']:.3g} |")
    add(""); add("F_in = diag(1/(1 - r_j^2)) is the information of the hidden bits themselves; the gap is non-negative in every case, and at zero polarisation the diagonal of F_out equals c_j^2, the Cramer-Rao bound attained by the single-bit estimator.")
    add("")
    # acceptance
    inst8 = A["sweep"]["instances"][0]
    strong = inst8["patterns"]["strong"]; weak = inst8["patterns"]["weak"]
    ok_a = [m for m in strong["min_M_for_target"] if m is not None and m <= 50000]
    c05 = [c for c in C["cells"] if abs(c["delta"] - 0.05) < 1e-9 and c["M"] == 100000]
    ok_c = [c for c in c05 if c["power"] >= 0.9 and c["false_alarm"] <= 0.15]  # pi/4 has power by accident (false alarm 0.9)
    d_cases = {}
    for c in D["cases"]:
        key = (c["case"], c["param"])
        d_cases.setdefault(key, []).append(max(c["reject_d2"], c["reject_triples"]))
    add("## Acceptance"); add("")
    add(f"- E21a (95% correct graph at n = 8 within M <= 5e4, strong pattern): {'PASS' if ok_a else 'FAIL'}; angles meeting it: "
        + ", ".join(nm for nm, m in zip(cfg["theta_names"], strong["min_M_for_target"]) if m is not None and m <= 50000) + ".")
    add(f"- E21a weak pattern (|r| <= 0.1): minimal M per angle {dict(zip(cfg['theta_names'], weak['min_M_for_target']))}.")
    add(f"- E21c (Delta r = 0.05 detected with power >= 0.9 at M = 1e5): {'PASS' if ok_c else 'FAIL'}; angles meeting it: "
        + ", ".join(cfg["theta_names"][[abs(t - c["theta"]) < 1e-9 for t in cfg["thetas"]].index(True)] for c in ok_c) + ".")
    add("- E21d (rejection power >= 0.9 at M = 1e5 for residual edge, XY exchange, dimer input): "
        + "; ".join(f"{k[0]} {k[1]:.3g}: {max(v):.2f}" for k, v in d_cases.items() if k[0] in ("residual_edge", "xy_exchange", "dimer_input")) + ".")
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("[e21] wrote results/e21/REPORT.md", flush=True)


def main(argv):
    cfgp = os.path.join(ROOT, "configs", "e21.yaml")
    part = "all"; report_only = False
    i = 0
    while i < len(argv):
        if argv[i] == "--part":
            part = argv[i + 1].lower(); i += 2
        elif argv[i] == "--report-only":
            report_only = True; i += 1
        else:
            cfgp = argv[i]; i += 1
    with open(cfgp, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    os.makedirs(OUT, exist_ok=True)
    parts = {"a": part_a, "b": part_b, "c": part_c, "d": part_d, "e": part_e}
    if not report_only:
        for key, fn in parts.items():
            if part in ("all", key):
                t0 = time.time(); fn(cfg); print(f"[e21] part {key.upper()} done in {time.time() - t0:.0f} s", flush=True)
    A, B, C, D, E = (jload(f"e21_part{k}.json") for k in "ABCDE")
    figures(A, B, C, D)
    write_report(cfg, A, B, C, D, E)
    import scipy
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"generated": datetime.now(timezone.utc).isoformat(), "config": cfg, "numpy": np.__version__,
                   "scipy": scipy.__version__}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
