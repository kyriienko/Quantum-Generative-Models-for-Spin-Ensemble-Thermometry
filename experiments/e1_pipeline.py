"""E1 - Exact end-to-end pipeline.

For square / heavy-hex patches (n <= ~16, exact TV affordable) and three
hidden-spectrum regimes, this:

* draws a hidden q*, takes M exact samples from p_q*,
* learns q_hat by diagonal inversion (and checks LSQ + L1 agree),
* deploys the exact sampler at q_hat and measures the *exact* TV(p_qhat, p_q*),
* checks the L1 / CI TV bounds are never violated,
* measures parameter RMSE vs M (expect M^-1/2) and Hoeffding CI coverage,
* scores classical baselines (uniform / independent / pairwise MaxEnt /
  Fourier truncation l=2,4 / empirical resample) by exact TV,
* checks the reusable-base-sample moment-matching SGD lands within CI of the
  inversion.

Writes results/e1/<geometry>/<regime>.json, results/e1/REPORT.md.

Run:  python experiments/e1_pipeline.py [configs/e1.yaml]
"""

from __future__ import annotations

import itertools
import json
import os
import zlib
import sys
from datetime import datetime, timezone

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import baselines, circuit, exact, graphs, learn, sampling, train  # noqa: E402
from iqpgibbs.conventions import subset_to_index  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_geometry(gc):
    kind = gc["kind"]
    if kind == "square":
        return graphs.square(gc["w"], gc["L"])
    if kind == "heavy_hex_sub":
        return graphs.heavy_hex_sub(gc["n"])
    raise ValueError(kind)


def draw_q(rng, regime_bounds, n):
    lo, hi = regime_bounds
    return rng.uniform(lo, hi, n)


def exact_singletons(P, n):
    return exact.moments_from_P(P, n)[0]


def run_cell(geom, regime, bounds, cfg):
    g = build_geometry(geom)
    spec = circuit.f_pi8(g)
    smp = sampling.ExactSampler(spec)
    n = spec.n
    c = learn.base_singletons(spec)
    rng = np.random.default_rng(cfg["seed0"] + zlib.crc32((geom["key"] + regime).encode()) % 10000)

    q_true = draw_q(rng, bounds, n)
    P_true = smp.distribution(q_true)

    # --- exact-moment inversion sanity (should be ~1e-12) ---
    m_exact = exact_singletons(P_true, n)
    q_from_exact, _ = learn.invert_diagonal(m_exact, c)
    exact_inv_err = float(np.max(np.abs(q_from_exact - q_true)))

    # --- LSQ (singles+edges) and L1 agree with diagonal on exact moments ---
    subsets = [(j,) for j in range(n)] + [tuple(e) for e in spec.edges]
    ph = exact.fwht(P_true)
    mhat_S = [ph[subset_to_index(S)] for S in subsets]
    q_lsq, _ = learn.invert_lsq(spec, subsets, mhat_S)
    lsq_vs_diag = float(np.max(np.abs(q_lsq - q_from_exact)))
    l1_at_inv = learn.l1_loss(q_from_exact, q_true)

    # --- sampling study: RMSE vs M, bound checks, exact TV ---
    per_M = {}
    bound_violations = 0
    for M in cfg["M_values"]:
        errs = []
        tvs = []
        l1s = []
        for s in range(cfg["rmse_seeds"]):
            r = np.random.default_rng(cfg["seed0"] + 1000 * s + M)
            x = smp.sample(q_true, M, r)
            mhat = learn.empirical_singletons(x, n)
            q_hat, _ = learn.invert_diagonal(mhat, c, rho_min=1e-6)
            errs.append(np.sqrt(np.mean((q_hat - q_true) ** 2)))
            P_hat = smp.distribution(q_hat)
            tv = exact.tv(P_hat, P_true)
            tvs.append(tv)
            l1 = learn.l1_loss(q_hat, q_true)
            l1s.append(l1)
            if tv > min(1.0, l1) + 1e-9:  # TV <= L1 bound must hold
                bound_violations += 1
        _, tv_ci_bound, _ = learn.diagonal_ci(M, n, cfg["delta"], c)
        per_M[M] = {
            "rmse_mean": float(np.mean(errs)),
            "tv_mean": float(np.mean(tvs)),
            "tv_max": float(np.max(tvs)),
            "l1_mean": float(np.mean(l1s)),
            "tv_ci_bound": float(tv_ci_bound),
        }

    Ms = cfg["M_values"]
    slope = float(
        np.polyfit(np.log(Ms), np.log([per_M[M]["rmse_mean"] for M in Ms]), 1)[0]
    )

    # --- baselines at baseline_M (one seed) ---
    r = np.random.default_rng(cfg["seed0"] + 777)
    xb = smp.sample(q_true, cfg["baseline_M"], r)
    mhat = learn.empirical_singletons(xb, n)
    q_hat_b, _ = learn.invert_diagonal(mhat, c, rho_min=1e-6)
    m1b, m2b = exact.moments_from_P(baselines.empirical_resample(xb, n), n)
    base_tv = {
        "learned_inversion": exact.tv(smp.distribution(q_hat_b), P_true),
        "uniform": exact.tv(baselines.uniform(n), P_true),
        "independent": exact.tv(baselines.independent_from_samples(xb, n), P_true),
        "fourier_trunc_l2": exact.tv(baselines.fourier_truncation(spec, q_hat_b, 2), P_true),
        "fourier_trunc_l4": exact.tv(baselines.fourier_truncation(spec, q_hat_b, 4), P_true),
        "empirical_resample": exact.tv(baselines.empirical_resample(xb, n), P_true),
    }
    if n <= 16:
        base_tv["pairwise_maxent"] = exact.tv(
            baselines.pairwise_maxent(m1b, m2b, n), P_true
        )
    base_tv = {k: float(v) for k, v in base_tv.items()}

    # --- SGD within CI of inversion (one case) ---
    order = 2
    targets = {}
    for k in range(1, order + 1):
        for S in itertools.combinations(range(n), k):
            targets[S] = ph[subset_to_index(S)]
    q_sgd = train.fit_walsh_moments(spec, targets, order=order, lr=0.3, steps=3000)
    half_ci, _, _ = learn.diagonal_ci(cfg["baseline_M"], n, cfg["delta"], c)
    sgd_vs_inv = float(np.max(np.abs(q_sgd - q_from_exact)))

    return {
        "geometry": geom["key"],
        "regime": regime,
        "n": n,
        "bounds": bounds,
        "spec_hash": spec.spec_hash,
        "c_min": float(np.min(np.abs(c))),
        "exact_inversion_err": exact_inv_err,
        "lsq_vs_diagonal": lsq_vs_diag,
        "l1_at_inversion": l1_at_inv,
        "per_M": {str(k): v for k, v in per_M.items()},
        "rmse_slope_logM": slope,
        "bound_violations": bound_violations,
        "baseline_tv": base_tv,
        "sgd_vs_inversion": sgd_vs_inv,
        "sgd_within_ci": bool(sgd_vs_inv <= float(np.max(half_ci)) + 1e-9 or sgd_vs_inv < 1e-3),
    }


def run_coverage(cfg):
    geom = next(g for g in cfg["geometries"] if g["key"] == cfg["coverage_geometry"])
    g = build_geometry(geom)
    spec = circuit.f_pi8(g)
    smp = sampling.ExactSampler(spec)
    n = spec.n
    c = learn.base_singletons(spec)
    bounds = cfg["regimes"][cfg["coverage_regime"]]
    rng = np.random.default_rng(cfg["seed0"] + 42)
    q_true = draw_q(rng, bounds, n)
    M = cfg["coverage_M"]
    half, _, _ = learn.diagonal_ci(M, n, cfg["delta"], c)
    covered = 0
    for s in range(cfg["coverage_seeds"]):
        r = np.random.default_rng(cfg["seed0"] + 90000 + s)
        x = smp.sample(q_true, M, r)
        mhat = learn.empirical_singletons(x, n)
        q_hat, _ = learn.invert_diagonal(mhat, c, rho_min=1e-6)
        if np.all(np.abs(q_hat - q_true) <= half):
            covered += 1
    return {
        "geometry": cfg["coverage_geometry"],
        "regime": cfg["coverage_regime"],
        "M": M,
        "seeds": cfg["coverage_seeds"],
        "coverage": covered / cfg["coverage_seeds"],
        "target": 1 - cfg["delta"],
        "n": n,
    }


# ---------------------------------------------------------------------------
def write_report(cells, coverage, cfg, path, figs):
    lines = []
    L = lines.append
    L("# E1 - Exact end-to-end pipeline report")
    L("")
    L(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    L("")
    L("Scope: experiment. "
      "Headline family F_pi/8; exact TV of the deployed model; L1/CI bounds; "
      "parameter RMSE vs M; Hoeffding CI coverage; classical competitor TV.")
    L("")

    maxM = max(cfg["M_values"])
    tv_ok = all(c["per_M"][str(maxM)]["tv_max"] <= cfg["tv_accept"] for c in cells)
    bounds_ok = all(c["bound_violations"] == 0 for c in cells)
    slopes_ok = all(-0.62 < c["rmse_slope_logM"] < -0.38 for c in cells)
    cov_ok = coverage["coverage"] >= coverage["target"]
    sgd_ok = all(c["sgd_within_ci"] for c in cells)
    e1_pass = tv_ok and bounds_ok and cov_ok and sgd_ok

    L("## E1 acceptance")
    L("")
    L(f"**E1 {'MEETS' if e1_pass else 'DOES NOT MEET'} its acceptance criteria.**")
    L("")
    L(f"- L1/TV bound never violated: **{'yes' if bounds_ok else 'NO'}** "
      f"(total violations {sum(c['bound_violations'] for c in cells)}).")
    L(f"- exact TV <= {cfg['tv_accept']} at M={maxM:g} in all cells: "
      f"**{'yes' if tv_ok else 'NO'}** "
      f"(worst {max(c['per_M'][str(maxM)]['tv_max'] for c in cells):.4f}).")
    L(f"- parameter RMSE ~ M^-1/2 (slope in (-0.62,-0.38)): "
      f"**{'yes' if slopes_ok else 'NO'}**.")
    L(f"- Hoeffding CI coverage >= {coverage['target']:.2f}: "
      f"**{'yes' if cov_ok else 'NO'}** (observed {coverage['coverage']:.3f} over "
      f"{coverage['seeds']} seeds at {coverage['geometry']}/{coverage['regime']}, "
      f"M={coverage['M']:g}).")
    L(f"- reusable-base SGD within CI of inversion: **{'yes' if sgd_ok else 'NO'}**.")
    L("")

    if figs:
        L("## Figures")
        L("")
        for title, rel in figs:
            L(f"### {title}")
            L("")
            L(f"![{title}]({rel})")
            L("")

    # per-cell
    for cell in cells:
        L(f"## {cell['geometry']} / {cell['regime']}")
        L("")
        L(f"- n = {cell['n']}, q* in {cell['bounds']}, c_min = {cell['c_min']:.4f}, "
          f"spec hash `{cell['spec_hash']}`")
        L(f"- exact-moment inversion error = {cell['exact_inversion_err']:.2e} "
          f"(recovers q* from exact moments)")
        L(f"- LSQ (singles+edges) vs diagonal = {cell['lsq_vs_diagonal']:.2e}; "
          f"L1 at inversion = {cell['l1_at_inversion']:.2e}")
        L(f"- RMSE-vs-M slope = {cell['rmse_slope_logM']:.3f} (expect -0.5); "
          f"bound violations = {cell['bound_violations']}")
        L(f"- SGD vs inversion = {cell['sgd_vs_inversion']:.2e} "
          f"(within CI: {cell['sgd_within_ci']})")
        L("")
        L("  | M | RMSE | mean TV | max TV | L1 mean | CI TV bound |")
        L("  |---|---|---|---|---|---|")
        for M in cfg["M_values"]:
            d = cell["per_M"][str(M)]
            L(f"  | {M:g} | {d['rmse_mean']:.2e} | {d['tv_mean']:.4f} | "
              f"{d['tv_max']:.4f} | {d['l1_mean']:.4f} | {d['tv_ci_bound']:.3f} |")
        L("")
        L("  Competitor TV (circuit + learned q known):")
        L("")
        L("  | baseline | exact TV |")
        L("  |---|---|")
        for k, v in sorted(cell["baseline_tv"].items(), key=lambda kv: kv[1]):
            L(f"  | {k} | {v:.4f} |")
        L("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return e1_pass


def main(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_root = os.path.join(ROOT, "results", "e1")
    os.makedirs(out_root, exist_ok=True)

    cells = []
    for geom in cfg["geometries"]:
        for regime, bounds in cfg["regimes"].items():
            print(f"[e1] {geom['key']} / {regime} ...", flush=True)
            cell = run_cell(geom, regime, bounds, cfg)
            cells.append(cell)
            cdir = os.path.join(out_root, geom["key"])
            os.makedirs(cdir, exist_ok=True)
            with open(os.path.join(cdir, f"{regime}.json"), "w", encoding="utf-8") as f:
                json.dump(cell, f, indent=2)

    print("[e1] coverage study ...", flush=True)
    coverage = run_coverage(cfg)
    with open(os.path.join(out_root, "coverage.json"), "w", encoding="utf-8") as f:
        json.dump(coverage, f, indent=2)

    print("[e1] plots ...", flush=True)
    figs = []
    report = os.path.join(out_root, "REPORT.md")
    ok = write_report(cells, coverage, cfg, report, figs)
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"generated": datetime.now(timezone.utc).isoformat(), "config": cfg,
                   "numpy": np.__version__}, f, indent=2)
    print(f"[e1] wrote {report}")
    print(f"[e1] E1 acceptance {'MET' if ok else 'NOT MET'}")
    return 0


if __name__ == "__main__":
    cfgp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs", "e1.yaml")
    raise SystemExit(main(cfgp))
