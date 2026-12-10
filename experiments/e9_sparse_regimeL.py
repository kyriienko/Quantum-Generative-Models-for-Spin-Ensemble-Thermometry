"""E9 - The sparse ensemble in the low-temperature regime (Theorem A, numerically).

For n = 12..24, instances C ~ F_sp(n, gamma ln n / n) with theta_e = +-pi/8 (random sign) and
phi_j uniform on {1,3,5,7} pi/8; hidden spectrum with sum_i q_i = delta; M exact samples;
singles-only inversion; exact deployed TV(p_qhat, p_q*); the Hoeffding TV certificate
sum_j r/(2|c_j|); the collision ratio Z_0 (anticoncentration) and TV(p_q, p_0) (transfer).
The sample-complexity driver is S_1 := sum_j 1/|c_j| (Theorem A: M ~ S_1^2 tau^-2 log n).

Run:  python experiments/e9_sparse_regimeL.py [configs/e9.yaml]
"""

from __future__ import annotations

import json
import math
import os
import sys
from datetime import datetime, timezone

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import circuit, exact, graphs, learn  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ODD = np.array([1, 3, 5, 7]) * math.pi / 8


def fsparse(n, p, rng):
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]
    g = graphs.Graph(n=n, edges=tuple(sorted(edges)), name=f"fsp_n{n}")
    theta = rng.choice([-1.0, 1.0], len(edges)) * math.pi / 8
    phi = rng.choice(ODD, n)
    return circuit.from_graph(g, theta if len(edges) else [], phi, name=f"fsp_n{n}")


def sample_from(P, M, rng, n):
    cdf = np.cumsum(P)
    xs = np.searchsorted(cdf, rng.random(M))
    return np.minimum(xs, len(P) - 1)


def run_instance(n, k, cfg):
    rng = np.random.default_rng(cfg["seed0"] + 1000 * n + k)
    p = cfg["gamma"] * math.log(n) / n
    spec = fsparse(n, p, rng)
    c = learn.base_singletons(spec)
    P0 = exact.p0(spec.edges, spec.theta, spec.phi, n=n)
    Z0 = float((2 ** n) * np.sum(P0 ** 2))
    u = rng.uniform(0, 1, n)
    q_star = cfg["delta_total"] * u / u.sum()
    Pq = exact.xor_convolve(P0, exact.bernoulli(q_star))
    Pq = np.maximum(Pq, 0) / Pq.sum()
    out = {"n": n, "instance": k, "edges": len(spec.edges), "dmax": max(spec.degree()),
           "c_min": float(np.min(np.abs(c))), "S1": float(np.sum(1 / np.abs(c))), "Z0": Z0,
           "tv_q_vs_p0": float(exact.tv(Pq, P0)), "sum_q": float(q_star.sum()), "per_M": {}}
    for M in cfg["M_values"]:
        xs = sample_from(Pq, M, rng, n)
        bits = ((xs[:, None] >> np.arange(n)) & 1)
        mhat = 1 - 2 * bits.mean(axis=0)
        q_hat, _ = learn.invert_diagonal(mhat, c, rho_min=-1.0)
        q_hat = np.clip(q_hat, 0, 0.5)
        Pqh = exact.xor_convolve(P0, exact.bernoulli(q_hat))
        Pqh = np.maximum(Pqh, 0) / Pqh.sum()
        tv = float(exact.tv(Pqh, Pq))
        r = learn.hoeffding_radius(M, n, cfg["delta_ci"])
        out["per_M"][str(M)] = {"tv": tv, "param_l1": float(np.sum(np.abs(q_hat - q_star))),
                                "param_max": float(np.max(np.abs(q_hat - q_star))),
                                "certificate": float(min(1.0, np.sum(r / (2 * np.abs(c))))),
                                "M_needed_for_target": float(M * (tv / cfg["tv_target"]) ** 2)}
    return out


def main(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_root = os.path.join(ROOT, "results", "e9")
    os.makedirs(out_root, exist_ok=True)
    rows = []
    for n in cfg["ns"]:
        for k in range(cfg["instances"][n]):
            print(f"[e9] n={n} instance {k} ...", flush=True)
            rows.append(run_instance(n, k, cfg))
    with open(os.path.join(out_root, "instances.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    figs = make_plots(rows, cfg, out_root)
    write_report(rows, cfg, os.path.join(out_root, "REPORT.md"), figs)
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"generated": datetime.now(timezone.utc).isoformat(), "config": cfg,
                   "numpy": np.__version__}, f, indent=2)
    print("[e9] wrote results/e9/REPORT.md")
    return 0


def agg(rows, key, fn=np.mean):
    out = {}
    for n in sorted({r["n"] for r in rows}):
        out[n] = float(fn([key(r) for r in rows if r["n"] == n]))
    return out


def make_plots(rows, cfg, out_root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    figdir = os.path.join(out_root, "figures")
    os.makedirs(figdir, exist_ok=True)
    figs = []
    Ms = cfg["M_values"]
    ns = sorted({r["n"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for n in ns:
        tv = [np.mean([r["per_M"][str(M)]["tv"] for r in rows if r["n"] == n]) for M in Ms]
        axes[0].plot(Ms, tv, "o-", label=f"n={n}")
    axes[0].plot(Ms, 0.3 * (np.array(Ms) / Ms[0]) ** -0.5, "k--", lw=0.8, label="$M^{-1/2}$")
    axes[0].set(xscale="log", yscale="log", xlabel="M", ylabel="exact TV(p_q̂, p_q*)", title="E9: regime L learning curves (F_sp, γ=%g)" % cfg["gamma"])
    axes[0].legend(fontsize=7)
    S1 = agg(rows, lambda r: r["S1"])
    Mn = agg(rows, lambda r: r["per_M"][str(max(Ms))]["M_needed_for_target"])
    axes[1].plot(ns, [S1[n] for n in ns], "o-", label="$S_1=\\sum_j 1/|c_j|$ (instance mean)")
    axes[1].plot(ns, [Mn[n] ** 0.5 for n in ns], "s--", label="$\\sqrt{M}$ needed for TV ≤ %g" % cfg["tv_target"])
    ref = np.array(ns, float) ** (1 + 0.414 * cfg["gamma"])
    axes[1].plot(ns, ref * S1[ns[0]] / ref[0], "k:", lw=0.8, label="$n^{1+0.414\\gamma}$")
    axes[1].set(xscale="log", yscale="log", xlabel="n", title="sample-complexity driver vs n")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "regimeL.png"), dpi=150)
    plt.close(fig)
    figs.append(("Regime-L learning curves and the sample-complexity driver", "figures/regimeL.png"))
    return figs


def write_report(rows, cfg, path, figs):
    L = []
    A = L.append
    A("# E9 - F_sp in the low-temperature regime (Theorem A numerically)")
    A("")
    A(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    A("")
    A(f"Scope: E9. F_sp(n, γ ln n / n) with γ={cfg['gamma']}, θ_e = ±π/8, φ_j ∈ {{1,3,5,7}}π/8; "
      f"spectrum with Σ q_i = {cfg['delta_total']}; singles-only inversion; exact deployed TV. "
      "Theorem A predicts M ~ S_1² τ⁻² log n with S_1 = Σ_j 1/|c_j| ≈ √2 n^{1+0.414γ}.")
    A("")
    if figs:
        A("## Figures")
        A("")
        for t, rel in figs:
            A(f"### {t}")
            A("")
            A(f"![{t}]({rel})")
            A("")
    ns = sorted({r["n"] for r in rows})
    Ms = cfg["M_values"]
    A("## Instance means")
    A("")
    A("| n | instances | edges | d_max | c_min | S_1 | Z_0 | TV(p_q, p_0) | " + " | ".join(f"TV at M={M:g}" for M in Ms) + f" | M needed for TV≤{cfg['tv_target']} |")
    A("|---|---|---|---|---|---|---|---|" + "---|" * len(Ms) + "---|")
    for n in ns:
        rs = [r for r in rows if r["n"] == n]
        tvs = " | ".join(f"{np.mean([r['per_M'][str(M)]['tv'] for r in rs]):.4f}" for M in Ms)
        A(f"| {n} | {len(rs)} | {np.mean([r['edges'] for r in rs]):.1f} | {np.mean([r['dmax'] for r in rs]):.1f} | "
          f"{np.mean([r['c_min'] for r in rs]):.4f} | {np.mean([r['S1'] for r in rs]):.0f} | {np.mean([r['Z0'] for r in rs]):.2f} | "
          f"{np.mean([r['tv_q_vs_p0'] for r in rs]):.3f} | {tvs} | {np.mean([r['per_M'][str(max(Ms))]['M_needed_for_target'] for r in rs]):.2e} |")
    A("")
    S1 = agg(rows, lambda r: r["S1"]); Mn = agg(rows, lambda r: r["per_M"][str(max(Ms))]["M_needed_for_target"])
    xs = np.log(ns)
    s1_slope = float(np.polyfit(xs, np.log([S1[n] for n in ns]), 1)[0])
    mn_slope = float(np.polyfit(xs, np.log([Mn[n] for n in ns]), 1)[0])
    A(f"Fitted exponents over n={ns[0]}..{ns[-1]}: S_1 ~ n^{s1_slope:.2f} (Theorem A: n^{1 + 0.414 * cfg['gamma']:.2f}); "
      f"M needed ~ n^{mn_slope:.2f} (prediction 2 × S_1 exponent = n^{2 * (1 + 0.414 * cfg['gamma']):.2f}, up to the log).")
    A("")
    A("## Per instance")
    A("")
    A("| n | k | d_max | c_min | Z_0 | " + " | ".join(f"M={M:g}: TV / L1 / certificate" for M in Ms) + " |")
    A("|---|---|---|---|---|" + "---|" * len(Ms))
    for r in rows:
        A(f"| {r['n']} | {r['instance']} | {r['dmax']} | {r['c_min']:.4f} | {r['Z0']:.2f} | " +
          " | ".join(f"{r['per_M'][str(M)]['tv']:.4f} / {r['per_M'][str(M)]['param_l1']:.3f} / {r['per_M'][str(M)]['certificate']:.3f}" for M in Ms) + " |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    cfgp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs", "e9.yaml")
    raise SystemExit(main(cfgp))
