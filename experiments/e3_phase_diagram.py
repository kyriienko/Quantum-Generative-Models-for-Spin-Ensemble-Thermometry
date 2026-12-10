"""E3 - Learnability / hardness phase diagram.

For each geometry and family (F_pi/8, RW-type CZ) sweep the mean flip ``q`` and
record TV(p_q, Unif), chi^2, collision probability, Fourier weight profiles, the
exact TV of degree-l Fourier-truncation samplers, and the diagonal-inversion
learning error at fixed M.

Run:  python experiments/e3_phase_diagram.py [configs/e3.yaml]
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import baselines, circuit, exact, graphs, learn, sampling  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_graph(gc):
    if gc["kind"] == "square":
        return graphs.square(gc["w"], gc["L"])
    if gc["kind"] == "heavy_hex_sub":
        return graphs.heavy_hex_sub(gc["n"])
    raise ValueError(gc["kind"])


def build_spec(graph, family, seed):
    if family == "fpi8":
        return circuit.f_pi8(graph)
    if family == "rw_cz_t":
        return circuit.rw_cz_t(graph, seed=seed)
    raise ValueError(family)


def run_cell(geom, family, cfg):
    graph = build_graph(geom)
    spec = build_spec(graph, family, cfg["gen_seed"])
    n = spec.n
    smp = sampling.ExactSampler(spec)
    P0 = smp.P0
    unif = np.full(1 << n, 1.0 / (1 << n))
    c = learn.base_singletons(spec)
    can_learn = float(np.min(np.abs(c))) > 1e-9

    prof0 = exact.fourier_profile(P0, n).tolist()
    rows = []
    for q in cfg["q_values"]:
        qv = np.full(n, float(q))
        pq = smp.distribution(qv)
        tv_u = exact.tv(pq, unif)
        chi2 = exact.chi2(pq)
        collision = float(np.sum(pq ** 2))
        trunc = {}
        for ell in cfg["trunc_orders"]:
            pt = baselines.fourier_truncation(spec, qv, ell)
            trunc[ell] = exact.tv(pt, pq)
        row = {
            "q": float(q),
            "tv_uniform": float(tv_u),
            "chi2": float(chi2),
            "collision_ratio": float(collision * (1 << n)),  # 1 = uniform
            "trunc_tv": {str(k): float(v) for k, v in trunc.items()},
        }
        if can_learn and q > 0:
            rng = np.random.default_rng(cfg["gen_seed"] + int(q * 1000))
            x = smp.sample(qv, cfg["learn_M"], rng)
            m1 = learn.empirical_singletons(x, n)
            q_hat, _ = learn.invert_diagonal(m1, c, rho_min=1e-6)
            row["learn_rmse"] = float(np.sqrt(np.mean((q_hat - qv) ** 2)))
            row["learn_tv"] = float(exact.tv(smp.distribution(q_hat), pq))
        rows.append(row)

    # representative Fourier profile of p_q (middle q)
    qmid = cfg["q_values"][len(cfg["q_values"]) // 2]
    prof_q = exact.fourier_profile(smp.distribution(np.full(n, qmid)), n).tolist()

    return {
        "geometry": geom["key"], "family": family, "n": n,
        "c_min": float(np.min(np.abs(c))), "can_learn": can_learn,
        "fourier_profile_p0": prof0,
        "fourier_profile_pq_mid": prof_q, "q_mid": float(qmid),
        "sweep": rows,
    }


def make_plots(results, cfg, out_root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    figdir = os.path.join(out_root, "figures")
    os.makedirs(figdir, exist_ok=True)
    figs = []

    def style(cell):
        ls = "-" if cell["family"] == "fpi8" else "--"
        return ls

    # (1) TV to uniform vs q (family separation + n collapse)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for cell in results:
        q = [r["q"] for r in cell["sweep"]]
        y = [r["tv_uniform"] for r in cell["sweep"]]
        ax.plot(q, y, style(cell), marker="o", ms=3,
                label=f"{cell['family']} {cell['geometry']} (n={cell['n']})")
    ax.set(xlabel="mean flip q", ylabel="TV(p_q, Uniform)",
           title="E3: distance to uniform (solid=F_pi/8, dashed=RW-CZ)")
    ax.set_yscale("log")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "tv_uniform.png"), dpi=150)
    plt.close(fig)
    figs.append(("TV to uniform vs q", "figures/tv_uniform.png"))

    # (2) Fourier-truncation TV vs q (F_pi/8 only; where low-l fails)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for cell in results:
        if cell["family"] != "fpi8":
            continue
        q = [r["q"] for r in cell["sweep"]]
        for ell in cfg["trunc_orders"]:
            y = [r["trunc_tv"][str(ell)] for r in cell["sweep"]]
            ax.plot(q, y, marker="o", ms=3,
                    label=f"{cell['geometry']} l={ell}")
    ax.axhline(0.2, color="r", ls=":", label="0.2")
    ax.set(xlabel="mean flip q", ylabel="TV(trunc_l, p_q)",
           title="E3: Fourier-truncation sampler error (F_pi/8)")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "trunc_tv.png"), dpi=150)
    plt.close(fig)
    figs.append(("Fourier-truncation TV vs q (F_pi/8)", "figures/trunc_tv.png"))

    # (3) Fourier weight profile of p0 (family contrast) for the largest n per family
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for cell in results:
        prof = np.array(cell["fourier_profile_p0"])
        w = np.arange(len(prof))
        ax.plot(w[1:], prof[1:] + 1e-300, style(cell), marker="o", ms=3,
                label=f"{cell['family']} {cell['geometry']}")
    ax.set_yscale("log")
    ax.set(xlabel="Fourier weight |S|", ylabel=r"$\sum_{|S|=w}\hat p_0(S)^2$",
           title="E3: base Fourier weight profile (low-weight = learnable)")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fourier_profile.png"), dpi=150)
    plt.close(fig)
    figs.append(("Base Fourier weight profile", "figures/fourier_profile.png"))

    # (4) learning TV vs q (F_pi/8)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for cell in results:
        if not cell["can_learn"]:
            continue
        q = [r["q"] for r in cell["sweep"] if "learn_tv" in r]
        y = [r["learn_tv"] for r in cell["sweep"] if "learn_tv" in r]
        ax.plot(q, y, marker="o", ms=3, label=f"{cell['geometry']} (n={cell['n']})")
    ax.set(xlabel="mean flip q", ylabel="TV(p_qhat, p_q)",
           title=f"E3: diagonal-inversion deployment TV (F_pi/8, M={cfg['learn_M']:g})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "learn_tv.png"), dpi=150)
    plt.close(fig)
    figs.append(("Learning deployment TV vs q (F_pi/8)", "figures/learn_tv.png"))

    return figs


def write_report(results, cfg, path, figs):
    lines = []
    L = lines.append
    L("# E3 - Learnability / hardness phase diagram report")
    L("")
    L(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    L("")
    L("Scope: experiment. "
      "Exact sweeps (n <= 20) of F_pi/8 and RW-type CZ families.")
    L("")

    # qualitative findings
    fpi8 = [c for c in results if c["family"] == "fpi8"]
    rw = [c for c in results if c["family"] == "rw_cz_t"]
    rw_tv = [max(r["tv_uniform"] for r in c["sweep"]) for c in rw]
    fpi8_tv = [max(r["tv_uniform"] for r in c["sweep"]) for c in fpi8]
    L("## Findings")
    L("")
    L(f"- RW-type CZ families sit essentially on uniform: max TV(p_q, Unif) over the "
      f"sweep = {max(rw_tv):.2e} (all geometries).")
    L(f"- F_pi/8 families stay Theta(1) from uniform at small q: max TV = "
      f"{max(fpi8_tv):.3f}.")
    # deployment window: q where trunc_l4 TV >= 0.2 for F_pi/8 largest n
    big = max(fpi8, key=lambda c: c["n"])
    qs_fail = [r["q"] for r in big["sweep"] if r["trunc_tv"]["4"] >= 0.2]
    if qs_fail:
        L(f"- On {big['geometry']} (n={big['n']}), the degree-4 truncation sampler is "
          f">= 0.2 from p_q for q <= {max(qs_fail):.3f} (low-weight structure a cheap "
          "classical sampler cannot capture there).")
    else:
        L(f"- On {big['geometry']} (n={big['n']}), the degree-4 truncation sampler stays "
          "< 0.2 from p_q across the whole sweep.")
    L("")
    L("_The RW-type -> uniform collapse and the F_pi/8 low-weight Fourier mass "
      "reproduce the E0 even-cut no-go at the distribution level: CZ spectra are "
      "invisible, F_pi/8 spectra are not._")
    L("")

    if figs:
        L("## Figures")
        L("")
        for title, rel in figs:
            L(f"### {title}")
            L("")
            L(f"![{title}]({rel})")
            L("")

    for cell in results:
        L(f"## {cell['family']} / {cell['geometry']} (n={cell['n']})")
        L("")
        L(f"- c_min = {cell['c_min']:.4f}, learnable (diagonal) = {cell['can_learn']}")
        L("")
        L("  | q | TV(Unif) | chi2 | collision/unif | trunc l2 | trunc l4 | learn TV |")
        L("  |---|---|---|---|---|---|---|")
        for r in cell["sweep"]:
            lt = f"{r['learn_tv']:.4f}" if "learn_tv" in r else "-"
            L(f"  | {r['q']:.2f} | {r['tv_uniform']:.3e} | {r['chi2']:.3e} | "
              f"{r['collision_ratio']:.3f} | {r['trunc_tv']['2']:.4f} | "
              f"{r['trunc_tv']['4']:.4f} | {lt} |")
        L("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_root = os.path.join(ROOT, "results", "e3")
    os.makedirs(out_root, exist_ok=True)

    results = []
    for geom in cfg["geometries"]:
        for family in cfg["families"]:
            print(f"[e3] {family} / {geom['key']} ...", flush=True)
            cell = run_cell(geom, family, cfg)
            results.append(cell)
            cdir = os.path.join(out_root, geom["key"])
            os.makedirs(cdir, exist_ok=True)
            with open(os.path.join(cdir, f"{family}.json"), "w", encoding="utf-8") as f:
                json.dump(cell, f, indent=2)

    print("[e3] plots ...", flush=True)
    figs = make_plots(results, cfg, out_root)
    report = os.path.join(out_root, "REPORT.md")
    write_report(results, cfg, report, figs)
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"generated": datetime.now(timezone.utc).isoformat(), "config": cfg,
                   "numpy": np.__version__}, f, indent=2)
    print(f"[e3] wrote {report}")
    return 0


if __name__ == "__main__":
    cfgp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs", "e3.yaml")
    raise SystemExit(main(cfgp))
