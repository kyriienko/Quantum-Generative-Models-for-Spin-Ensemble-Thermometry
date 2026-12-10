"""E4 - Classical competitor benchmark with identical information.

Each competitor is given the circuit and the true ``q`` and must approximate
``p_q``.  Exact TV on 2D patches; the strip transfer-matrix sampler is the
"wins on strips" entry.  Gate **G2**: does a ``q`` window exist (at the largest
n) where TV to every cheap competitor is >= threshold (0.2)?

Run:  python experiments/e4_competitors.py [configs/e4.yaml]
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import baselines, circuit, exact, graphs, sampling, transfer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def competitors_tv(spec, smp, pq, q, n, use_maxent):
    """Exact TV from each competitor to p_q (competitor has circuit + q)."""
    m1, m2 = exact.moments_from_P(pq, n)
    out = {
        "uniform": exact.tv(baselines.uniform(n), pq),
        "independent": exact.tv(baselines.independent_from_moments(m1), pq),
        "fourier_l2": exact.tv(baselines.fourier_truncation(spec, q, 2), pq),
        "fourier_l4": exact.tv(baselines.fourier_truncation(spec, q, 4), pq),
    }
    if use_maxent:
        out["pairwise_maxent"] = exact.tv(baselines.pairwise_maxent(m1, m2, n), pq)
    return {k: float(v) for k, v in out.items()}


def run_patch(patch, cfg):
    graph = graphs.square(patch["w"], patch["L"])
    spec = circuit.f_pi8(graph)
    n = spec.n
    smp = sampling.ExactSampler(spec)
    rows = []
    for qval in cfg["q_values"]:
        q = np.full(n, float(qval))
        pq = smp.distribution(q)
        tvs = competitors_tv(spec, smp, pq, q, n, patch.get("maxent", False))
        cheap = [tvs[name] for name in cfg["cheap"] if name in tvs]
        rows.append({"q": float(qval), "tv": tvs, "min_cheap": float(min(cheap))})
    # G2 window on this patch: q where min cheap >= threshold
    thr = cfg["g2_threshold"]
    window = [r["q"] for r in rows if r["min_cheap"] >= thr]
    return {"key": patch["key"], "n": n, "rows": rows,
            "g2_window": window, "g2_has_window": bool(window)}


def run_strip_demo(cfg):
    sd = cfg["strip_demo"]
    w, L = sd["w"], sd["L"]
    spec = circuit.f_pi8(graphs.square(w, L))
    n = w * L
    smp = sampling.ExactSampler(spec)
    tf = transfer.StripTransfer(spec, w, L)
    q = np.full(n, 0.08)
    pq = smp.distribution(q)
    # strip transfer reproduces p_q exactly
    p_strip = tf.prob(np.arange(1 << n), q)
    strip_tv = exact.tv(p_strip, pq)
    cheap = competitors_tv(spec, smp, pq, q, n, use_maxent=False)
    return {
        "key": sd["key"], "n": n, "w": w, "L": L, "q": 0.08,
        "strip_transfer_tv": float(strip_tv),
        "cheap_tv": cheap,
        "cost_note": f"strip transfer cost O(L*4^w); here 4^{w}={4**w} states/column. "
                     f"Width w>=10 => 4^10~1e6 states/column, the boundary where the "
                     f"strip sampler stops being cheap (justifies hard regime width>=10).",
    }


def make_plots(patches, strip, cfg, out_root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    figdir = os.path.join(out_root, "figures")
    os.makedirs(figdir, exist_ok=True)
    figs = []

    # (1) competitor TV vs q on the G2 decider patch
    dec = next(p for p in patches if p["key"] == cfg["g2_decider"])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    names = sorted({k for r in dec["rows"] for k in r["tv"]})
    for name in names:
        y = [r["tv"].get(name, np.nan) for r in dec["rows"]]
        q = [r["q"] for r in dec["rows"]]
        ax.plot(q, y, marker="o", ms=3, label=name)
    ax.axhline(cfg["g2_threshold"], color="r", ls=":", label=f"G2 {cfg['g2_threshold']}")
    ax.set(xlabel="mean flip q", ylabel="exact TV(competitor, p_q)",
           title=f"E4: competitor TV on {dec['key']} (n={dec['n']})")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "competitors_decider.png"), dpi=150)
    plt.close(fig)
    figs.append(("Competitor TV on the G2 decider patch", "figures/competitors_decider.png"))

    # (2) min-cheap-competitor TV vs q, all patches (the G2 envelope)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for p in patches:
        q = [r["q"] for r in p["rows"]]
        y = [r["min_cheap"] for r in p["rows"]]
        ax.plot(q, y, marker="o", ms=3, label=f"{p['key']} (n={p['n']})")
    ax.axhline(cfg["g2_threshold"], color="r", ls=":", label=f"G2 {cfg['g2_threshold']}")
    ax.fill_between([0, max(cfg["q_values"])], cfg["g2_threshold"], 1.0, color="g", alpha=0.07)
    ax.set(xlabel="mean flip q", ylabel="min over cheap competitors  TV",
           title="E4: smallest cheap-competitor TV (above red = G2 window)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "min_cheap.png"), dpi=150)
    plt.close(fig)
    figs.append(("Minimum cheap-competitor TV (G2 envelope)", "figures/min_cheap.png"))

    return figs


def write_report(patches, strip, cfg, path, figs):
    lines = []
    L = lines.append
    L("# E4 - Classical competitor benchmark report")
    L("")
    L(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    L("")
    L("Scope: experiment "
      "(sections 5, 7). Every competitor is given the circuit and the true q.")
    L("")

    dec = next(p for p in patches if p["key"] == cfg["g2_decider"])
    thr = cfg["g2_threshold"]
    L("## Gate G2")
    L("")
    if dec["g2_has_window"]:
        w = dec["g2_window"]
        L(f"**G2 PASSES on {dec['key']} (n={dec['n']}).** A q-window exists where TV to "
          f"every cheap competitor ({', '.join(cfg['cheap'])}) is >= {thr}: "
          f"q in [{min(w):.2f}, {max(w):.2f}].")
    else:
        L(f"**G2 does NOT find a window on {dec['key']} (n={dec['n']}).** No q has TV to "
          f"every cheap competitor >= {thr}; choose another family or report the boundary.")
    L("")
    L("_Cheap set excludes the strip transfer matrix (exact but exponential in width) "
      "and empirical resampling (needs data, not a fresh-sample statement)._")
    L("")

    # strip demo
    L("## Strip 'wins on strips' entry")
    L("")
    L(f"- {strip['key']} (n={strip['n']}, w={strip['w']}): the strip transfer-matrix "
      f"sampler reproduces p_q **exactly** -- TV = {strip['strip_transfer_tv']:.2e} at "
      f"q={strip['q']}, while cheap competitors are far "
      f"(uniform {strip['cheap_tv']['uniform']:.3f}, independent "
      f"{strip['cheap_tv']['independent']:.3f}, fourier_l4 {strip['cheap_tv']['fourier_l4']:.3f}).")
    L(f"- {strip['cost_note']}")
    L("")

    if figs:
        L("## Figures")
        L("")
        for title, rel in figs:
            L(f"### {title}")
            L("")
            L(f"![{title}]({rel})")
            L("")

    for p in patches:
        L(f"## {p['key']} (n={p['n']})")
        L("")
        wtext = (f"q in [{min(p['g2_window']):.2f}, {max(p['g2_window']):.2f}]"
                 if p["g2_has_window"] else "none")
        L(f"- G2 window (min cheap TV >= {thr}): {wtext}")
        L("")
        names = sorted({k for r in p["rows"] for k in r["tv"]})
        L("  | q | " + " | ".join(names) + " | min cheap |")
        L("  |---|" + "|".join(["---"] * (len(names) + 1)) + "|")
        for r in p["rows"]:
            cells = " | ".join(f"{r['tv'].get(nm, float('nan')):.3f}" for nm in names)
            L(f"  | {r['q']:.2f} | {cells} | {r['min_cheap']:.3f} |")
        L("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return dec["g2_has_window"]


def main(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_root = os.path.join(ROOT, "results", "e4")
    os.makedirs(out_root, exist_ok=True)

    patches = []
    for patch in cfg["exact_patches"]:
        print(f"[e4] {patch['key']} ...", flush=True)
        r = run_patch(patch, cfg)
        patches.append(r)
        with open(os.path.join(out_root, f"{patch['key']}.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2)

    print("[e4] strip demo ...", flush=True)
    strip = run_strip_demo(cfg)
    with open(os.path.join(out_root, "strip_demo.json"), "w", encoding="utf-8") as f:
        json.dump(strip, f, indent=2)

    print("[e4] plots ...", flush=True)
    figs = make_plots(patches, strip, cfg, out_root)
    report = os.path.join(out_root, "REPORT.md")
    g2 = write_report(patches, strip, cfg, report, figs)
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"generated": datetime.now(timezone.utc).isoformat(), "config": cfg,
                   "numpy": np.__version__}, f, indent=2)
    print(f"[e4] wrote {report}")
    print(f"[e4] G2 window on decider: {'YES' if g2 else 'NO'}")
    return 0


if __name__ == "__main__":
    cfgp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs", "e4.yaml")
    raise SystemExit(main(cfgp))
