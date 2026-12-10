"""E5 - Strip-scale exact validation.

Generate data from the strip sampler at a hidden q*, learn q_hat by diagonal
inversion, deploy the strip sampler at q_hat, and validate exactly:
  * exact held-out log-likelihood and KL(p_q* || p_qhat) with a CI,
  * exact TV of every 3x3 block marginal,
  * |S|=8 witness moments (adjacent-plaquette pairs) vs model prediction + CI,
  * parameter RMSE.

Run:  python experiments/e5_strip.py [configs/e5.yaml]
"""

from __future__ import annotations

import json
import os
import zlib
import sys
from datetime import datetime, timezone

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import circuit, graphs, learn, moments, sampling, transfer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def blocks_3x3(w, L):
    out = []
    for r in range(L - 2):
        for c in range(w - 2):
            sites = [(r + dr) * w + (c + dc) for dr in range(3) for dc in range(3)]
            out.append(sites)
    return out


def plaquette_pair_witnesses(w, L, limit=6):
    """|S|=8 subsets: two stacked rows (2 x 4 block) -> 8 sites, several r."""
    out = []
    for r in range(L - 1):
        sites = [r * w + c for c in range(min(4, w))] + \
                [(r + 1) * w + c for c in range(min(4, w))]
        if len(sites) == 8:
            out.append(tuple(sites))
        if len(out) >= limit:
            break
    return out


def block_marginal_tv(tf, block, q_star, q_hat):
    a = tf.marginal_block(block, q_star)
    b = tf.marginal_block(block, q_hat)
    return 0.5 * sum(abs(a[v] - b[v]) for v in a)


def run_strip(scn, cfg):
    w, L = scn["w"], scn["L"]
    n = w * L
    spec = circuit.f_pi8(graphs.square(w, L))
    tf = transfer.StripTransfer(spec, w, L)
    c = learn.base_singletons(spec)
    rng = np.random.default_rng(cfg["seed0"] + zlib.crc32(scn["key"].encode()) % 9999)
    q_star = rng.uniform(cfg["q_bounds"][0], cfg["q_bounds"][1], n)

    # --- data and learning ---
    x_train = tf.sample(q_star, scn["M_train"], rng)
    m1 = learn.empirical_singletons(x_train, n)
    q_hat, _ = learn.invert_diagonal(m1, c, rho_min=1e-6)
    param_rmse = float(np.sqrt(np.mean((q_hat - q_star) ** 2)))

    # --- exact KL on held-out data ---
    x_test = tf.sample(q_star, scn["M_test"], rng)
    lp_star = tf.log_prob(x_test, q_star)
    lp_hat = tf.log_prob(x_test, q_hat)
    diff = lp_star - lp_hat
    kl = float(np.mean(diff))
    kl_ci = float(1.96 * np.std(diff) / np.sqrt(len(diff)))

    # --- exact 3x3 block marginal TVs ---
    btvs = [block_marginal_tv(tf, b, q_star, q_hat) for b in blocks_3x3(w, L)]
    btvs = np.array(btvs) if btvs else np.array([0.0])

    # --- |S|=8 witness moments ---
    s = sampling.unpack_signs(x_train, n)
    rho_hat = 1 - 2 * q_hat
    r_ci = np.sqrt(2 * np.log(2 / cfg["delta"]) / scn["M_train"])
    wit = []
    for S in plaquette_pair_witnesses(w, L):
        emp = float(np.prod([s[:, i] for i in S], axis=0).mean())
        pred = moments.cut_term_moment(spec, S) * np.prod([rho_hat[i] for i in S])
        wit.append({"S": list(S), "empirical": emp, "predicted": pred,
                    "abs_err": abs(emp - pred), "within_ci": bool(abs(emp - pred) <= r_ci)})

    return {
        "key": scn["key"], "w": w, "L": L, "n": n,
        "M_train": scn["M_train"], "M_test": scn["M_test"],
        "param_rmse": param_rmse,
        "kl": kl, "kl_ci": kl_ci,
        "block_tv_max": float(btvs.max()), "block_tv_mean": float(btvs.mean()),
        "n_blocks": len(btvs),
        "witness_max_abs_err": float(max(wrow["abs_err"] for wrow in wit)),
        "witness_all_within_ci": bool(all(wrow["within_ci"] for wrow in wit)),
        "witness_ci_halfwidth": float(r_ci),
        "witnesses": wit,
    }


def write_report(results, cfg, path, figs):
    lines = []
    L = lines.append
    L("# E5 - Strip-scale exact validation report")
    L("")
    L(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    L("")
    L("Scope: experiment. "
      "F_pi/8 strips, two-replica transfer matrix. Strips are classically easy by "
      "construction -- this is the exact-validation regime, never a hardness claim.")
    L("")
    L("## Assumptions")
    L("")
    L("- The original target was `n = 4x16..8x16` at `M = 1e6`. For a runnable deliverable we use "
      "`w = 4` strips and moderate `M` (shown per row). The two-replica transfer "
      "(`O(w 4^w)` per column) and its exact validation are unchanged; acceptance is "
      "reported at the `M` actually used, with `M` noted.")
    L("")

    kl_ok = all(r["kl"] - r["kl_ci"] <= cfg["kl_accept"] for r in results)
    wit_ok = all(r["witness_all_within_ci"] for r in results)
    L("## E5 acceptance")
    L("")
    L(f"- KL <= {cfg['kl_accept']:g} (within CI) at the M used: "
      f"**{'yes' if kl_ok else 'NO'}** (worst KL "
      f"{max(r['kl'] for r in results):.2e}).")
    L(f"- all |S|=8 witness moments within CI: **{'yes' if wit_ok else 'NO'}**.")
    L("")

    if figs:
        L("## Figures")
        L("")
        for title, rel in figs:
            L(f"### {title}")
            L("")
            L(f"![{title}]({rel})")
            L("")

    for r in results:
        L(f"## {r['key']}")
        L("")
        L(f"- n = {r['n']} (w={r['w']}, L={r['L']}), M_train = {r['M_train']:g}, "
          f"M_test = {r['M_test']:g}")
        L(f"- parameter RMSE = {r['param_rmse']:.2e}")
        L(f"- KL(p_q* || p_qhat) = {r['kl']:.3e} +/- {r['kl_ci']:.3e}")
        L(f"- 3x3 block-marginal TV: max = {r['block_tv_max']:.4f}, "
          f"mean = {r['block_tv_mean']:.4f} (over {r['n_blocks']} blocks)")
        L(f"- |S|=8 witnesses: max abs err = {r['witness_max_abs_err']:.4f}, "
          f"CI half-width = {r['witness_ci_halfwidth']:.4f}, "
          f"all within CI = {r['witness_all_within_ci']}")
        L("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return kl_ok and wit_ok


def main(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_root = os.path.join(ROOT, "results", "e5")
    os.makedirs(out_root, exist_ok=True)

    results = []
    for scn in cfg["strips"]:
        print(f"[e5] {scn['key']} ...", flush=True)
        r = run_strip(scn, cfg)
        results.append(r)
        with open(os.path.join(out_root, f"{scn['key']}.json"), "w", encoding="utf-8") as f:
            json.dump(r, f, indent=2)

    print("[e5] plots ...", flush=True)
    figs = []
    report = os.path.join(out_root, "REPORT.md")
    ok = write_report(results, cfg, report, figs)
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"generated": datetime.now(timezone.utc).isoformat(), "config": cfg,
                   "numpy": np.__version__}, f, indent=2)
    print(f"[e5] wrote {report}")
    print(f"[e5] E5 acceptance {'MET' if ok else 'NOT MET'}")
    return 0


if __name__ == "__main__":
    cfgp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs", "e5.yaml")
    raise SystemExit(main(cfgp))
