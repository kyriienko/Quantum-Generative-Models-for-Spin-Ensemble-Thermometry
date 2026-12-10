"""E20 - Molecular bitstring learning.

A tree molecule (backbone plus pendant spins) with random scalar couplings and a
hyperpolarised product input evolves under the spin-echo sequence
``U(t) = exp(-i t sum_e g_e X_j X_k)``; projective bitstrings at several durations are
reduced to singleton and edge-pair moments; populations and couplings are fitted jointly
from the singleton trajectories (``iqpgibbs.molecular.fit_multitime``), with parametric
bootstrap intervals and the Cramer-Rao bounds.  Validation at withheld durations:
exact TV of the full distribution (n = 12), predicted singleton / pair / triple parities
against their exact values and against the direct standard error, synthetic bitstrings
drawn from the fitted model, and (n = 60) exact block marginals.

Part A  n = 12: scales x shot budgets x shot split x repeats.
Part B  n = 60: one scale, two shot budgets (exact two-replica tree sampler).

Run:  python experiments/e20_molecular.py [configs/e20.yaml] [--part A|B] [--report-only]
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

from iqpgibbs import exact, molecular as mol  # noqa: E402
from iqpgibbs.sampling import ExactSampler  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "e20")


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


# ---------------------------------------------------------------------------
# One cell: simulate, fit, validate
# ---------------------------------------------------------------------------
def path_triples(edges, n, k):
    inc = [[] for _ in range(n)]
    for a, b in edges:
        inc[a].append(b)
        inc[b].append(a)
    out = []
    for b in range(n):
        nb = sorted(inc[b])
        for i in range(len(nb)):
            for j in range(i + 1, len(nb)):
                out.append(tuple(sorted((nb[i], b, nb[j]))))
    return out[:k]


def blocks_of(n_backbone, size, k):
    out = []
    for s in range(0, n_backbone - size + 1, max(1, (n_backbone - size) // max(k - 1, 1))):
        back = list(range(s, s + size))
        out.append(back + [n_backbone + i for i in back])
        if len(out) == k:
            break
    return out


def run_cell(m: mol.Molecule, cfg, shots_total, short_fraction, rng, exact_validate, n_gen,
             blocks=None, label=""):
    times = np.array(cfg["times_ms"], float) * 1e-3
    held = np.array(cfg["withheld_ms"], float) * 1e-3
    g_max = np.pi * cfg["g_max_hz"]
    n, edges = m.n, m.edges
    shots = mol.shot_schedule(times, shots_total, short_fraction)
    t0 = time.time()
    settings = mol.simulate_settings(m, times, shots, rng)
    t_sim = time.time() - t0
    fr = mol.fit_multitime(settings, edges, n, g_max, restarts=cfg["fit"]["restarts"],
                           grid_points=cfg["fit"]["grid_points"], sweeps=cfg["fit"]["sweeps"], rng=rng)
    ident = mol.identifiability(fr.r, fr.g, times, shots, edges, n)
    rs, gs = mol.bootstrap(fr, settings, edges, n, g_max, B=cfg["bootstrap"], rng=rng)
    r_lo, r_hi = mol.interval(rs)
    g_lo, g_hi = mol.interval(gs)
    J_err = np.abs(fr.g - m.g) / np.pi
    out = dict(
        label=label, n=n, shots_total=int(shots_total), shots=shots,
        short_fraction=short_fraction, seconds_sim=t_sim, seconds_fit=fr.seconds,
        chi2_per_point=fr.chi2_per_point, n_points=fr.n_points, restart_losses=fr.restart_losses,
        r_true=m.r, r_hat=fr.r, r_lo=r_lo, r_hi=r_hi, r_boot_sd=rs.std(0), r_crb_se=ident["se_r"],
        J_true=m.J_hz, J_hat=fr.J_hz, J_lo=g_lo / np.pi, J_hi=g_hi / np.pi,
        J_boot_sd=gs.std(0) / np.pi, J_crb_se=ident["se_g"] / np.pi,
        J_marginal_se=ident["se_g_marginal"] / np.pi,
        r_err_max=float(np.abs(fr.r - m.r).max()),
        r_err_rms=float(np.sqrt(((fr.r - m.r) ** 2).mean())),
        J_err_max_hz=float(J_err.max()), J_err_rms_hz=float(np.sqrt((J_err ** 2).mean())),
        J_within_0p5=float((J_err <= 0.5).mean()),
        J_z=J_err / np.maximum(ident["se_g"] / np.pi, 1e-12),
        J_z_within_3=float((J_err <= 3 * np.maximum(ident["se_g"] / np.pi, 1e-12)).mean()),
        J_informative=float((ident["se_g"] / np.pi <= 0.5).mean()),
        coverage_r=float(((m.r >= r_lo) & (m.r <= r_hi)).mean()),
        coverage_J=float(((m.g >= g_lo) & (m.g <= g_hi)).mean()),
        jac_rank=ident["rank"], jac_full=bool(ident["full_rank"]), jac_cond=ident["cond"],
        direct_SE=float(1 / np.sqrt(np.mean(shots))),
        held=[],
    )
    triples = path_triples(edges, n, cfg["n_triples"])
    singles = [(j,) for j in range(n)]
    pairs = [tuple(e) for e in edges]
    subsets = singles + pairs + triples
    for t in held:
        truth = np.concatenate([
            mol.predict_singletons(m.r, m.g, [t], edges, n)[0],
            mol.predict_edge_pairs(m.r, m.g, [t], edges, n)[0],
            mol.predict_moments(m.r, m.g, t, triples, edges, n) if triples else [],
        ])
        mean, lo, hi = mol.predicted_interval(rs, gs, t, subsets, edges, n)
        point = np.concatenate([
            mol.predict_singletons(fr.r, fr.g, [t], edges, n)[0],
            mol.predict_edge_pairs(fr.r, fr.g, [t], edges, n)[0],
            mol.predict_moments(fr.r, fr.g, t, triples, edges, n) if triples else [],
        ])
        err = np.abs(point - truth)
        sl = slice(0, n); pl = slice(n, n + len(pairs)); tl = slice(n + len(pairs), None)
        h = dict(t_ms=float(t * 1e3),
                 err_single_max=float(err[sl].max()), err_pair_max=float(err[pl].max()),
                 err_triple_max=float(err[tl].max()) if triples else None,
                 true_pair_max=float(np.abs(truth[pl]).max()),
                 true_triple_max=float(np.abs(truth[tl]).max()) if triples else None,
                 cover_single=float(((truth[sl] >= lo[sl]) & (truth[sl] <= hi[sl])).mean()),
                 cover_pair=float(((truth[pl] >= lo[pl]) & (truth[pl] <= hi[pl])).mean()),
                 cover_triple=float(((truth[tl] >= lo[tl]) & (truth[tl] <= hi[tl])).mean()) if triples else None)
        if exact_validate:
            Pt = ExactSampler(m.spec(t)).distribution(m.q)
            Pf = ExactSampler(mol.deploy_spec(fr.g, t, edges, n)).distribution((1 - fr.r) / 2)
            h["TV"] = float(exact.tv(Pt, Pf))
            h["TV_uniform"] = float(exact.tv(Pt, np.full(1 << n, 2.0 ** -n)))
        if n_gen:
            x = mol.sample_output(edges, fr.g, fr.r, n, t, int(n_gen), rng)
            m1, m2 = mol.moments_from_samples(x, n, edges)
            h["aug_n_gen"] = int(n_gen)
            h["aug_err_single_max"] = float(np.abs(m1 - truth[sl]).max())
            h["aug_err_pair_max"] = float(np.abs(m2 - truth[pl]).max())
        if blocks:
            ts_true = mol.TreeSampler(m.spec(t))
            ts_fit = mol.TreeSampler(mol.deploy_spec(fr.g, t, edges, n))
            tvs = []
            for blk in blocks:
                Pb_t = mol.block_output_distribution(ts_true, blk, m.r)
                Pb_f = mol.block_output_distribution(ts_fit, blk, fr.r)
                tvs.append(float(exact.tv(Pb_t, Pb_f)))
            h["block_TV"] = tvs
            h["block_TV_uniform"] = [float(exact.tv(mol.block_output_distribution(ts_true, blk, m.r),
                                                    np.full(1 << len(blk), 2.0 ** -len(blk)))) for blk in blocks]
        out["held"].append(h)
    print(f"  {label}: shots {shots_total:.0e} split {short_fraction}  r_err {out['r_err_max']:.4f}  "
          f"J_err {out['J_err_max_hz']:.2f} Hz  chi2/pt {out['chi2_per_point']:.2f}  "
          f"held TV {[round(h.get('TV', -1), 4) for h in out['held']]}  "
          f"({t_sim:.0f}+{fr.seconds:.0f} s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------
def part_a(cfg, rng):
    A = cfg["partA"]
    rows = []
    for scale in A["scales"]:
        for rep in range(A["repeats"]):
            m = mol.tree_molecule(A["n_backbone"], rng, cfg["J_range_hz"], cfg["r_pattern"], scale,
                                  name=f"tree12_s{scale}_rep{rep}")
            for total in A["shots_total"]:
                for sf in A["short_fraction"]:
                    row = run_cell(m, cfg, total, sf, rng, exact_validate=True, n_gen=A["n_gen"],
                                   label=f"scale {scale} rep {rep}")
                    row.update(scale=scale, rep=rep)
                    rows.append(row)
    return rows


def part_b(cfg, rng):
    B = cfg["partB"]
    rows = []
    blocks = blocks_of(B["n_backbone"], B["block_size"], B["n_blocks"])
    for rep in range(B["repeats"]):
        m = mol.tree_molecule(B["n_backbone"], rng, cfg["J_range_hz"], cfg["r_pattern"], B["scale"],
                              name=f"tree{2 * B['n_backbone']}_rep{rep}")
        for total in B["shots_total"]:
            row = run_cell(m, cfg, total, B["short_fraction"], rng, exact_validate=False,
                           n_gen=B["n_gen"], blocks=blocks, label=f"n={m.n} rep {rep}")
            row.update(scale=B["scale"], rep=rep, blocks=blocks)
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _f(x, nd=4):
    return "-" if x is None else f"{x:.{nd}f}"


def _agg(rows, key):
    v = [r[key] for r in rows]
    return f"{np.mean(v):.4f} ({np.min(v):.4f}-{np.max(v):.4f})"


def report_a(A, cfg, L):
    L.append("## Part A: n = 12 tree (exact validation)\n")
    L.append("Columns: mean (min-max) over repeats. TV at withheld durations is exact (brute force); "
             "`direct SE` is $1/\\sqrt{M_l}$ at the mean per-setting budget; pair/triple errors are the "
             "fitted model's exact predictions against the truth at the withheld durations; coverage = "
             "fraction of true values inside the 95 % bootstrap intervals; `aug` = estimates from "
             f"{cfg['partA']['n_gen']:.0e} synthetic bitstrings drawn from the fitted model.\n")
    for sf in cfg["partA"]["short_fraction"]:
        tag = "equal split" if sf is None else f"{sf:.0%} of shots at the shortest duration"
        L.append(f"### Shot split: {tag}\n")
        L.append("| scale | shots | max r err | rms r err | max J err (Hz) | J within 0.5 Hz | J within 3 CRB se | edges with CRB se ≤ 0.5 Hz | chi2/pt | "
                 "r cover | J cover | TV 18 / 50 / 100 ms | TV to uniform | pair err 18 / 100 ms | direct SE | aug pair err 18 ms |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for scale in cfg["partA"]["scales"]:
            for total in cfg["partA"]["shots_total"]:
                rows = [r for r in A if r["scale"] == scale and r["shots_total"] == total
                        and r["short_fraction"] == sf]
                if not rows:
                    continue
                tv = " / ".join(f"{np.mean([r['held'][i]['TV'] for r in rows]):.4f}" for i in range(3))
                tvu = " / ".join(f"{np.mean([r['held'][i]['TV_uniform'] for r in rows]):.3f}" for i in range(3))
                pe = " / ".join(f"{np.mean([r['held'][i]['err_pair_max'] for r in rows]):.1e}" for i in (0, 2))
                ag = f"{np.mean([r['held'][0]['aug_err_pair_max'] for r in rows]):.1e}"
                L.append(f"| {scale} | {total:.0e} | {_agg(rows, 'r_err_max')} | {_agg(rows, 'r_err_rms')} | "
                         f"{_agg(rows, 'J_err_max_hz')} | {_agg(rows, 'J_within_0p5')} | {_agg(rows, 'J_z_within_3')} | {_agg(rows, 'J_informative')} | {_agg(rows, 'chi2_per_point')} | "
                         f"{_agg(rows, 'coverage_r')} | {_agg(rows, 'coverage_J')} | {tv} | {tvu} | {pe} | "
                         f"{np.mean([r['direct_SE'] for r in rows]):.1e} | {ag} |")
        L.append("")
    # acceptance, both shot splits
    for sf in cfg["partA"]["short_fraction"]:
        acc = [r for r in A if r["scale"] == 0.3 and r["shots_total"] == 10 ** 6 and r["short_fraction"] == sf]
        if not acc:
            continue
        ok_r = all(r["r_err_max"] <= 0.005 for r in acc)
        ok_J = all(r["J_within_0p5"] == 1.0 for r in acc)
        ok_z = all(r["J_z_within_3"] == 1.0 for r in acc)
        ok_tv = all(max(h["TV"] for h in r["held"]) <= 0.005 for r in acc)
        tag = "equal split" if sf is None else f"{sf:.0%} short"
        L.append(f"**Acceptance (scale 0.3, 1e6 shots, {tag}):** max r error <= 0.005: {'yes' if ok_r else 'NO'} "
                 f"({max(r['r_err_max'] for r in acc):.4f}); all couplings within 0.5 Hz: {'yes' if ok_J else 'NO'} "
                 f"(max {max(r['J_err_max_hz'] for r in acc):.2f} Hz; edges with CRB se <= 0.5 Hz: "
                 f"{np.mean([r['J_informative'] for r in acc]):.2f}); all couplings within 3 CRB se: {'yes' if ok_z else 'NO'} "
                 f"({np.mean([r['J_z_within_3'] for r in acc]):.2f}); withheld TV <= 0.005: {'yes' if ok_tv else 'NO'} "
                 f"(max {max(max(h['TV'] for h in r['held']) for r in acc):.4f}).\n")
    # uncertainty calibration
    L.append("### Uncertainty: bootstrap against Cramer-Rao (scale 0.3, equal split)\n")
    L.append("| shots | median boot sd r | median CRB se r | median boot sd J (Hz) | median CRB se J (Hz) | Jacobian cond |")
    L.append("|---|---|---|---|---|---|")
    for total in cfg["partA"]["shots_total"]:
        rows = [r for r in A if r["scale"] == 0.3 and r["shots_total"] == total and r["short_fraction"] is None]
        if rows:
            L.append(f"| {total:.0e} | {np.median([np.median(r['r_boot_sd']) for r in rows]):.4f} | "
                     f"{np.median([np.median(r['r_crb_se']) for r in rows]):.4f} | "
                     f"{np.median([np.median(r['J_boot_sd']) for r in rows]):.3f} | "
                     f"{np.median([np.median(r['J_crb_se']) for r in rows]):.3f} | "
                     f"{np.median([r['jac_cond'] for r in rows]):.0f} |")
    L.append("")


def report_b(B, cfg, L):
    L.append("## Part B: n = 60 tree (exact two-replica tree sampler, local validation)\n")
    L.append("| shots | max r err | rms r err | max J err (Hz) | J within 0.5 Hz | J within 3 CRB se | edges with CRB se ≤ 0.5 Hz | chi2/pt | r cover | J cover | "
             "held t (ms) | pair err / true max | triple err / true max | pair cover | triple cover | block TV (fit) | block TV (uniform) | direct SE | fit s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in B:
        for h in r["held"]:
            L.append(f"| {r['shots_total']:.0e} | {_f(r['r_err_max'])} | {_f(r['r_err_rms'])} | {_f(r['J_err_max_hz'], 2)} | "
                     f"{_f(r['J_within_0p5'], 2)} | {_f(r['J_z_within_3'], 2)} | {_f(r['J_informative'], 2)} | {_f(r['chi2_per_point'], 2)} | {_f(r['coverage_r'], 2)} | {_f(r['coverage_J'], 2)} | "
                     f"{h['t_ms']:.0f} | {h['err_pair_max']:.1e} / {h['true_pair_max']:.1e} | "
                     f"{h['err_triple_max']:.1e} / {h['true_triple_max']:.1e} | {h['cover_pair']:.2f} | {h['cover_triple']:.2f} | "
                     f"{', '.join(f'{x:.4f}' for x in h['block_TV'])} | {', '.join(f'{x:.3f}' for x in h['block_TV_uniform'])} | "
                     f"{r['direct_SE']:.1e} | {r['seconds_fit']:.0f} |")
    L.append("")
    best = B[-1] if B else None
    if best:
        cov = min(h["cover_pair"] for h in best["held"])
        L.append(f"**Acceptance (n = 60, {best['shots_total']:.0e} shots):** withheld-time pair predictions inside the "
                 f"propagated interval on ≥ 95 % of edges: {'yes' if cov >= 0.95 else 'NO'} (min over durations {cov:.2f}); "
                 f"couplings within 0.5 Hz: {best['J_within_0p5']:.2f} of edges (max error {best['J_err_max_hz']:.2f} Hz; "
                 f"{best['J_informative']:.2f} of edges have CRB se ≤ 0.5 Hz; {best['J_z_within_3']:.2f} within 3 CRB se); "
                 f"max population error {best['r_err_max']:.4f}.\n")
        # rule 2 in numbers: coupling error against the polarisation of the better endpoint
        r_true = np.array(best["r_true"]); J_err = np.abs(np.array(best["J_hat"]) - np.array(best["J_true"]))
        edges = mol.tree_edges(r["n"] // 2)
        rmax = np.array([max(abs(r_true[a]), abs(r_true[b])) for a, b in edges])
        rmin = np.array([min(abs(r_true[a]), abs(r_true[b])) for a, b in edges])
        L.append("Coupling error by endpoint polarisation (rule 2): ")
        for lo, hi in ((0.0, 0.02), (0.02, 0.05), (0.05, 1.0)):
            sel = (rmin >= lo) & (rmin < hi)
            if sel.any():
                L.append(f"- weaker endpoint |r| in [{lo}, {hi}): {sel.sum()} edges, median |J error| "
                         f"{np.median(J_err[sel]):.2f} Hz, max {J_err[sel].max():.2f} Hz, median CRB se "
                         f"{np.median(np.array(best['J_crb_se'])[sel]):.2f} Hz, median |z| {np.median(np.array(best['J_z'])[sel]):.1f}")
        L.append("")


def write_report(cfg, A, B):
    L = [f"# E20 - Molecular bitstring learning: report\n",
         f"Generated {datetime.now(timezone.utc).isoformat()} from configs/e20.yaml (seed {cfg['seed']}). "
         f"Tree molecules (backbone + pendants), couplings J in {cfg['J_range_hz']} Hz, spin-echo sequence, "
         f"durations {cfg['times_ms']} ms, withheld {cfg['withheld_ms']} ms, coupling bound {cfg['g_max_hz']} Hz, "
         f"{cfg['bootstrap']} bootstrap refits. Shots are independent bitstrings (exact sampler at n = 12, "
         f"two-replica tree sampler at n = 60), reduced to singleton and edge-pair moments; the fit uses the "
         f"singleton trajectories only.\n"]
    if A:
        report_a(A, cfg, L)
    if B:
        report_b(B, cfg, L)
    L.append("## Figures\n")
    L.append("- `fig_e20_recovery.png`: recovered populations and couplings with 95 % bootstrap intervals (n = 12, scale 0.3, 1e6 shots, 50 % short).")
    L.append("- `fig_e20_shots.png`: withheld-duration TV, coupling error and pair-prediction error against the shot budget, per scale and split (n = 12).")
    L.append("- `fig_e20_tree60.png`: predicted against true pair parities at the withheld durations with intervals, and block TVs (n = 60).")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", os.path.relpath(os.path.join(OUT, "REPORT.md"), ROOT), flush=True)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _yerr(hat, lo, hi):
    hat, lo, hi = (np.array(v, float) for v in (hat, lo, hi))
    return [np.clip(hat - lo, 0, None), np.clip(hi - hat, 0, None)]


def figures(cfg, A, B):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if A:
        pick = [r for r in A if r["scale"] == 0.3 and r["shots_total"] == 10 ** 6 and r["short_fraction"] == 0.5]
        if pick:
            r = pick[0]
            fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
            n = r["n"]
            x = np.arange(n)
            ax[0].errorbar(x, r["r_hat"], yerr=_yerr(r["r_hat"], r["r_lo"], r["r_hi"]),
                           fmt="o", ms=4, capsize=2, label="fit, 95 % bootstrap")
            ax[0].plot(x, r["r_true"], "k_", ms=12, mew=1.5, label="truth")
            ax[0].set_xlabel("site"); ax[0].set_ylabel(r"polarisation $r_j$"); ax[0].legend(frameon=False)
            ax[0].set_title("(a) populations")
            E = len(r["J_true"]); xe = np.arange(E)
            ax[1].errorbar(xe, r["J_hat"], yerr=_yerr(r["J_hat"], r["J_lo"], r["J_hi"]),
                           fmt="s", ms=4, capsize=2, color="C1", label="fit, 95 % bootstrap")
            ax[1].plot(xe, r["J_true"], "k_", ms=12, mew=1.5, label="truth")
            ax[1].set_xlabel("edge"); ax[1].set_ylabel("coupling J (Hz)"); ax[1].legend(frameon=False)
            ax[1].set_title("(b) couplings")
            fig.suptitle(f"n = 12, scale 0.3, {r['shots_total']:.0e} shots, 50 % at the shortest duration", fontsize=10)
            fig.tight_layout()
            fig.savefig(os.path.join(OUT, "fig_e20_recovery.png"), dpi=150)
            plt.close(fig)

        fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
        for scale, col in zip(cfg["partA"]["scales"], ("C0", "C1", "C2")):
            for sf, ls in zip(cfg["partA"]["short_fraction"], ("-", "--")):
                xs, tv, je, pe, ds = [], [], [], [], []
                for total in cfg["partA"]["shots_total"]:
                    rows = [q for q in A if q["scale"] == scale and q["shots_total"] == total and q["short_fraction"] == sf]
                    if not rows:
                        continue
                    xs.append(total)
                    tv.append(np.mean([max(h["TV"] for h in q["held"]) for q in rows]))
                    je.append(np.mean([q["J_err_max_hz"] for q in rows]))
                    pe.append(np.mean([q["held"][0]["err_pair_max"] for q in rows]))
                    ds.append(np.mean([q["direct_SE"] for q in rows]))
                lab = f"scale {scale}, " + ("equal" if sf is None else "50 % short")
                ax[0].loglog(xs, tv, ls, marker="o", color=col, label=lab)
                ax[1].loglog(xs, je, ls, marker="o", color=col)
                ax[2].loglog(xs, pe, ls, marker="o", color=col)
                if sf is None:
                    ax[2].loglog(xs, ds, ":", color=col, alpha=0.7)
        ax[0].set_xlabel("total shots"); ax[0].set_ylabel("max withheld-duration TV (exact)"); ax[0].legend(frameon=False, fontsize=7)
        ax[1].set_xlabel("total shots"); ax[1].set_ylabel("max coupling error (Hz)"); ax[1].axhline(0.5, color="grey", lw=0.8)
        ax[2].set_xlabel("total shots"); ax[2].set_ylabel("max pair error at 18 ms (dotted: direct SE)")
        for a, t in zip(ax, ("(a)", "(b)", "(c)")):
            a.set_title(t, loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_e20_shots.png"), dpi=150)
        plt.close(fig)

    if B:
        r = B[-1]
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        n = r["n"]; E = len(r["J_true"])
        edges = mol.tree_edges(r["n"] // 2)
        for h, col in zip(r["held"], ("C0", "C1", "C2")):
            t = h["t_ms"] * 1e-3
            truth = mol.predict_edge_pairs(np.array(r["r_true"]), np.pi * np.array(r["J_true"]), [t], edges, n)[0]
            pred = mol.predict_edge_pairs(np.array(r["r_hat"]), np.pi * np.array(r["J_hat"]), [t], edges, n)[0]
            ax[0].plot(truth, pred, "o", ms=3, color=col, label=f"t = {h['t_ms']:.0f} ms")
        lim = ax[0].get_xlim()
        ax[0].plot(lim, lim, "k-", lw=0.8); ax[0].set_xlabel("true edge-pair parity"); ax[0].set_ylabel("predicted")
        ax[0].legend(frameon=False); ax[0].set_title("(a) withheld-duration pairs, n = 60")
        x = np.arange(E)
        ax[1].errorbar(x, r["J_hat"], yerr=_yerr(r["J_hat"], r["J_lo"], r["J_hi"]),
                       fmt="s", ms=3, capsize=1.5, color="C1", label="fit")
        ax[1].plot(x, r["J_true"], "k_", ms=8, mew=1.2, label="truth")
        ax[1].set_xlabel("edge"); ax[1].set_ylabel("J (Hz)"); ax[1].legend(frameon=False)
        ax[1].set_title(f"(b) couplings, {r['shots_total']:.0e} shots")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "fig_e20_tree60.png"), dpi=150)
        plt.close(fig)
    print("figures written", flush=True)


def main():
    args = sys.argv[1:]
    cfg_path = next((a for a in args if a.endswith(".yaml")), os.path.join(ROOT, "configs", "e20.yaml"))
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    part = args[args.index("--part") + 1] if "--part" in args else "AB"
    seed = int(cfg["seed"])
    if "--report-only" not in args:
        if "A" in part:
            jdump(part_a(cfg, np.random.default_rng(seed)), "e20_partA.json")
        if "B" in part:
            jdump(part_b(cfg, np.random.default_rng(seed + 1)), "e20_partB.json")
    A = jload("e20_partA.json") if os.path.exists(os.path.join(OUT, "e20_partA.json")) else None
    B = jload("e20_partB.json") if os.path.exists(os.path.join(OUT, "e20_partB.json")) else None
    write_report(cfg, A, B)
    figures(cfg, A, B)


if __name__ == "__main__":
    main()
