"""E7 - Untrained-correlation prediction and the error triangle.

E7a. Fit the spectrum from SINGLE-QUBIT moments only (diagonal inversion) on M training
records and predict held-out correlations that never entered the fit: all pairs,
connected triples, plaquettes (4-cycles) and random connected sets of size 6 and 8.
Compare with classical models fitted to the SAME records: independent bits (singles) and
pairwise maximum entropy (singles + all pairs).  Ground truth is the exact p_q*.

E7b. Error triangle on the Aer noisy simulator: training error TV(p_qhat, p_q*) (exact),
deployment error TV(device output, p_qhat) (empirical, with its sampling floor), and the
end-to-end error TV(device output, p_q*), for naive and noise-compensated deployment.

Run:  python experiments/e7_untrained_correlations.py [configs/e7.yaml]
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

from iqpgibbs import baselines, circuit, exact, graphs, learn, sampling  # noqa: E402
from iqpgibbs import moments as _moments  # noqa: E402
from iqpgibbs.conventions import subset_to_index  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_geometry(gc):
    if gc["kind"] == "square":
        return graphs.square(gc["w"], gc["L"])
    if gc["kind"] == "heavy_hex_sub":
        return graphs.heavy_hex_sub(gc["n"])
    raise ValueError(gc["kind"])


# ---------------------------------------------------------------------------
# held-out observable families
# ---------------------------------------------------------------------------
def random_connected_sets(spec, size, count, rng):
    adj = {v: set() for v in range(spec.n)}
    for i, j in spec.edges:
        adj[i].add(j)
        adj[j].add(i)
    out = set()
    tries = 0
    while len(out) < count and tries < 50 * count:
        tries += 1
        S = {int(rng.integers(spec.n))}
        while len(S) < size:
            frontier = sorted(set().union(*(adj[v] for v in S)) - S)
            if not frontier:
                break
            S.add(int(rng.choice(frontier)))
        if len(S) == size:
            out.add(tuple(sorted(S)))
    return sorted(out)


def observable_families(spec, cfg, rng):
    n = spec.n
    fams = {"pairs": [(i, j) for i in range(n) for j in range(i + 1, n)]}
    for k in cfg["connected_sizes"]:
        fams[f"connected_{k}"] = random_connected_sets(spec, k, cfg["n_connected_sets"], rng)
    plq = _moments._four_cycles(spec)
    if plq:
        fams["plaquettes"] = plq
    return fams


def moments_of(P, subsets):
    ph = exact.fwht(np.asarray(P, float))
    return np.array([ph[subset_to_index(S)] for S in subsets])


# ---------------------------------------------------------------------------
# E7a
# ---------------------------------------------------------------------------
def run_e7a_cell(geom, cfg):
    g = build_geometry(geom)
    spec = circuit.f_pi8(g)
    n = spec.n
    smp = sampling.ExactSampler(spec)
    c = learn.base_singletons(spec)
    rng = np.random.default_rng(cfg["seed0"] + zlib.crc32(geom["key"].encode()) % 10000)
    q_true = rng.uniform(*cfg["regime"], n)
    P_true = smp.distribution(q_true)
    fams = observable_families(spec, cfg, rng)
    true_m = {k: moments_of(P_true, S) for k, S in fams.items()}

    per_M = {}
    for M in cfg["M_values"]:
        r = np.random.default_rng(cfg["seed0"] + M)
        x = smp.sample(q_true, M, r)
        m1 = learn.empirical_singletons(x, n)
        q_hat, _ = learn.invert_diagonal(m1, c, rho_min=1e-6)
        P_emp = baselines.empirical_resample(x, n)
        m1e, m2e = exact.moments_from_P(P_emp, n)
        models = {
            "learned_singles_only": smp.distribution(q_hat),
            "independent_bits": baselines.independent_from_moments(m1e),
            "pairwise_maxent": baselines.pairwise_maxent(m1e, m2e, n),
            "fourier_l4_given_qhat": baselines.fourier_truncation(spec, q_hat, 4),
        }
        r_hoeff = learn.hoeffding_radius(M, n, cfg["delta"])
        row = {"M": M, "param_l1": float(np.sum(np.abs(q_hat - q_true))),
               "param_max": float(np.max(np.abs(q_hat - q_true))),
               "hoeffding_moment_radius": float(r_hoeff), "models": {}}
        for name, P in models.items():
            entry = {"exact_tv": float(exact.tv(P, P_true)), "families": {}}
            for fam, S in fams.items():
                pred = moments_of(P, S)
                err = np.abs(pred - true_m[fam])
                entry["families"][fam] = {
                    "n_sets": len(S),
                    "rms_err": float(np.sqrt(np.mean(err ** 2))),
                    "max_err": float(err.max()),
                    "frac_within_hoeffding": float(np.mean(err <= r_hoeff)),
                    "pred": pred.tolist() if fam != "pairs" else None,
                }
            row["models"][name] = entry
        per_M[str(M)] = row
    scatter = {}
    for fam in fams:
        scatter[fam] = {"true": true_m[fam].tolist(),
                        "rms_true": float(np.sqrt(np.mean(true_m[fam] ** 2)))}
    return {"geometry": geom["key"], "n": n, "spec_hash": spec.spec_hash,
            "c_min": float(np.min(np.abs(c))), "regime": cfg["regime"],
            "families": {k: len(v) for k, v in fams.items()},
            "per_M": per_M, "true_moments": scatter}


# ---------------------------------------------------------------------------
# E7b  (Aer triangle)
# ---------------------------------------------------------------------------
def run_e7b(cfg):
    try:
        from iqpgibbs.backends import AerBackend
        import qiskit_aer  # noqa: F401
    except Exception as e:  # pragma: no cover
        return {"skipped": f"Aer unavailable: {e}"}
    g = build_geometry(cfg["geometry"])
    spec = circuit.f_pi8(g)
    n = spec.n
    smp = sampling.ExactSampler(spec)
    c = learn.base_singletons(spec)
    rng = np.random.default_rng(cfg["seed"])
    q_true = rng.uniform(*cfg["regime"], n)
    P_true = smp.distribution(q_true)

    # Stage A: synthetic classical records -> learned spectrum (training error exact)
    x_train = smp.sample(q_true, cfg["M_train"], rng)
    q_hat, _ = learn.invert_diagonal(learn.empirical_singletons(x_train, n), c, rho_min=1e-6)
    P_hat = smp.distribution(q_hat)
    train_tv = float(exact.tv(P_hat, P_true))

    # empirical-TV sampling floor at M_dev shots (exact model resampled)
    floor = []
    for s in range(3):
        xs = smp.sample(q_hat, cfg["M_dev"], np.random.default_rng(cfg["seed"] + 100 + s), prepared=True)
        floor.append(exact.tv(baselines.empirical_resample(xs, n), P_hat))
    tv_floor = float(np.mean(floor))

    out = {"n": n, "spec_hash": spec.spec_hash, "q_true": q_true.tolist(), "q_hat": q_hat.tolist(),
           "training_tv": train_tv, "param_l1": float(np.sum(np.abs(q_hat - q_true))),
           "empirical_tv_floor_at_M_dev": tv_floor, "profiles": {}}
    for pname, prof in cfg["noise_profiles"].items():
        be = AerBackend(seed=cfg["seed"], **prof)
        # thermometry: bare run -> device spectrum
        x_bare = be.run(spec, cfg["M_dev"], inputs_y=None, rng=np.random.default_rng(cfg["seed"] + 1))
        q_dev, _ = learn.invert_diagonal(learn.empirical_singletons(x_bare, n), c, rho_min=1e-6)
        res = {"q_dev_mean": float(np.mean(q_dev)), "q_dev_max": float(np.max(q_dev))}
        # naive deployment: y ~ Bern(q_hat), ignore device noise
        y_naive = (np.random.default_rng(cfg["seed"] + 2).random((cfg["M_dev"], n)) < q_hat).astype(np.int64)
        x_naive = be.run(spec, cfg["M_dev"], inputs_y=y_naive, rng=np.random.default_rng(cfg["seed"] + 3))
        P_naive = baselines.empirical_resample(x_naive, n)
        # compensated deployment: r = (q_hat - q_dev)/(1 - 2 q_dev), feasible iff q_hat >= q_dev
        feasible = bool(np.all(q_hat >= q_dev))
        r_add = np.clip((q_hat - q_dev) / (1 - 2 * q_dev), 0, 0.5)
        y_comp = (np.random.default_rng(cfg["seed"] + 4).random((cfg["M_dev"], n)) < r_add).astype(np.int64)
        x_comp = be.run(spec, cfg["M_dev"], inputs_y=y_comp, rng=np.random.default_rng(cfg["seed"] + 5))
        P_comp = baselines.empirical_resample(x_comp, n)
        for tag, P in (("naive", P_naive), ("compensated", P_comp)):
            m1 = exact.moments_from_P(P, n)[0]
            m1_hat = exact.moments_from_P(P_hat, n)[0]
            res[tag] = {
                "deployment_tv_vs_learned": float(exact.tv(P, P_hat)),
                "end_to_end_tv_vs_target": float(exact.tv(P, P_true)),
                "singleton_max_dev_vs_learned": float(np.max(np.abs(m1 - m1_hat))),
                "triangle_holds": bool(exact.tv(P, P_true) <= train_tv + exact.tv(P, P_hat) + 1e-12),
            }
        res["compensation_feasible"] = feasible
        res["added_flip_mean"] = float(np.mean(r_add))
        out["profiles"][pname] = res
    return out


# ---------------------------------------------------------------------------
def write_report(cells, e7b, cfg, path, figs):
    L = []
    A = L.append
    A("# E7 - Untrained-correlation prediction and error triangle")
    A("")
    A(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    A("")
    A("Scope: experiment E7. The spectrum is fitted from "
      "single-qubit moments only; every correlation below is a prediction the fit never saw. "
      "Classical competitors are fitted to the same records (independent bits: singles; pairwise "
      "MaxEnt: singles + all pairs). Ground truth is the exact p_q*.")
    A("")
    M = str(max(cfg["e7a"]["M_values"]))
    # headline
    ok_pred = all(
        c["per_M"][M]["models"]["learned_singles_only"]["families"][f]["frac_within_hoeffding"] >= 0.9
        for c in cells for f in c["families"] if f != "pairs")
    beats = all(
        c["per_M"][M]["models"]["learned_singles_only"]["families"][f]["rms_err"]
        < c["per_M"][M]["models"]["pairwise_maxent"]["families"][f]["rms_err"]
        for c in cells for f in c["families"] if f.startswith("connected") or f == "plaquettes")
    A("## E7a findings")
    A("")
    A(f"- Held-out |S|>=3 moments predicted within the Hoeffding radius in >=90% of sets, all cells: **{'yes' if ok_pred else 'NO'}**.")
    A(f"- Learned model beats pairwise MaxEnt on every held-out family of order >=3: **{'yes' if beats else 'NO'}**.")
    A("")
    if figs:
        A("## Figures")
        A("")
        for t, rel in figs:
            A(f"### {t}")
            A("")
            A(f"![{t}]({rel})")
            A("")
    for cell in cells:
        A(f"## E7a: {cell['geometry']} (n={cell['n']}, c_min={cell['c_min']:.4f}, q* in {cell['regime']})")
        A("")
        A("Observable families: " + ", ".join(f"{k} ({v})" for k, v in cell["families"].items()) + ".")
        A("")
        for Mk, row in cell["per_M"].items():
            A(f"### M = {int(Mk):g} training records  (param L1 = {row['param_l1']:.4f}, max = {row['param_max']:.4f}, Hoeffding moment radius = {row['hoeffding_moment_radius']:.4f})")
            A("")
            A("| model | exact TV to p_q* | " + " | ".join(f"{f}: RMS err / max err / frac in CI" for f in cell["families"]) + " |")
            A("|---|---|" + "---|" * len(cell["families"]))
            for mdl, e in row["models"].items():
                cells_txt = " | ".join(f"{e['families'][f]['rms_err']:.4f} / {e['families'][f]['max_err']:.4f} / {e['families'][f]['frac_within_hoeffding']:.2f}" for f in cell["families"])
                A(f"| {mdl} | {e['exact_tv']:.4f} | {cells_txt} |")
            A("")
            A("RMS of the true moments per family: " + ", ".join(f"{f}: {cell['true_moments'][f]['rms_true']:.4f}" for f in cell["families"]) + ".")
            A("")
    if e7b:
        A("## E7b: error triangle on Aer")
        A("")
        if "skipped" in e7b:
            A(f"_Skipped: {e7b['skipped']}_")
        else:
            A(f"- n = {e7b['n']}, training records {cfg['e7b']['M_train']:g} (synthetic, exact sampler), device shots {cfg['e7b']['M_dev']:g} per run.")
            A(f"- Training error (exact): TV(p_q̂, p_q*) = {e7b['training_tv']:.4f}; parameter L1 = {e7b['param_l1']:.4f}.")
            A(f"- Empirical-TV sampling floor at {cfg['e7b']['M_dev']:g} shots: {e7b['empirical_tv_floor_at_M_dev']:.4f} (an exact model resampled; device TVs below cannot resolve finer than this).")
            A("")
            A("| profile | deployment | q_dev mean | deployment TV(device, p_q̂) | end-to-end TV(device, p_q*) | singleton max dev vs p_q̂ | triangle holds |")
            A("|---|---|---|---|---|---|---|")
            for pname, res in e7b["profiles"].items():
                for tag in ("naive", "compensated"):
                    r = res[tag]
                    A(f"| {pname} | {tag}{'' if res['compensation_feasible'] or tag == 'naive' else ' (clipped)'} | {res['q_dev_mean']:.4f} | {r['deployment_tv_vs_learned']:.4f} | {r['end_to_end_tv_vs_target']:.4f} | {r['singleton_max_dev_vs_learned']:.4f} | {r['triangle_holds']} |")
            A("")
            A("Naive deployment feeds y ~ Bern(q̂) to the noisy device and ignores its own X-type noise; compensated deployment first reads the device spectrum q_dev (thermometry) and adds only r = (q̂ − q_dev)/(1 − 2 q_dev).")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    return ok_pred and beats


def main(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_root = os.path.join(ROOT, "results", "e7")
    os.makedirs(out_root, exist_ok=True)
    cells = []
    for geom in cfg["e7a"]["geometries"]:
        print(f"[e7a] {geom['key']} ...", flush=True)
        cell = run_e7a_cell(geom, cfg["e7a"])
        cells.append(cell)
        with open(os.path.join(out_root, f"e7a_{geom['key']}.json"), "w", encoding="utf-8") as f:
            json.dump(cell, f, indent=1)
    print("[e7b] Aer triangle ...", flush=True)
    e7b = run_e7b(cfg["e7b"])
    with open(os.path.join(out_root, "e7b_triangle.json"), "w", encoding="utf-8") as f:
        json.dump(e7b, f, indent=1)
    figs = []
    ok = write_report(cells, e7b, cfg, os.path.join(out_root, "REPORT.md"), figs)
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
        json.dump({"generated": datetime.now(timezone.utc).isoformat(), "config": cfg,
                   "numpy": np.__version__}, f, indent=2)
    print(f"[e7] wrote results/e7/REPORT.md; headline {'MET' if ok else 'NOT MET'}")
    return 0


if __name__ == "__main__":
    cfgp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs", "e7.yaml")
    raise SystemExit(main(cfgp))
