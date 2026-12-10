"""E12 - Hardware dry run on a fake IBM backend.

Exercises the IBMBackend / SamplerV2 path end to end with a calibration-derived noise model
and the real device coupling map, so that a QPU session only changes the ``sampler`` object.

Run:  python experiments/e12_hardware_dryrun.py [configs/e12.yaml]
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

from iqpgibbs import baselines, circuit, diagnostics, exact, learn, sampling  # noqa: E402
from iqpgibbs.backends.ibm_backend import IBMBackend  # noqa: E402
from iqpgibbs.backends.qiskit_common import physical_subgraph  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(config_path):
    with open(config_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    out_root = os.path.join(ROOT, "results", "e12")
    os.makedirs(out_root, exist_ok=True)
    import qiskit_ibm_runtime.fake_provider as fp
    fake = getattr(fp, cfg["fake_backend"])()
    edges = fake.coupling_map.get_edges()

    # 0. patch selection by thermometry: read a larger candidate region, exclude bad qubits
    selection = None
    excl = []
    if cfg.get("n_candidate", 0) > cfg["n"]:
        phys_c, g_c = physical_subgraph(edges, cfg["n_candidate"], seed_qubit=cfg["seed_qubit"], max_degree=3)
        spec_c = circuit.f_pi8(g_c)
        be_c = IBMBackend.dry_run(fake, physical_qubits=phys_c, max_distinct_circuits=1,
                                  optimization_level=cfg["optimization_level"], seed=cfg["seed"])
        x_c = be_c.run(spec_c, cfg.get("shots_candidate", cfg["shots"]), inputs_y=None, rng=np.random.default_rng(cfg["seed"] + 99))
        q_c, _ = learn.invert_diagonal(learn.empirical_singletons(x_c, spec_c.n), learn.base_singletons(spec_c), rho_min=1e-6)
        excl = [phys_c[i] for i in range(spec_c.n) if q_c[i] > cfg["q_dev_exclude"]]
        selection = {"candidate_physical": phys_c, "candidate_q_dev": q_c.tolist(), "excluded": excl,
                     "threshold": cfg["q_dev_exclude"]}
        print(f"[e12] candidate region {spec_c.n} qubits: q_dev max {q_c.max():.3f}; excluding {excl}", flush=True)
        # seed the patch at the best candidate qubit
        good = [phys_c[i] for i in np.argsort(q_c) if phys_c[i] not in excl]
        seed_q = good[0]
    else:
        seed_q = cfg["seed_qubit"]
    phys, g = physical_subgraph(edges, cfg["n"], seed_qubit=seed_q, max_degree=3, exclude=excl)
    spec = circuit.f_pi8(g)
    n = spec.n
    c = learn.base_singletons(spec)
    smp = sampling.ExactSampler(spec)
    be = IBMBackend.dry_run(fake, physical_qubits=phys, max_distinct_circuits=cfg["max_distinct_circuits"],
                            optimization_level=cfg["optimization_level"], seed=cfg["seed"])
    res = {"backend": cfg["fake_backend"], "device_qubits": fake.num_qubits, "physical": phys,
           "edges": [list(e) for e in spec.edges], "n": n, "c_min": float(np.min(np.abs(c))),
           "compiled": be.compiled_resources(spec), "selection": selection}
    print(f"[e12] patch {phys} edges={len(spec.edges)} compiled={res['compiled']}", flush=True)
    rng = np.random.default_rng(cfg["seed"])
    S = cfg["shots"]

    # 3. thermometry
    t0 = time.time()
    x_bare = be.run(spec, S, inputs_y=None, rng=np.random.default_rng(cfg["seed"] + 1))
    t_bare = time.time() - t0
    q_dev, _ = learn.invert_diagonal(learn.empirical_singletons(x_bare, n), c, rho_min=1e-6)
    d2 = diagnostics.singles_vs_pairs(spec, x_bare)
    P_emp_bare = baselines.empirical_resample(x_bare, n)
    res["thermometry"] = {"q_dev": q_dev.tolist(), "q_dev_mean": float(np.mean(q_dev)), "q_dev_max": float(np.max(q_dev)),
                          "d2_max": d2["d2_max"], "q_singles_vs_pairs_max": d2["q_singles_vs_pairs_max"],
                          "tv_bare_vs_ideal_p0": float(exact.tv(P_emp_bare, smp.base_distribution())),
                          "seconds": t_bare, "split": be.last_split}
    print(f"[e12] thermometry: q_dev mean {np.mean(q_dev):.4f} max {np.max(q_dev):.4f} D2 {d2['d2_max']:.4f} ({t_bare:.0f}s)", flush=True)

    # 4. stage A: synthetic training
    q_true = rng.uniform(*cfg["regime"], n)
    x_train = smp.sample(q_true, cfg["M_train"], rng)
    q_hat, _ = learn.invert_diagonal(learn.empirical_singletons(x_train, n), c, rho_min=1e-6)
    P_true = smp.distribution(q_true); P_hat = smp.distribution(q_hat)
    floor = float(np.mean([exact.tv(baselines.empirical_resample(smp.sample(q_hat, S, np.random.default_rng(cfg["seed"] + 50 + s), prepared=True), n), P_hat) for s in range(3)]))
    res["stageA"] = {"q_true": q_true.tolist(), "q_hat": q_hat.tolist(), "training_tv": float(exact.tv(P_hat, P_true)),
                     "param_l1": float(np.sum(np.abs(q_hat - q_true))), "empirical_tv_floor": floor}

    # 5. stage B: naive and compensated deployment
    def deploy(r_add, tag, seed):
        y = (np.random.default_rng(seed).random((S, n)) < r_add).astype(np.int64)
        t0 = time.time()
        x = be.run(spec, S, inputs_y=y, rng=np.random.default_rng(seed + 1))
        P = baselines.empirical_resample(x, n)
        m1 = exact.moments_from_P(P, n)[0]; m1h = exact.moments_from_P(P_hat, n)[0]
        out = {"deployment_tv_vs_learned": float(exact.tv(P, P_hat)), "end_to_end_tv_vs_target": float(exact.tv(P, P_true)),
               "singleton_max_dev_vs_learned": float(np.max(np.abs(m1 - m1h))), "added_flip_mean": float(np.mean(r_add)),
               "seconds": time.time() - t0, "split": be.last_split}
        print(f"[e12] {tag}: deploy TV {out['deployment_tv_vs_learned']:.4f}, e2e {out['end_to_end_tv_vs_target']:.4f} ({out['seconds']:.0f}s)", flush=True)
        return out, x
    naive, _ = deploy(q_hat, "naive", cfg["seed"] + 10)
    feasible = bool(np.all(q_hat >= q_dev))
    r_add = np.clip((q_hat - q_dev) / (1 - 2 * q_dev), 0, 0.5)
    comp, x_comp = deploy(r_add, "compensated", cfg["seed"] + 20)
    res["stageB"] = {"naive": naive, "compensated": comp, "compensation_feasible": feasible}

    # 6. direct preparation vs base-run XOR on the same device
    y = (np.random.default_rng(cfg["seed"] + 30).random((S, n)) < r_add).astype(np.int64)
    z = be.run(spec, S, inputs_y=None, rng=np.random.default_rng(cfg["seed"] + 31))
    x_xor = z ^ (y * (1 << np.arange(n))).sum(axis=1)
    m_direct = learn.empirical_singletons(x_comp, n); m_xor = learn.empirical_singletons(x_xor, n)
    s_d = sampling.unpack_signs(x_comp, n); s_x = sampling.unpack_signs(x_xor, n)
    pair_dev = max(abs(float((s_d[:, a] * s_d[:, b]).mean() - (s_x[:, a] * s_x[:, b]).mean())) for a, b in spec.edges)
    five_sigma = 5 * np.sqrt(2.0 / S)
    res["identity"] = {"singleton_max_dev": float(np.max(np.abs(m_direct - m_xor))), "pair_max_dev": float(pair_dev),
                       "five_sigma": float(five_sigma), "agree": bool(max(np.max(np.abs(m_direct - m_xor)), pair_dev) < five_sigma)}

    # 7. drift: repeat the bare run
    x_bare2 = be.run(spec, S, inputs_y=None, rng=np.random.default_rng(cfg["seed"] + 40))
    q_dev2, _ = learn.invert_diagonal(learn.empirical_singletons(x_bare2, n), c, rho_min=1e-6)
    res["drift"] = {"q_dev_repeat_max_abs_diff": float(np.max(np.abs(q_dev2 - q_dev))),
                    "ci_half_width_max": float(np.max(learn.diagonal_ci(S, n, 0.1, c)[0]))}

    with open(os.path.join(out_root, "dryrun.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    write_report(res, cfg, os.path.join(out_root, "REPORT.md"))
    with open(os.path.join(out_root, "meta.json"), "w", encoding="utf-8") as f:
        import qiskit, qiskit_aer, qiskit_ibm_runtime
        json.dump({"generated": datetime.now(timezone.utc).isoformat(), "config": cfg, "numpy": np.__version__,
                   "qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__,
                   "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__}, f, indent=2)
    print("[e12] wrote results/e12/REPORT.md")
    return 0


def write_report(res, cfg, path):
    L = []
    A = L.append
    A("# E12 - Hardware dry run on a fake IBM backend")
    A("")
    A(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    A("")
    A(f"Scope: Training and deployment on `{res['backend']}` ({res['device_qubits']} qubits, calibration-derived Aer noise model) "
      f"through `IBMBackend` + SamplerV2, the code path a QPU session uses. Patch: {res['n']} device qubits {res['physical']}, "
      f"{len(res['edges'])} native edges (no routing), c_min = {res['c_min']:.4f}. Compiled base circuit: "
      f"{res['compiled']['two_qubit_gates']} two-qubit gates, depth {res['compiled']['depth']} (ops {res['compiled']['ops']}).")
    A("")
    if res.get("selection"):
        sl = res["selection"]
        A("## Patch selection by thermometry")
        A("")
        A(f"- Candidate region of {len(sl['candidate_physical'])} device qubits read with one bare run; per-qubit q_dev max "
          f"{max(sl['candidate_q_dev']):.3f}; qubits with q_dev > {sl['threshold']} excluded: {sl['excluded']}. "
          f"The {res['n']}-qubit patch is then grown from the best remaining qubit.")
        A("")
    t = res["thermometry"]
    A("## Thermometry (bare run)")
    A("")
    A(f"- q_dev mean {t['q_dev_mean']:.4f}, max {t['q_dev_max']:.4f}; D2 max {t['d2_max']:.4f}; |q_singles - q_pairs| max {t['q_singles_vs_pairs_max']:.4f}; "
      f"TV(bare, ideal p_0) = {t['tv_bare_vs_ideal_p0']:.4f}; {t['seconds']:.0f} s for {cfg['shots']:g} shots.")
    A("")
    a = res["stageA"]
    A("## Stage A: classical training on synthetic records")
    A("")
    A(f"- Training error (exact) TV(p_q̂, p_q*) = {a['training_tv']:.4f}; parameter L1 = {a['param_l1']:.4f}; empirical-TV floor at {cfg['shots']:g} shots = {a['empirical_tv_floor']:.4f}.")
    A("")
    A("## Stage B: deployment and the error triangle")
    A("")
    A("| deployment | added flip mean | TV(device, p_q̂) | TV(device, p_q*) | singles max dev | circuit / post-processed shots |")
    A("|---|---|---|---|---|---|")
    for tag in ("naive", "compensated"):
        r = res["stageB"][tag]
        A(f"| {tag} | {r['added_flip_mean']:.4f} | {r['deployment_tv_vs_learned']:.4f} | {r['end_to_end_tv_vs_target']:.4f} | {r['singleton_max_dev_vs_learned']:.4f} | {r['split']} |")
    A("")
    A(f"Compensation feasible (q̂ ≥ q_dev componentwise): {res['stageB']['compensation_feasible']}.")
    A("")
    i = res["identity"]
    A("## Direct preparation versus base-run XOR")
    A("")
    A(f"- singleton max dev {i['singleton_max_dev']:.4f}, edge-pair max dev {i['pair_max_dev']:.4f}, 5σ = {i['five_sigma']:.4f}: agree = {i['agree']}.")
    A("")
    d = res["drift"]
    A("## Drift (repeated bare run)")
    A("")
    A(f"- max |q_dev(repeat) − q_dev| = {d['q_dev_repeat_max_abs_diff']:.4f} against a CI half-width of {d['ci_half_width_max']:.4f}.")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    cfgp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "configs", "e12.yaml")
    raise SystemExit(main(cfgp))
