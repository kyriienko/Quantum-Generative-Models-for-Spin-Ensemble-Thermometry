"""E25 - small noisy rehearsal of the hardware protocol.

Runs the device experiments H0-H5 end to end on a calibration-derived noise model of a
Heron-class processor, at sizes where the existing exact code gives a reference:

  H0  identity reference (theta = 0): direct preparation-and-readout flip rates
  H1  bare runs at several angles: thermometry, gate contribution, D2 against its floor
  H2  a spectrum encoded with physical inputs (parameter sweep), compensated, learned back
  H3  held-out parities of size 2-6 on a fresh run, predicted with local coefficients
  H4  likelihood score: exact held-out NLL of the device samples under several models
  H5  closed-form circuit learning: graph, angles and occupations from pair ratios

No processor is contacted.  Usage (from the project root):
    python experiments/e25_rehearsal.py [--smoke] [--n 16] [--parts H0,H1,H2,H3,H4,H5]
Outputs: results/e25/e25_<backend>_n<n>.json, samples_<backend>_n<n>.npz, REPORT_n<n>.md
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from iqpgibbs import circuit, diagnostics, exact, learn, sampling  # noqa: E402
from iqpgibbs import moments as _moments  # noqa: E402
from iqpgibbs.backends.ibm_backend import IBMBackend  # noqa: E402
from iqpgibbs.backends.qiskit_common import physical_subgraph  # noqa: E402

OUT = os.path.join(ROOT, "results", "e25")
ANGLES = {"pi/16": np.pi / 16, "pi/12": np.pi / 12, "pi/8": np.pi / 8}
DELTA = 0.05
N_FLOOR = 50     # resamples for the sampling floor of D2


def _default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    raise TypeError(type(o))


def random_connected_sets(edges, n, size, count, rng):
    adj = {i: set() for i in range(n)}
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    out, seen, tries = [], set(), 0
    while len(out) < count and tries < 200 * count:
        tries += 1
        S = {int(rng.integers(n))}
        while len(S) < size:
            nb = sorted(set().union(*(adj[v] for v in S)) - S)
            if not nb:
                break
            S.add(int(rng.choice(nb)))
        key = tuple(sorted(S))
        if len(key) == size and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def subset_means(samples, n, subsets):
    s = sampling.unpack_signs(samples, n)
    return np.array([np.prod(s[:, list(S)], axis=1).mean() for S in subsets])


def nll(P, x):
    return float(-np.mean(np.log(np.maximum(P[x], 1e-300))))


def entropy(P):
    p = P[P > 0]
    return float(-(p * np.log(p)).sum())


def product_distribution(q):
    P = np.array([1.0])
    for qj in q:  # bit j of the index is qubit j
        P = np.concatenate([P * (1 - qj), P * qj])
    return P


class Device:
    """Noise-model device on a fixed physical patch, with a sample cache on disk."""

    def __init__(self, fake, phys, cfg, seed, cache_path):
        self.be = IBMBackend.dry_run(fake, physical_qubits=phys, max_distinct_circuits=1,
                                     optimization_level=cfg["optimization_level"], seed=seed,
                                     backend_options=cfg.get("backend_options"))
        self.seed = seed
        self.path = cache_path
        self.cache = {}
        if os.path.exists(cache_path):
            with np.load(cache_path) as z:
                self.cache = {k: z[k] for k in z.files}
        self.seconds, self.shots = 0.0, 0

    def _save(self):
        np.savez_compressed(self.path, **self.cache)

    def bare(self, spec, shots, key, seed_off):
        if key not in self.cache:
            t0 = time.time()
            self.cache[key] = self.be.run(spec, int(shots), None, rng=np.random.default_rng(self.seed + seed_off))
            self.seconds += time.time() - t0
            self.shots += int(shots)
            self._save()
        return self.cache[key]

    def physical(self, spec, y_rows, shots_per_input, key):
        """Physical inputs as a parameter sweep; returns flat samples."""
        if key not in self.cache:
            t0 = time.time()
            self.cache[key] = self.be.run_parameterized(spec, y_rows, shots_per_input).reshape(-1)
            self.seconds += time.time() - t0
            self.shots += int(len(y_rows) * shots_per_input)
            self._save()
        return self.cache[key]


def run_size(n, cfg, parts, smoke):
    import qiskit_ibm_runtime.fake_provider as fp
    name = cfg["backend"]
    fake = getattr(fp, name)()
    dev_edges = fake.coupling_map.get_edges()
    seed = int(cfg["seed"]) + n
    S = 2000 if smoke else int(cfg["shots"][n] if isinstance(cfg["shots"], dict) else cfg["shots"])
    spi = int(cfg["shots_per_input"])
    K = max(S // spi, 1)
    tag = f"{name}_n{n}" + ("_smoke" if smoke else "")
    res = {"backend": name, "device_qubits": fake.num_qubits, "n": n, "shots": S, "shots_per_input": spi,
           "smoke": smoke, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    rng = np.random.default_rng(seed)

    # ---------------- patch shortlist from the published calibration data -------------------
    # (A joint simulation of a larger candidate region is too slow.  On a device, one bare run
    #  of all qubits does this job; H0 and H1 below then verify the chosen patch.)
    tgt = fake.target
    ro = {q: (tgt["measure"][(q,)].error or 0.0) for q in range(fake.num_qubits)}
    excl = {q for q, e in ro.items() if e > cfg["readout_error_exclude"]}
    for (a, b), prop in tgt["cz"].items():
        if prop is not None and prop.error is not None and prop.error > cfg["cz_error_exclude"]:
            excl.add(a if ro[a] >= ro[b] else b)   # drop the worse endpoint of a bad coupler
    excl = sorted(excl)
    phys = None
    for seed_q in sorted((q for q in range(fake.num_qubits) if q not in excl),
                         key=lambda q: abs(q - cfg["seed_qubit"])):
        try:   # the good qubits may split into islands; take the first seed that grows a patch
            phys, g = physical_subgraph(dev_edges, n, seed_qubit=seed_q, max_degree=3, exclude=excl)
            break
        except ValueError:
            continue
    if phys is None:
        raise RuntimeError(f"no connected {n}-qubit patch after excluding {len(excl)} qubits")
    dev = Device(fake, phys, cfg, seed, os.path.join(OUT, f"samples_{tag}.npz"))
    spec8 = circuit.from_graph(g, np.pi / 8, 0.0)
    res["patch"] = {"physical": phys, "edges": [list(e) for e in g.edges], "is_tree": len(g.edges) == n - 1,
                    "excluded": excl, "readout_error_reported": [ro[q] for q in phys],
                    "compiled_pi8": dev.be.compiled_resources(spec8)}
    print(f"[e25:{tag}] patch {phys} |E|={len(g.edges)} compiled {res['patch']['compiled_pi8']}", flush=True)

    def spec_at(theta):
        return circuit.from_graph(g, theta, 0.0)

    # ---------------- H0: identity reference ------------------------------------------------
    x0 = dev.bare(spec_at(0.0), S, "H0", 10)
    q_spam = 0.5 * (1 - learn.empirical_singletons(x0, n))
    res["H0"] = {"q_spam": q_spam, "mean": float(q_spam.mean()), "max": float(q_spam.max()),
                 "se": float(0.5 / np.sqrt(S))}
    print(f"[e25:{tag}] H0 flip rate mean {q_spam.mean():.4f} max {q_spam.max():.4f}", flush=True)

    # ---------------- H1: bare runs, thermometry, D2 ----------------------------------------
    therm = {}
    for k, (aname, theta) in enumerate(ANGLES.items()):
        sp = spec_at(theta)
        x = dev.bare(sp, S, f"H1_{aname.replace('/', '')}", 20 + k)
        c = learn.base_singletons(sp)
        q_dev, rho_dev = learn.invert_diagonal(learn.empirical_singletons(x, n), c)
        d2 = diagnostics.singles_vs_pairs(sp, x)["d2_max"]
        # sampling floor of D2: the same statistic on exact flip-model samples
        smp = sampling.ExactSampler(sp)
        floors = [diagnostics.singles_vs_pairs(sp, smp.sample(np.clip(q_dev, 0, 0.5), S, rng))["d2_max"]
                  for _ in range(5)]
        # more resamples on a separate stream, so that the main stream (and with it the cached
        # physical-input runs) is unchanged
        rfl = np.random.default_rng(seed + 900 + k)
        floors += [diagnostics.singles_vs_pairs(sp, smp.sample(np.clip(q_dev, 0, 0.5), S, rfl))["d2_max"]
                   for _ in range(N_FLOOR - 5)]
        therm[aname] = {"theta": theta, "c_min": float(np.min(np.abs(c))), "q_dev": q_dev, "rho_dev": rho_dev,
                        "q_dev_mean": float(q_dev.mean()), "q_dev_max": float(q_dev.max()),
                        "gate_contribution_mean": float((q_dev - q_spam).mean()),
                        "half_width_max": float(np.max(learn.diagonal_ci(S, n, DELTA, c)[0])),
                        "d2_max": float(d2), "d2_floor_mean": float(np.mean(floors)),
                        "d2_floor_max": float(np.max(floors)), "d2_floor_n": len(floors),
                        "d2_floor_q95": float(np.quantile(floors, 0.95)),
                        "d2_floor_exceed_frac": float(np.mean(np.array(floors) >= d2))}
        print(f"[e25:{tag}] H1 {aname}: q_dev mean {q_dev.mean():.4f} max {q_dev.max():.4f} "
              f"(gate part {therm[aname]['gate_contribution_mean']:+.4f}) D2 {d2:.4f} floor q95 {np.quantile(floors, 0.95):.4f} "
              f"(exceeded by {np.mean(np.array(floors) >= d2):.2f} of {len(floors)})",
              flush=True)
    res["H1"] = therm

    # ---------------- H2-H4: encode with physical inputs, learn back, test ------------------
    if parts & {"H2", "H3", "H4"}:
        H2, H3, H4 = {}, {}, {}
        fams = {"pairs": [(a, b) for a in range(n) for b in range(a + 1, n)]}
        for size in (3, 4, 6):
            fams[f"connected_{size}"] = random_connected_sets(g.edges, n, size, 40, rng)
        for k, aname in enumerate(cfg["angles_H2"]):
            theta = ANGLES[aname]
            sp = spec_at(theta)
            c = learn.base_singletons(sp)
            q_dev = np.array(therm[aname]["q_dev"])
            q_star = rng.uniform(min(float(q_dev.max()) + 0.02, 0.14), cfg["q_star_max"], n)
            r_add = np.clip((q_star - q_dev) / (1 - 2 * q_dev), 0, 0.5)   # compensation
            key = f"H2_{aname.replace('/', '')}"
            runs, ys = {}, {}
            for t, off in (("train", 0), ("fresh", 1)):
                ys[t] = (np.random.default_rng(seed + 100 + 10 * k + off).random((K, n)) < r_add).astype(int)
                runs[t] = dev.physical(sp, ys[t], spi, f"{key}_{t}")
            x_tr, x_fr = runs["train"], runs["fresh"]
            # The thermal input is realised by K prepared strings.  Their empirical averages are
            # known, so the analysis refers to the realised input, not to its nominal law.
            e1_tr = (1 - 2 * ys["train"]).mean(axis=0)
            sy_fr = 1 - 2 * ys["fresh"]
            M = len(x_tr)
            m1 = learn.empirical_singletons(x_tr, n)
            q_hat, rho_hat = learn.invert_diagonal(m1, c)
            hw = learn.diagonal_ci(M, n, DELTA, c)[0]
            rho_part = rho_hat / e1_tr                       # learned device part
            q_real = 0.5 * (1 - np.array(therm[aname]["rho_dev"]) * e1_tr)   # realised target
            smp = sampling.ExactSampler(sp)
            P_hat = smp.distribution(np.clip(q_hat, 0, 0.5))
            P_star = smp.distribution(q_star)
            H2[aname] = {"q_star": q_star, "q_hat": q_hat, "r_add": r_add, "M": M,
                         "q_star_realised": q_real, "input_strings": K,
                         "max_abs_err_vs_realised": float(np.max(np.abs(q_hat - q_real))),
                         "all_within_interval_realised": bool(np.all(np.abs(q_hat - q_real) <= np.sqrt(2) * hw)),
                         "max_abs_err": float(np.max(np.abs(q_hat - q_star))),
                         "rms_err": float(np.sqrt(np.mean((q_hat - q_star) ** 2))),
                         "half_width_max": float(np.max(hw)),
                         "all_within_interval": bool(np.all(np.abs(q_hat - q_star) <= hw)),
                         "tv_learned_vs_target": float(0.5 * np.abs(P_hat - P_star).sum()),
                         "certificate": float(np.abs(q_hat - q_star).sum())}
            print(f"[e25:{tag}] H2 {aname}: max |q_hat-q*| {H2[aname]['max_abs_err']:.4f}, "
                  f"vs realised {H2[aname]['max_abs_err_vs_realised']:.4f} "
                  f"(half-width {np.max(hw):.4f}) TV {H2[aname]['tv_learned_vs_target']:.4f}", flush=True)

            # H3: held-out parities on the fresh run
            rho_star = 1 - 2 * q_star
            m1_tr = m1
            fam_out = {}
            # Residual of each training string: shot-averaged signs minus their expectation given
            # the prepared string.  Its spread gives the uncertainty of the learned prediction.
            s_tr = sampling.unpack_signs(x_tr, n).reshape(K, spi, n).mean(axis=1)
            u_tr = s_tr / m1 - (1 - 2 * ys["train"]) / e1_tr
            for fname, subsets in fams.items():
                meas = subset_means(x_fr, n, subsets)
                cS = np.array([_moments.cut_term_moment(sp, S_) for S_ in subsets])
                eS = np.array([np.prod(sy_fr[:, list(S_)], axis=1).mean() for S_ in subsets])
                pred = {"learned": cS * eS * np.array([np.prod(rho_part[list(S_)]) for S_ in subsets]),
                        "learned_product": cS * np.array([np.prod(rho_hat[list(S_)]) for S_ in subsets]),
                        "target": cS * np.array([np.prod(rho_star[list(S_)]) for S_ in subsets]),
                        "independent": np.array([np.prod(m1_tr[list(S_)]) for S_ in subsets])}
                se = np.sqrt(np.maximum(1 - meas ** 2, 1e-12) / len(x_fr))
                fam_out[fname] = {"count": len(subsets), "rms_size": float(np.sqrt(np.mean(meas ** 2))),
                                  "direct_se": float(np.mean(se))}
                se_pred = np.array([abs(pl) * u_tr[:, list(S_)].sum(axis=1).std(ddof=1) / np.sqrt(K)
                                    for pl, S_ in zip(pred["learned"], subsets)])
                fam_out[fname]["pred_se_learned"] = float(np.mean(se_pred))
                for mname, p in pred.items():
                    zz = (p - meas) / se
                    if mname == "learned":   # z-score against measurement and prediction uncertainty
                        zt = (p - meas) / np.sqrt(se ** 2 + se_pred ** 2)
                        fam_out[fname]["learned_total"] = {"rms_z": float(np.sqrt(np.mean(zt ** 2))),
                                                           "max_abs_z": float(np.max(np.abs(zt))),
                                                           "frac_within_3": float(np.mean(np.abs(zt) < 3))}
                    fam_out[fname][mname] = {"rms_err": float(np.sqrt(np.mean((p - meas) ** 2))),
                                             "rms_z": float(np.sqrt(np.mean(zz ** 2))),
                                             "frac_within_3": float(np.mean(np.abs(zz) < 3))}
            H3[aname] = fam_out
            print(f"[e25:{tag}] H3 {aname}: rms z (learned) " +
                  " ".join(f"{f}={v['learned']['rms_z']:.2f}" for f, v in fam_out.items()), flush=True)

            # H4: likelihood score on the fresh run
            m_fr_train = 0.5 * (1 - m1_tr)
            emp_y = np.bincount(sampling.pack_bits(ys["fresh"]), minlength=1 << n) / K
            models = {"uniform": np.full(1 << n, 2.0 ** -n),
                      "independent_bits": product_distribution(np.clip(m_fr_train, 1e-6, 1 - 1e-6)),
                      "injected_only": exact.xor_convolve(smp.base_distribution(), emp_y),
                      "target": P_star,
                      "learned": exact.xor_convolve(smp.distribution(np.clip(0.5 * (1 - rho_part), 0, 0.5)), emp_y)}
            P_hat = models["learned"]
            H4[aname] = {m: nll(P, x_fr) for m, P in models.items()}
            H4[aname]["entropy_learned_model"] = entropy(P_hat)
            H4[aname]["excess_over_model_entropy"] = H4[aname]["learned"] - entropy(P_hat)
            H4[aname]["se"] = float(np.std(-np.log(np.maximum(P_hat[x_fr], 1e-300))) / np.sqrt(len(x_fr)))
            # paired differences against the learned model; the unit of resampling is the input string
            ll = {m: -np.log(np.maximum(P[x_fr], 1e-300)).reshape(K, spi).mean(axis=1) for m, P in models.items()}
            H4[aname]["se_clustered"] = float(ll["learned"].std(ddof=1) / np.sqrt(K))
            H4[aname]["paired_vs_learned"] = {
                m: {"diff": float((ll[m] - ll["learned"]).mean()),
                    "se": float((ll[m] - ll["learned"]).std(ddof=1) / np.sqrt(K))}
                for m in models if m != "learned"}
            print(f"[e25:{tag}] H4 {aname}: NLL " +
                  " ".join(f"{m}={H4[aname][m]:.3f}" for m in models), flush=True)
        res["H2"], res["H3"], res["H4"] = H2, H3, H4

    # ---------------- H5: closed-form circuit learning --------------------------------------
    if "H5" in parts:
        r5 = np.random.default_rng(seed + 500)
        lo, hi = cfg["H5_theta_range"]
        theta5 = r5.uniform(eval(str(lo), {"pi": np.pi}), eval(str(hi), {"pi": np.pi}), len(g.edges))
        sp5 = circuit.from_graph(g, theta5, 0.0)
        q_in = r5.uniform(*cfg["H5_q_in_range"], n)
        y = (r5.random((K, n)) < q_in).astype(int)
        x5 = dev.physical(sp5, y, spi, "H5")
        out = learn.learn_circuit_from_pairs(x5, n, z_edge=cfg["H5_z_edge"], input_bits=y)
        true = {tuple(sorted(e)): float(t) for e, t in zip(g.edges, theta5)}
        found = set(out["edges"])
        tp = sorted(found & set(true))
        err = np.array([th - true[e] for e, th in zip(out["edges"], out["theta"]) if e in true])
        se = np.array([s for e, s in zip(out["edges"], out["theta_se"]) if e in true])
        zmat = out["z"]
        nonedge_z = [zmat[a, b] for a in range(n) for b in range(a + 1, n) if (a, b) not in true]
        q_total = 0.5 * (1 - (1 - 2 * y).mean(axis=0) * (1 - 2 * q_spam))   # realised inputs composed with H0 flips
        res["H5"] = {"theta_true": theta5, "q_in": q_in, "edges_true": len(true), "edges_found": len(found),
                     "true_positive": len(tp), "false_positive": len(found - set(true)),
                     "false_negative": len(set(true) - found),
                     "theta_max_abs_err": float(np.max(np.abs(err))) if len(err) else None,
                     "theta_rms_err": float(np.sqrt(np.mean(err ** 2))) if len(err) else None,
                     "theta_frac_within_3se": float(np.mean(np.abs(err) < 3 * se)) if len(err) else None,
                     "edge_z_min": float(min(zmat[a, b] for (a, b) in true)),
                     "nonedge_z_max": float(np.nanmax(nonedge_z)),
                     "q_max_abs_err_vs_injected_plus_H0": float(np.max(np.abs(out["q"] - q_total))),
                     "q_hat": out["q"], "q_total_expected": q_total, "M": len(x5)}
        h = res["H5"]
        print(f"[e25:{tag}] H5: edges {h['true_positive']}/{h['edges_true']} found, {h['false_positive']} false; "
              f"theta max err {h['theta_max_abs_err']}; min edge z {h['edge_z_min']:.1f}, "
              f"max non-edge z {h['nonedge_z_max']:.1f}", flush=True)

    res["resources"] = {"simulated_shots": dev.shots, "seconds": dev.seconds,
                        "ms_per_shot": 1e3 * dev.seconds / max(dev.shots, 1)}
    jpath = os.path.join(OUT, f"e25_{tag}.json")
    if dev.shots == 0 and os.path.exists(jpath):   # analysis-only rerun on stored samples
        with open(jpath, encoding="utf-8") as f:
            old = json.load(f)
        res["resources"] = old["resources"]
        res["analysis_utc"], res["utc"] = res["utc"], old["utc"]
    with open(jpath, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=_default)
    write_report(res, os.path.join(OUT, f"REPORT_{tag}.md"))
    return res


def write_report(r, path):
    L = [f"# E25 rehearsal: {r['backend']}, n = {r['n']}" + (" (smoke run)" if r["smoke"] else ""), "",
         f"{r['utc']}. Noise-model simulation, no processor contacted. {r['shots']} shots per circuit; "
         f"physical inputs as a parameter sweep with {r['shots_per_input']} shots per input string.", "",
         f"Patch (device qubits): {r['patch']['physical']}; tree: {r['patch']['is_tree']}; "
         f"compiled at pi/8: {r['patch']['compiled_pi8']['two_qubit_gates']} two-qubit gates, "
         f"depth {r['patch']['compiled_pi8']['depth']}. Device qubits excluded from the calibration data: {r['patch']['excluded']}.", "",
         "## H0 and H1: thermometry", "",
         f"Identity reference (H0): flip rate mean {r['H0']['mean']:.4f}, max {r['H0']['max']:.4f} "
         f"(standard error {r['H0']['se']:.4f}).", "",
         "| angle | c_min | q_dev mean | q_dev max | gate part (mean) | half-width | D2 | D2 floor: 95% quantile | max | floor draws above D2 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for a, v in r["H1"].items():
        L.append(f"| {a} | {v['c_min']:.3f} | {v['q_dev_mean']:.4f} | {v['q_dev_max']:.4f} | "
                 f"{v['gate_contribution_mean']:+.4f} | {v['half_width_max']:.4f} | {v['d2_max']:.4f} | "
                 f"{v['d2_floor_q95']:.4f} | {v['d2_floor_max']:.4f} | {v['d2_floor_exceed_frac']:.2f} of {v['d2_floor_n']} |")
    if "H2" in r:
        L += ["", "## H2: spectrum encoded with physical inputs, learned back", "",
              "| angle | input strings | max error vs realised target | max error vs nominal | half-width | within interval (realised) | TV(learned, nominal target) |",
              "|---|---|---|---|---|---|---|"]
        for a, v in r["H2"].items():
            L.append(f"| {a} | {v['input_strings']} | {v['max_abs_err_vs_realised']:.4f} | {v['max_abs_err']:.4f} | "
                     f"{v['half_width_max']:.4f} | {v['all_within_interval_realised']} | {v['tv_learned_vs_target']:.4f} |")
        L += ["", "## H3: held-out parities on a fresh run", "",
              "Root-mean-square z-score of prediction minus measurement. For the learned model the standard error "
              "combines measurement and prediction; the other columns use the measurement alone.", "",
              "| angle | family | count | rms size | learned: rms z | max abs z | within 3 | learned, measurement error only | target: rms z | independent: rms z |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for a, fam in r["H3"].items():
            for f, v in fam.items():
                t = v["learned_total"]
                L.append(f"| {a} | {f} | {v['count']} | {v['rms_size']:.4f} | {t['rms_z']:.2f} | {t['max_abs_z']:.2f} | "
                         f"{t['frac_within_3']:.2f} | {v['learned']['rms_z']:.2f} | {v['target']['rms_z']:.2f} | "
                         f"{v['independent']['rms_z']:.2f} |")
        L += ["", "## H4: likelihood score (held-out NLL of device samples, nats per sample)", "",
              "| angle | uniform | independent bits | injected flips only | target | learned | "
              "learned minus its own entropy | standard error |", "|---|---|---|---|---|---|---|---|"]
        for a, v in r["H4"].items():
            L.append(f"| {a} | {v['uniform']:.3f} | {v['independent_bits']:.3f} | {v['injected_only']:.3f} | "
                     f"{v['target']:.3f} | {v['learned']:.3f} | {v['excess_over_model_entropy']:+.4f} | "
                     f"{v['se']:.4f} |")
        L += ["", "Paired differences, model minus learned (nats per sample; standard error over input strings):", "",
              "| angle | independent bits | injected flips only | target |", "|---|---|---|---|"]
        for a, v in r["H4"].items():
            d = v["paired_vs_learned"]
            L.append(f"| {a} | " + " | ".join(f"{d[m]['diff']:+.4f} +- {d[m]['se']:.4f}"
                                              for m in ("independent_bits", "injected_only", "target")) + " |")
    if "H5" in r:
        h = r["H5"]
        L += ["", "## H5: closed-form circuit learning from pair ratios", "",
              f"Edges found {h['true_positive']} of {h['edges_true']}, false edges {h['false_positive']}, "
              f"missed {h['false_negative']} ({h['M']} samples). Smallest edge z-score {h['edge_z_min']:.1f}, "
              f"largest non-edge z-score {h['nonedge_z_max']:.1f}.",
              f"Angle error: max {h['theta_max_abs_err']}, rms {h['theta_rms_err']}, "
              f"fraction within three standard errors {h['theta_frac_within_3se']}.",
              f"Occupations against injected flips composed with the H0 flip rates: max error "
              f"{h['q_max_abs_err_vs_injected_plus_H0']:.4f}."]
    L += ["", "## Resources", "",
          f"{r['resources']['simulated_shots']} simulated shots in {r['resources']['seconds']:.0f} s "
          f"({r['resources']['ms_per_shot']:.2f} ms per shot on the main patch)."]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n", type=int, nargs="*")
    ap.add_argument("--parts", default="H0,H1,H2,H3,H4,H5")
    a = ap.parse_args(argv)
    with open(os.path.join(ROOT, "configs", "e25.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    os.makedirs(OUT, exist_ok=True)
    for n in (a.n or cfg["sizes"]):
        run_size(int(n), cfg, set(a.parts.split(",")), a.smoke)


if __name__ == "__main__":
    main()
