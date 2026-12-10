"""E24 - Encode and restore on fake IBM backends.

Known populations, couplings and geometry are encoded into the input flips and the circuit,
run through the calibration-derived noise model of a real device layout (``IBMBackend.dry_run``
+ SamplerV2, the code path a QPU session uses), and recovered from the samples.

Parts (per backend):
  P1  thermometry and patch selection (bare runs; angle dependence of q_dev and D2; drift)
  P2  encode and restore a spectrum: compensated deployment at several angles, singleton
      inversion, untrained parities against a fresh run
  P3  encode and restore a register: couplings g_e t at ten durations on the patch tree,
      populations and couplings by ``molecular.fit_multitime`` (numpy control + device)
  P4  two-condition sensing: Delta r on three sites, bootstrap intervals, LLR classification
  P5  restore the geometry: per-candidate maximum likelihood on P2 device samples
  P6  moment-level mitigation on the bare run

Run:  python experiments/e24_fake_hardware.py [configs/e24.yaml] [--part P1,P2,...] [--report-only]
      [--smoke]   (reduced shots, for the code path)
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

from iqpgibbs import baselines, circuit, diagnostics, exact, fit, latent, learn, molecular as mol, sampling  # noqa: E402
from iqpgibbs import moments as _moments  # noqa: E402
from iqpgibbs.backends.ibm_backend import IBMBackend  # noqa: E402
from iqpgibbs.backends.numpy_backend import NumpyBackend  # noqa: E402
from iqpgibbs.backends.qiskit_common import physical_subgraph  # noqa: E402
from iqpgibbs.graphs import _mk  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "e24")
ANGLE_NAMES = {"pi/16": np.pi / 16, "pi/12": np.pi / 12, "pi/8": np.pi / 8, "pi/6": np.pi / 6}


# ---------------------------------------------------------------------------
# small helpers (pure numpy; tested in tests/test_e24_helpers.py)
# ---------------------------------------------------------------------------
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


def spanning_tree(edges, n, root=0):
    """BFS spanning tree of a connected graph (list of (a, b) with a < b)."""
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    seen = [False] * n
    seen[root] = True
    order = [root]
    tree = []
    i = 0
    while i < len(order):
        v = order[i]
        i += 1
        for u in sorted(adj[v]):
            if not seen[u]:
                seen[u] = True
                tree.append((min(u, v), max(u, v)))
                order.append(u)
    if len(order) != n:
        raise ValueError("graph not connected")
    return sorted(tree)


def random_connected_sets(edges, n, size, count, rng):
    """Random connected vertex sets of a given size (random growth), distinct."""
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    out, tries = set(), 0
    while len(out) < count and tries < 50 * count:
        tries += 1
        S = {int(rng.integers(n))}
        while len(S) < size:
            frontier = sorted(set().union(*[adj[v] for v in S]) - S)
            if not frontier:
                break
            S.add(int(rng.choice(frontier)))
        if len(S) == size:
            out.add(tuple(sorted(S)))
    return sorted(out)


def random_labelled_tree(n, rng):
    """Uniform random labelled tree on n vertices (Pruefer sequence)."""
    if n == 2:
        return [(0, 1)]
    prufer = rng.integers(0, n, size=n - 2)
    degree = np.ones(n, dtype=int)
    for v in prufer:
        degree[v] += 1
    edges = []
    for v in prufer:
        leaf = int(np.argmax(degree == 1))
        edges.append((min(leaf, int(v)), max(leaf, int(v))))
        degree[leaf] -= 1
        degree[v] -= 1
    u, w = [int(i) for i in np.where(degree == 1)[0]]
    edges.append((min(u, w), max(u, w)))
    return sorted(edges)


def non_edges_at_distance(edges, n, dist=2, count=6, rng=None):
    """Non-edges whose endpoints are at graph distance ``dist``."""
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    D = np.full((n, n), 99, dtype=int)
    for s in range(n):
        D[s, s] = 0
        frontier = [s]
        while frontier:
            nxt = []
            for v in frontier:
                for u in adj[v]:
                    if D[s, u] == 99:
                        D[s, u] = D[s, v] + 1
                        nxt.append(u)
            frontier = nxt
    cand = [(a, b) for a in range(n) for b in range(a + 1, n) if D[a, b] == dist]
    if rng is not None and len(cand) > count:
        idx = rng.choice(len(cand), size=count, replace=False)
        cand = [cand[i] for i in sorted(idx)]
    return cand[:count]


def empirical_subset_moments(samples, n, subsets):
    s = sampling.unpack_signs(samples, n)
    return np.array([np.prod(s[:, list(S)], axis=1).mean() for S in subsets])


def model_subset_moments(spec, rho, subsets):
    rho = np.asarray(rho, float)
    return np.array([_moments.cut_term_moment(spec, S) * np.prod(rho[list(S)]) for S in subsets])


def boot_delta_r(m1A, m1B, MA, MB, c, B, rng):
    """Bootstrap of Delta r = r_B - r_A from singleton moments (binomial variance)."""
    sdA = np.sqrt(np.clip(1 - m1A ** 2, 0, None) / MA)
    sdB = np.sqrt(np.clip(1 - m1B ** 2, 0, None) / MB)
    rA = (m1A + rng.normal(size=(B, len(c))) * sdA) / c
    rB = (m1B + rng.normal(size=(B, len(c))) * sdB) / c
    d = rB - rA
    return d.mean(0), np.quantile(d, 0.025, axis=0), np.quantile(d, 0.975, axis=0)


def llr_classify(xA, xB, PA, PB, batch, rng):
    """Accuracy of the log-likelihood-ratio classifier on batches of fresh records."""
    lA = np.log(np.maximum(PA, 1e-12))
    lB = np.log(np.maximum(PB, 1e-12))
    correct = total = 0
    for x, truth in ((xA, 0), (xB, 1)):
        x = np.asarray(x)
        rng.shuffle(x)
        nb = len(x) // batch
        if nb == 0:
            continue
        llr = (lB[x[: nb * batch]] - lA[x[: nb * batch]]).reshape(nb, batch).sum(1)
        pred = (llr > 0).astype(int)
        correct += int((pred == truth).sum())
        total += nb
    return correct / max(total, 1), total


# ---------------------------------------------------------------------------
# per-backend run
# ---------------------------------------------------------------------------
class Device:
    def __init__(self, fake, phys, cap, opt, seed):
        self.fake = fake
        self.phys = phys
        self.cap = cap
        self.opt = opt
        self.seed = seed
        self._be = {}
        self.n_runs = 0
        self.seconds = 0.0

    def backend(self, cap=None):
        cap = self.cap if cap is None else cap
        if cap not in self._be:
            self._be[cap] = IBMBackend.dry_run(self.fake, physical_qubits=self.phys, max_distinct_circuits=cap,
                                               optimization_level=self.opt, seed=self.seed)
        return self._be[cap]

    def run(self, spec, shots, inputs_y=None, seed=0, cap=None):
        be = self.backend(cap)
        t0 = time.time()
        x = be.run(spec, int(shots), inputs_y=inputs_y, rng=np.random.default_rng(seed))
        self.seconds += time.time() - t0
        self.n_runs += 1
        self.last_split = be.last_split
        return x


def run_backend(name, cfg, parts, smoke, state):
    import qiskit_ibm_runtime.fake_provider as fp
    fake = getattr(fp, name)()
    dev_edges = fake.coupling_map.get_edges()
    S = int(cfg["shots"]) if not smoke else 4000
    seed = int(cfg["seed"])
    n = int(cfg["n"])
    res = state.setdefault(name, {"backend": name, "device_qubits": fake.num_qubits})
    samples = {}
    npz_path = os.path.join(OUT, f"samples_{name}.npz")
    if os.path.exists(npz_path):
        with np.load(npz_path) as z:
            samples = {k: z[k] for k in z.files}

    # ---------------- patch selection by thermometry (always; cheap) --------------------
    seed_q = cfg["seed_qubit"].get(name, cfg["seed_qubit"]["default"]) if isinstance(cfg["seed_qubit"], dict) else cfg["seed_qubit"]
    phys_c, g_c = physical_subgraph(dev_edges, cfg["n_candidate"], seed_qubit=seed_q, max_degree=3)
    spec_c = circuit.f_pi8(g_c)
    be_c = IBMBackend.dry_run(fake, physical_qubits=phys_c, max_distinct_circuits=1, optimization_level=cfg["optimization_level"], seed=seed)
    x_c = be_c.run(spec_c, int(cfg["shots_candidate"]) if not smoke else 4000, inputs_y=None, rng=np.random.default_rng(seed + 99))
    q_c, _ = learn.invert_diagonal(learn.empirical_singletons(x_c, spec_c.n), learn.base_singletons(spec_c), rho_min=1e-6)
    excl = [phys_c[i] for i in range(spec_c.n) if q_c[i] > cfg["q_dev_exclude"]]
    good = [phys_c[i] for i in np.argsort(q_c) if phys_c[i] not in excl]
    phys, g = physical_subgraph(dev_edges, n, seed_qubit=good[0], max_degree=3, exclude=excl)
    is_tree = len(g.edges) == n - 1
    tree_edges = spanning_tree(g.edges, n)
    g_tree = _mk(tree_edges, n, "patch_tree")
    dev = Device(fake, phys, cfg["max_distinct_circuits"], cfg["optimization_level"], seed)
    spec8 = circuit.f_pi8(g)
    res["patch"] = {"physical": phys, "edges": [list(e) for e in g.edges], "n": n, "is_tree": is_tree,
                    "tree_edges": [list(e) for e in tree_edges], "degree": g.degree(),
                    "candidate_physical": phys_c, "candidate_q_dev": q_c.tolist(), "excluded": excl,
                    "compiled_pi8": dev.backend().compiled_resources(spec8)}
    print(f"[e24:{name}] patch {phys} |E|={len(g.edges)} tree={is_tree} compiled={res['patch']['compiled_pi8']}", flush=True)
    delta = 0.05

    def spec_at(theta, graph=g):
        return circuit.from_graph(graph, theta, 0.0, name=f"theta={theta:.4f}")

    def thermometry(theta, tag, seed_off):
        sp = spec_at(theta)
        key = f"bare_{tag}"
        if key not in samples:
            samples[key] = dev.run(sp, S, None, seed=seed + seed_off)
        x = samples[key]
        c = learn.base_singletons(sp)
        q_dev, rho_dev = learn.invert_diagonal(learn.empirical_singletons(x, n), c, rho_min=1e-6)
        d2 = diagnostics.singles_vs_pairs(sp, x)
        P0 = sampling.ExactSampler(sp).base_distribution()
        return dict(theta=float(theta), q_dev=q_dev.tolist(), rho_dev=rho_dev.tolist(), q_dev_mean=float(q_dev.mean()),
                    q_dev_max=float(q_dev.max()), d2_max=d2["d2_max"], d2_rms=d2["d2_rms"],
                    q_singles_vs_pairs_max=d2["q_singles_vs_pairs_max"],
                    tv_bare_vs_ideal_p0=float(exact.tv(baselines.empirical_resample(x, n), P0)),
                    ci_half_width_max=float(np.max(learn.diagonal_ci(S, n, delta, c)[0]))), x

    # ---------------- P1 ----------------------------------------------------------------
    if "P1" in parts:
        t0 = time.time()
        th = {}
        for k, (aname, theta) in enumerate(ANGLE_NAMES.items()):
            th[aname], _ = thermometry(theta, aname.replace("/", ""), 1 + k)
            print(f"[e24:{name}] P1 bare {aname}: q_dev mean {th[aname]['q_dev_mean']:.4f} max {th[aname]['q_dev_max']:.4f} D2 {th[aname]['d2_max']:.4f}", flush=True)
        qs = np.array([th[a]["q_dev"] for a in th])
        res["P1"] = {"by_angle": th, "q_dev_spread_across_angles_max": float(np.max(qs.max(0) - qs.min(0))),
                     "shots": S, "seconds": time.time() - t0}

    # reference thermometry (pi/8 bare run) reused by later parts
    ref, x_bare8 = thermometry(np.pi / 8, "pi8", 3)
    q_dev8 = np.array(ref["q_dev"])
    rho_dev8 = np.array(ref["rho_dev"])

    # ---------------- P2 ----------------------------------------------------------------
    if "P2" in parts:
        t0 = time.time()
        rng = np.random.default_rng(seed + 200)
        P2 = {}
        triples = random_connected_sets(g.edges, n, 3, 20, rng)
        quads = random_connected_sets(g.edges, n, 4, 20, rng)
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
        fams = {"pairs": pairs, "triples3": triples, "connected4": quads}
        for k, aname in enumerate(cfg["angles_P2"]):
            theta = ANGLE_NAMES[aname]
            sp = spec_at(theta)
            c = learn.base_singletons(sp)
            thA, _ = thermometry(theta, aname.replace("/", ""), 1 + list(ANGLE_NAMES).index(aname))
            q_dev = np.array(thA["q_dev"])
            rho_dev = np.array(thA["rho_dev"])
            lo = min(float(q_dev.max()) + 0.02, 0.14)
            q_star = rng.uniform(lo, cfg["q_star_max"], n)
            r_add = np.clip((q_star - q_dev) / (1 - 2 * q_dev), 0, 0.5)
            rho_add = 1 - 2 * r_add
            key = f"P2_{aname.replace('/', '')}"
            for tag, so in (("deploy", 10), ("fresh", 11)):
                kk = f"{key}_{tag}"
                if kk not in samples:
                    y = (np.random.default_rng(seed + so + 7 * k).random((S, n)) < r_add).astype(np.int64)
                    samples[kk] = dev.run(sp, S, y, seed=seed + so + 7 * k + 1)
            x_dep, x_fresh = samples[f"{key}_deploy"], samples[f"{key}_fresh"]
            m1 = learn.empirical_singletons(x_dep, n)
            q_hat, rho_hat = learn.invert_diagonal(m1, c, rho_min=1e-6)
            # restore the encoded added flips: rho_hat / rho_dev = rho_add (thermometry-corrected)
            rho_add_hat = rho_hat / rho_dev
            r_add_hat = (1 - rho_add_hat) / 2
            half, tv_bound, hr = learn.diagonal_ci(S, n, delta, c)
            # naive deployment error if the device flips were ignored: q_hat_naive would be q_star+... we report the
            # inversion of the *bare* run as the no-compensation reference (what you get preparing q_star directly)
            smp = sampling.ExactSampler(sp)
            P_hat = smp.distribution(q_hat)
            P_star = smp.distribution(q_star)
            P_emp = baselines.empirical_resample(x_dep, n)
            untrained = {}
            for fam, sets in fams.items():
                emp = empirical_subset_moments(x_fresh, n, sets)
                pred = model_subset_moments(sp, rho_hat, sets)
                truth = model_subset_moments(sp, 1 - 2 * q_star, sets)
                untrained[fam] = {"rms_err_vs_fresh": float(np.sqrt(np.mean((pred - emp) ** 2))),
                                  "rms_err_vs_truth": float(np.sqrt(np.mean((pred - truth) ** 2))),
                                  "rms_fresh_vs_truth": float(np.sqrt(np.mean((emp - truth) ** 2))),
                                  "rms_size": float(np.sqrt(np.mean(truth ** 2))), "direct_se": float(1 / np.sqrt(S)),
                                  "count": len(sets)}
            pair_rms_ideal = float(np.sqrt(np.mean(model_subset_moments(sp, 1 - 2 * q_star, [tuple(e) for e in g.edges]) ** 2)))
            P2[aname] = {"theta": float(theta), "c": c.tolist(), "c_min": float(np.min(np.abs(c))), "q_dev": q_dev.tolist(),
                         "q_star": q_star.tolist(), "q_hat": q_hat.tolist(), "r_add": r_add.tolist(), "r_add_hat": r_add_hat.tolist(),
                         "max_abs_err_q": float(np.max(np.abs(q_hat - q_star))), "rms_err_q": float(np.sqrt(np.mean((q_hat - q_star) ** 2))),
                         "max_abs_err_r_add": float(np.max(np.abs(r_add_hat - r_add))),
                         "hoeffding_half_width_max": float(half.max()), "hoeffding_half_width_mean": float(half.mean()),
                         "tv_bound": float(tv_bound), "param_l1": float(np.sum(np.abs(q_hat - q_star))),
                         "tv_device_vs_learned": float(exact.tv(P_emp, P_hat)), "tv_device_vs_target": float(exact.tv(P_emp, P_star)),
                         "tv_learned_vs_target": float(exact.tv(P_hat, P_star)),
                         "tv_floor_4096_at_shots": float(np.sqrt(4096 / (2 * np.pi * S))),  # rough expected empirical floor
                         "ideal_edge_pair_rms": pair_rms_ideal, "ideal_tv_pstar_vs_uniform": float(exact.tv(P_star, np.full(2 ** n, 2.0 ** -n))),
                         "untrained": untrained, "split": dev.last_split, "triples": triples, "quads": quads}
            print(f"[e24:{name}] P2 {aname}: max|q_hat-q*| {P2[aname]['max_abs_err_q']:.4f} (Hoeffding {half.max():.4f}); "
                  f"TV(dev,learned) {P2[aname]['tv_device_vs_learned']:.4f}; pairs rms err {untrained['pairs']['rms_err_vs_fresh']:.2e} vs SE {1/np.sqrt(S):.2e}", flush=True)
        best = min(P2, key=lambda a: P2[a]["max_abs_err_q"])
        res["P2"] = {"by_angle": P2, "best_angle_for_q": best, "shots": S, "seconds": time.time() - t0}

    # ---------------- P3 ----------------------------------------------------------------
    if "P3" in parts:
        t0 = time.time()
        rng = np.random.default_rng(seed + 300)
        E = len(tree_edges)
        J = rng.uniform(*cfg["J_range_hz"], E)
        gcoup = np.pi * J
        r_enc = np.array(mol.R_PATTERN_12[:n] if n <= 12 else list(mol.R_PATTERN_12) * (n // 12 + 1))[:n]
        q_enc = (1 - r_enc) / 2
        times = np.array(cfg["times_ms"], float) / 1000
        withheld = np.array(cfg["withheld_ms"], float) / 1000
        g_max = np.pi * cfg["g_max_hz"]
        shots_l = [S] * len(times) if not smoke else [2000] * len(times)
        cap3 = cfg["max_distinct_circuits_prepared"]
        npb = NumpyBackend()
        out3 = {"J_enc_hz": J.tolist(), "r_enc": r_enc.tolist(), "times_ms": cfg["times_ms"], "withheld_ms": cfg["withheld_ms"],
                "shots_per_duration": shots_l[0], "tree_edges": [list(e) for e in tree_edges]}
        for route in ("numpy", "device"):
            settings = []
            for l, t in enumerate(times):
                sp = mol.deploy_spec(gcoup, t, tree_edges, n)
                key = f"P3_{route}_t{l}"
                if key not in samples:
                    y = (np.random.default_rng(seed + 310 + l).random((shots_l[l], n)) < q_enc).astype(np.int64)
                    if route == "numpy":
                        samples[key] = npb.run(sp, shots_l[l], inputs_y=y, rng=np.random.default_rng(seed + 320 + l))
                    else:
                        samples[key] = dev.run(sp, shots_l[l], y, seed=seed + 320 + l, cap=cap3)
                        split = dev.last_split
                m1, m2 = mol.moments_from_samples(samples[key], n, tree_edges)
                settings.append(mol.Setting(float(t), int(shots_l[l]), m1, m2))
            fr = mol.fit_multitime(settings, tree_edges, n, g_max, restarts=cfg["fit"]["restarts"],
                                   grid_points=cfg["fit"]["grid_points"], sweeps=cfg["fit"]["sweeps"], rng=rng)
            ident = mol.identifiability(fr.r, fr.g, times, shots_l, tree_edges, n)
            rs, gs = mol.bootstrap(fr, settings, tree_edges, n, g_max, B=cfg["bootstrap"] if not smoke else 3, rng=rng)
            r_lo, r_hi = mol.interval(rs)
            g_lo, g_hi = mol.interval(gs)
            rho_corr = rho_dev8 if route == "device" else np.ones(n)   # the ideal route has no device flips
            r_corr = fr.r / rho_corr
            r_lo_c, r_hi_c = r_lo / rho_corr, r_hi / rho_corr
            J_hat = fr.g / np.pi
            errJ = np.abs(J_hat - J)
            within3 = float(np.mean(errJ <= 3 * ident["se_g"] / np.pi + 1e-12))
            # withheld durations: predicted edge parities against fresh records
            wh = []
            for w, t in enumerate(withheld):
                sp = mol.deploy_spec(gcoup, t, tree_edges, n)
                key = f"P3_{route}_w{w}"
                if key not in samples:
                    y = (np.random.default_rng(seed + 330 + w).random((shots_l[0], n)) < q_enc).astype(np.int64)
                    if route == "numpy":
                        samples[key] = npb.run(sp, shots_l[0], inputs_y=y, rng=np.random.default_rng(seed + 340 + w))
                    else:
                        samples[key] = dev.run(sp, shots_l[0], y, seed=seed + 340 + w, cap=cap3)
                m1w, m2w = mol.moments_from_samples(samples[key], n, tree_edges)
                p1 = mol.predict_singletons(fr.r, fr.g, [t], tree_edges, n)[0]
                p2 = mol.predict_edge_pairs(fr.r, fr.g, [t], tree_edges, n)[0]
                truth2 = mol.predict_edge_pairs(r_enc * (rho_dev8 if route == "device" else 1.0), gcoup, [t], tree_edges, n)[0]
                _, lo2, hi2 = mol.predicted_interval(rs, gs, t, [tuple(e) for e in tree_edges], tree_edges, n)
                wh.append({"t_ms": float(t * 1000), "rms_err_pairs_vs_fresh": float(np.sqrt(np.mean((p2 - m2w) ** 2))),
                           "rms_err_pairs_vs_truth": float(np.sqrt(np.mean((p2 - truth2) ** 2))),
                           "rms_err_singles_vs_fresh": float(np.sqrt(np.mean((p1 - m1w) ** 2))),
                           "direct_se": float(1 / np.sqrt(shots_l[0])),
                           "pairs_in_interval": float(np.mean((m2w >= lo2 - 1 / np.sqrt(shots_l[0])) & (m2w <= hi2 + 1 / np.sqrt(shots_l[0])))),
                           "pred_pairs": p2.tolist(), "fresh_pairs": m2w.tolist()})
            out3[route] = {"r_hat": fr.r.tolist(), "r_lo": r_lo.tolist(), "r_hi": r_hi.tolist(),
                           "r_hat_corrected": r_corr.tolist(), "r_lo_corrected": r_lo_c.tolist(), "r_hi_corrected": r_hi_c.tolist(),
                           "max_abs_err_r_raw": float(np.max(np.abs(fr.r - r_enc))), "max_abs_err_r_corrected": float(np.max(np.abs(r_corr - r_enc))),
                           "rms_err_r_raw": float(np.sqrt(np.mean((fr.r - r_enc) ** 2))), "rms_err_r_corrected": float(np.sqrt(np.mean((r_corr - r_enc) ** 2))),
                           "J_hat_hz": J_hat.tolist(), "J_lo_hz": (g_lo / np.pi).tolist(), "J_hi_hz": (g_hi / np.pi).tolist(),
                           "max_abs_err_J_hz": float(errJ.max()), "rms_err_J_hz": float(np.sqrt(np.mean(errJ ** 2))),
                           "cr_se_J_hz": (ident["se_g"] / np.pi).tolist(), "cr_se_r": ident["se_r"].tolist(),
                           "frac_J_within_3cr": within3, "chi2_per_point": fr.chi2_per_point, "full_rank": bool(ident["full_rank"]),
                           "cond": ident["cond"], "fit_seconds": fr.seconds, "withheld": wh,
                           "split": (split if route == "device" else None)}
            print(f"[e24:{name}] P3 {route}: max|r_hat-r| raw {out3[route]['max_abs_err_r_raw']:.4f} corrected {out3[route]['max_abs_err_r_corrected']:.4f}; "
                  f"max|J_hat-J| {errJ.max():.2f} Hz (rms {np.sqrt(np.mean(errJ**2)):.2f}), within 3CR {within3:.2f}, chi2/pt {fr.chi2_per_point:.2f}", flush=True)
        res["P3"] = out3
        res["P3"]["seconds"] = time.time() - t0

    # ---------------- P4 ----------------------------------------------------------------
    if "P4" in parts:
        t0 = time.time()
        rng = np.random.default_rng(seed + 400)
        rA = np.array(mol.R_PATTERN_12[:n])
        sites = list(cfg["delta_sites"])
        rB = rA.copy()
        rB[sites] += cfg["delta_r"]
        P4 = {"sites": sites, "delta_r": cfg["delta_r"], "rA": rA.tolist(), "rB": rB.tolist()}
        for aname in cfg["angles_P4"]:
            theta = ANGLE_NAMES[aname]
            sp = spec_at(theta, g_tree)
            c = learn.base_singletons(sp)
            rec = {}
            Ps = {}
            xs = {}
            for cond, r in (("A", rA), ("B", rB)):
                q = (1 - r) / 2
                for tag, so in (("fit", 0), ("fresh", 1)):
                    key = f"P4_{aname.replace('/', '')}_{cond}_{tag}"
                    if key not in samples:
                        y = (np.random.default_rng(seed + 410 + so + (cond == "B")).random((S, n)) < q).astype(np.int64)
                        samples[key] = dev.run(sp, S, y, seed=seed + 420 + so + 2 * (cond == "B"), cap=cfg["max_distinct_circuits_prepared"])
                    xs[(cond, tag)] = samples[key]
                m1 = learn.empirical_singletons(xs[(cond, "fit")], n)
                q_hat, rho_hat = learn.invert_diagonal(m1, c, rho_min=-1.0)
                rec[cond] = {"m1": m1.tolist(), "r_hat": rho_hat.tolist(), "r_hat_corrected": (rho_hat / rho_dev8).tolist()}
                Ps[cond] = sampling.ExactSampler(sp).distribution(q_hat)
            dmean, dlo, dhi = boot_delta_r(np.array(rec["A"]["m1"]), np.array(rec["B"]["m1"]), S, S, c * rho_dev8, 2000, rng)
            detected = [bool(dlo[j] > 0 or dhi[j] < 0) for j in range(n)]
            cls = {str(b): llr_classify(xs[("A", "fresh")], xs[("B", "fresh")], Ps["A"], Ps["B"], b, rng) for b in cfg["batches"]}
            P4[aname] = {"theta": float(theta), "fit": rec, "delta_r_hat": dmean.tolist(), "delta_lo": dlo.tolist(), "delta_hi": dhi.tolist(),
                         "detected_sites": [j for j in range(n) if detected[j]], "true_sites": sites,
                         "delta_err_max_on_sites": float(np.max(np.abs(dmean[sites] - cfg["delta_r"]))),
                         "delta_err_max_off_sites": float(np.max(np.abs(np.delete(dmean, sites)))),
                         "classification_accuracy": {b: v[0] for b, v in cls.items()}, "classification_batches": {b: v[1] for b, v in cls.items()}}
            print(f"[e24:{name}] P4 {aname}: detected {P4[aname]['detected_sites']} (true {sites}); acc {P4[aname]['classification_accuracy']}", flush=True)
        res["P4"] = P4
        res["P4"]["seconds"] = time.time() - t0

    # ---------------- P5 ----------------------------------------------------------------
    if "P5" in parts:
        t0 = time.time()
        rng = np.random.default_rng(seed + 500)
        P5 = {}
        cands = [("true", list(g.edges))]
        for e in g.edges:
            cands.append((f"minus_{e[0]}-{e[1]}", [x for x in g.edges if x != e]))
        extra = non_edges_at_distance(g.edges, n, 2, 6, rng)
        for e in extra:
            cands.append((f"plus_{e[0]}-{e[1]}", sorted(list(g.edges) + [e])))
        for k in range(5):
            cands.append((f"random_tree_{k}", random_labelled_tree(n, rng)))
        for aname in cfg["angles_P5"]:
            theta = ANGLE_NAMES[aname]
            key = f"P2_{aname.replace('/', '')}_deploy"
            if key not in samples:
                print(f"[e24:{name}] P5 skipped for {aname}: no P2 samples", flush=True)
                continue
            P_emp = baselines.empirical_resample(samples[key], n)
            rows = []
            for cname, edges in cands:
                fam = fit.CircuitFamily(_mk(edges, n, cname), "fixed", theta=theta, phi=0.0)
                lat = latent.ProductLatent(n, q_init=0.1, q_max=1.0)
                f = fit.sample_fit(P_emp, fam, lat, rng, restarts=2, maxiter=300)
                rows.append({"candidate": cname, "n_edges": len(edges), "nll_per_sample": float(f["kl"]), "tv_to_emp": float(f["tv"])})
            base = [r for r in rows if r["candidate"] == "true"][0]["nll_per_sample"]
            for r in rows:
                r["excess_nll"] = float(S * (r["nll_per_sample"] - base))
            best = min(rows, key=lambda r: r["nll_per_sample"])
            P5[aname] = {"theta": float(theta), "rows": rows, "winner": best["candidate"], "true_wins": best["candidate"] == "true",
                         "min_excess_nll_of_wrong": float(min(r["excess_nll"] for r in rows if r["candidate"] != "true"))}
            print(f"[e24:{name}] P5 {aname}: winner {best['candidate']}; smallest wrong-candidate excess NLL {P5[aname]['min_excess_nll_of_wrong']:.1f}", flush=True)
        res["P5"] = P5
        res["P5"]["seconds"] = time.time() - t0

    # ---------------- P6 ----------------------------------------------------------------
    if "P6" in parts:
        rng = np.random.default_rng(seed + 600)
        sp = spec_at(np.pi / 8)
        sets = {1: [(j,) for j in range(n)], 2: [tuple(e) for e in g.edges] + non_edges_at_distance(g.edges, n, 2, 10, rng),
                3: random_connected_sets(g.edges, n, 3, 20, rng), 4: random_connected_sets(g.edges, n, 4, 20, rng)}
        P6 = {}
        for k, ss in sets.items():
            emp = empirical_subset_moments(x_bare8, n, ss)
            ideal = model_subset_moments(sp, np.ones(n), ss)
            corr = np.array([e / np.prod(rho_dev8[list(Sx)]) for e, Sx in zip(emp, ss)])
            P6[k] = {"count": len(ss), "bias_raw": float(np.mean(emp - ideal)), "rms_raw": float(np.sqrt(np.mean((emp - ideal) ** 2))),
                     "bias_mitigated": float(np.mean(corr - ideal)), "rms_mitigated": float(np.sqrt(np.mean((corr - ideal) ** 2))),
                     "rms_ideal_size": float(np.sqrt(np.mean(ideal ** 2))), "direct_se": float(1 / np.sqrt(S)),
                     "amplification_mean": float(np.mean([1 / np.prod(rho_dev8[list(Sx)]) for Sx in ss]))}
        res["P6"] = P6

    # ---------------- drift -------------------------------------------------------------
    if "P1" in parts:
        key = "bare_pi8_repeat"
        if key not in samples:
            samples[key] = dev.run(spec_at(np.pi / 8), S, None, seed=seed + 40)
        q2, _ = learn.invert_diagonal(learn.empirical_singletons(samples[key], n), learn.base_singletons(spec_at(np.pi / 8)), rho_min=1e-6)
        res["P1"]["drift"] = {"q_dev_repeat_max_abs_diff": float(np.max(np.abs(q2 - q_dev8))), "ci_half_width_max": ref["ci_half_width_max"]}

    res["device_runs"] = dev.n_runs
    res["device_seconds"] = dev.seconds
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(npz_path, **samples)
    jdump(res, f"e24_{name}.json")
    return res


# ---------------------------------------------------------------------------
# report and figures
# ---------------------------------------------------------------------------
def write_report(state, cfg, path):
    L = []
    A = L.append
    A("# E24 - Encode and restore on fake IBM backends")
    A("")
    A(f"_Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}_")
    A("")
    A("Known populations, couplings and geometry are encoded into the input flips and the circuit, run through "
      "`IBMBackend.dry_run` (Aer SamplerV2 with the fake backend's calibration-derived noise model and the real coupling map, "
      "the code path a QPU session uses) and recovered from the samples. Shots per run: "
      f"{cfg['shots']:g}. Angles are swept; nothing is special about pi/8.")
    A("")
    for name, res in state.items():
        p = res["patch"]
        A(f"## Backend `{name}` ({res['device_qubits']} qubits)")
        A("")
        A(f"Patch: {p['n']} device qubits {p['physical']}, {len(p['edges'])} native edges (tree: {p['is_tree']}), degrees {p['degree']}; "
          f"candidate region of {len(p['candidate_physical'])} qubits, excluded (q_dev > {cfg['q_dev_exclude']}): {p['excluded']}. "
          f"Compiled pi/8 base circuit: {p['compiled_pi8']['two_qubit_gates']} two-qubit gates, depth {p['compiled_pi8']['depth']}. "
          f"Device runs: {res.get('device_runs')} in {res.get('device_seconds', 0):.0f} s.")
        A("")
        if "P1" in res:
            A("### P1 Thermometry: angle dependence of the bare run")
            A("")
            A("| theta | q_dev mean | q_dev max | D2 max | q(singles) vs q(pairs) max | TV(bare, ideal p0) | CI half-width max |")
            A("|---|---|---|---|---|---|---|")
            for a, t in res["P1"]["by_angle"].items():
                A(f"| {a} | {t['q_dev_mean']:.4f} | {t['q_dev_max']:.4f} | {t['d2_max']:.4f} | {t['q_singles_vs_pairs_max']:.4f} | {t['tv_bare_vs_ideal_p0']:.4f} | {t['ci_half_width_max']:.4f} |")
            A("")
            A(f"Largest spread of a qubit's q_dev across the four angles: {res['P1']['q_dev_spread_across_angles_max']:.4f}. "
              f"Drift (repeated pi/8 bare run at the end): max |Δq_dev| = {res['P1']['drift']['q_dev_repeat_max_abs_diff']:.4f} "
              f"against a CI half-width of {res['P1']['drift']['ci_half_width_max']:.4f}.")
            A("")
        if "P2" in res:
            A("### P2 Encode and restore a spectrum (compensated deployment, singleton inversion)")
            A("")
            A("| theta | c_min | max\\|q_hat - q*\\| | rms | Hoeffding half-width (max) | max\\|r_add_hat - r_add\\| | TV(dev, learned) | TV(dev, target) | pairs: rms err vs fresh / SE | triples | 4-sets | ideal edge-pair rms |")
            A("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for a, t in res["P2"]["by_angle"].items():
                u = t["untrained"]
                A(f"| {a} | {t['c_min']:.3f} | {t['max_abs_err_q']:.4f} | {t['rms_err_q']:.4f} | {t['hoeffding_half_width_max']:.4f} | {t['max_abs_err_r_add']:.4f} | "
                  f"{t['tv_device_vs_learned']:.4f} | {t['tv_device_vs_target']:.4f} | {u['pairs']['rms_err_vs_fresh']:.1e} / {u['pairs']['direct_se']:.1e} | "
                  f"{u['triples3']['rms_err_vs_fresh']:.1e} | {u['connected4']['rms_err_vs_fresh']:.1e} | {t['ideal_edge_pair_rms']:.3f} |")
            A("")
            A(f"Best angle for restoring the spectrum: {res['P2']['best_angle_for_q']} (smallest max error). The untrained parities are "
              "predicted from the learned q_hat and the ideal circuit and compared with a fresh device run with freshly drawn inputs; "
              "the last column is the size of the ideal edge-pair parities at the target, i.e. how much correlation the setting generates.")
            A("")
        if "P3" in res:
            A("### P3 Encode and restore a register (populations and couplings at ten durations)")
            A("")
            t3 = res["P3"]
            A(f"Tree edges {t3['tree_edges']}, encoded J in [{min(t3['J_enc_hz']):.1f}, {max(t3['J_enc_hz']):.1f}] Hz, encoded r = {np.round(t3['r_enc'], 2).tolist()}, "
              f"{t3['shots_per_duration']:g} shots at each of {len(t3['times_ms'])} durations; withheld {t3['withheld_ms']} ms.")
            A("")
            A("| route | max\\|r_hat - r\\| raw | corrected by rho_dev | rms r corrected | max\\|J_hat - J\\| (Hz) | rms J (Hz) | within 3 CR | chi2/pt | full rank | withheld pairs rms err vs fresh (per t) | direct SE | pairs in interval |")
            A("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for route in ("numpy", "device"):
                r = t3[route]
                wh = ", ".join(f"{w['rms_err_pairs_vs_fresh']:.1e}" for w in r["withheld"])
                pii = ", ".join(f"{w['pairs_in_interval']:.2f}" for w in r["withheld"])
                A(f"| {route} | {r['max_abs_err_r_raw']:.4f} | {r['max_abs_err_r_corrected']:.4f} | {r['rms_err_r_corrected']:.4f} | {r['max_abs_err_J_hz']:.2f} | {r['rms_err_J_hz']:.2f} | "
                  f"{r['frac_J_within_3cr']:.2f} | {r['chi2_per_point']:.2f} | {r['full_rank']} | {wh} | {r['withheld'][0]['direct_se']:.1e} | {pii} |")
            A("")
            A(f"Device split of the last duration run (direct circuits, post-processed): {t3['device']['split']}. "
              "On the device the raw polarisations are the encoded ones times the device polarisation (flips compose); dividing by "
              "rho_dev from the pi/8 bare run restores the encoded values. The couplings are read from the modulation of the "
              "trajectories and need no correction.")
            A("")
        if "P4" in res:
            A("### P4 Two-condition sensing on the device")
            A("")
            t4 = res["P4"]
            A(f"Condition B = A + {t4['delta_r']} on sites {t4['sites']}.")
            A("")
            A("| theta | detected sites (95% bootstrap) | max err of Delta r on the sites | max \\|Delta r_hat\\| off the sites | LLR accuracy per batch size |")
            A("|---|---|---|---|---|")
            for a, t in t4.items():
                if not isinstance(t, dict) or "theta" not in t:
                    continue
                A(f"| {a} | {t['detected_sites']} | {t['delta_err_max_on_sites']:.4f} | {t['delta_err_max_off_sites']:.4f} | {t['classification_accuracy']} |")
            A("")
        if "P5" in res:
            A("### P5 Restore the geometry (per-candidate maximum likelihood on P2 device samples)")
            A("")
            for a, t in res["P5"].items():
                if not isinstance(t, dict) or "rows" not in t:
                    continue
                A(f"theta = {a}: winner `{t['winner']}` (true geometry wins: {t['true_wins']}); smallest excess NLL of a wrong candidate {t['min_excess_nll_of_wrong']:.1f} nats.")
                A("")
                A("| candidate | edges | excess NLL (nats) |")
                A("|---|---|---|")
                for r in sorted(t["rows"], key=lambda r: r["excess_nll"]):
                    A(f"| {r['candidate']} | {r['n_edges']} | {r['excess_nll']:.1f} |")
                A("")
        if "P6" in res:
            A("### P6 Moment-level mitigation on the pi/8 bare run")
            A("")
            A("| \\|S\\| | count | bias raw | rms raw | bias mitigated | rms mitigated | rms ideal size | mean amplification 1/prod rho_dev | direct SE |")
            A("|---|---|---|---|---|---|---|---|---|")
            for k, t in res["P6"].items():
                A(f"| {k} | {t['count']} | {t['bias_raw']:+.4f} | {t['rms_raw']:.4f} | {t['bias_mitigated']:+.4f} | {t['rms_mitigated']:.4f} | {t['rms_ideal_size']:.4f} | {t['amplification_mean']:.2f} | {t['direct_se']:.4f} |")
            A("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("wrote", os.path.relpath(path, ROOT), flush=True)


def make_figures(state):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for name, res in state.items():
        if "P2" in res:
            fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
            for a, t in res["P2"]["by_angle"].items():
                ax[0].scatter(t["q_star"], t["q_hat"], label=a, s=18)
                u = t["untrained"]
                ax[2].scatter([2, 3, 4], [u["pairs"]["rms_err_vs_fresh"], u["triples3"]["rms_err_vs_fresh"], u["connected4"]["rms_err_vs_fresh"]], label=a)
            lim = [0, 0.2]
            ax[0].plot(lim, lim, "k:"); ax[0].set_xlabel("encoded q*"); ax[0].set_ylabel("restored q_hat"); ax[0].legend()
            angs = list(res["P2"]["by_angle"])
            ax[1].bar(angs, [res["P2"]["by_angle"][a]["max_abs_err_q"] for a in angs], label="max |q_hat - q*|")
            ax[1].plot(angs, [res["P2"]["by_angle"][a]["hoeffding_half_width_max"] for a in angs], "r_", ms=20, label="Hoeffding")
            ax[1].set_ylabel("error"); ax[1].legend()
            ax[2].axhline(res["P2"]["by_angle"][angs[0]]["untrained"]["pairs"]["direct_se"], color="k", ls=":", label="direct SE")
            ax[2].set_yscale("log"); ax[2].set_xlabel("|S|"); ax[2].set_ylabel("rms error of untrained parity"); ax[2].legend()
            fig.suptitle(f"{name}: P2 encode and restore a spectrum"); fig.tight_layout()
            fig.savefig(os.path.join(OUT, f"fig_e24_{name}_P2.png"), dpi=130); plt.close(fig)
        if "P3" in res:
            t3 = res["P3"]
            fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
            for route, col in (("numpy", "C0"), ("device", "C3")):
                r = t3[route]
                rc, rl, rh = (np.array(r[k]) for k in ("r_hat_corrected", "r_lo_corrected", "r_hi_corrected"))
                jc, jl, jh = (np.array(r[k]) for k in ("J_hat_hz", "J_lo_hz", "J_hi_hz"))
                ax[0].errorbar(t3["r_enc"], rc, yerr=[np.clip(rc - rl, 0, None), np.clip(rh - rc, 0, None)], fmt="o", color=col, label=route, ms=4)
                ax[1].errorbar(t3["J_enc_hz"], jc, yerr=[np.clip(jc - jl, 0, None), np.clip(jh - jc, 0, None)], fmt="o", color=col, label=route, ms=4)
            ax[0].plot([0, 0.32], [0, 0.32], "k:"); ax[0].set_xlabel("encoded r"); ax[0].set_ylabel("restored r (device: / rho_dev)"); ax[0].legend()
            ax[1].plot([2, 13], [2, 13], "k:"); ax[1].set_xlabel("encoded J (Hz)"); ax[1].set_ylabel("restored J (Hz)"); ax[1].legend()
            fig.suptitle(f"{name}: P3 encode and restore a register"); fig.tight_layout()
            fig.savefig(os.path.join(OUT, f"fig_e24_{name}_P3.png"), dpi=130); plt.close(fig)
        if "P5" in res:
            angs = [a for a in res["P5"] if isinstance(res["P5"][a], dict) and "rows" in res["P5"][a]]
            if angs:
                fig, ax = plt.subplots(1, len(angs), figsize=(5 * len(angs), 3.6), squeeze=False)
                for i, a in enumerate(angs):
                    rows = sorted(res["P5"][a]["rows"], key=lambda r: r["excess_nll"])
                    ax[0, i].barh([r["candidate"] for r in rows], [max(r["excess_nll"], 0.5) for r in rows])
                    ax[0, i].set_xscale("log"); ax[0, i].set_xlabel("excess NLL (nats)"); ax[0, i].set_title(f"theta = {a}"); ax[0, i].tick_params(axis="y", labelsize=6)
                fig.suptitle(f"{name}: P5 restore the geometry"); fig.tight_layout()
                fig.savefig(os.path.join(OUT, f"fig_e24_{name}_P5.png"), dpi=130); plt.close(fig)


def main(argv):
    cfgp = os.path.join(ROOT, "configs", "e24.yaml")
    parts = None
    report_only = False
    smoke = False
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--part":
            parts = argv[i + 1].split(",")
            i += 1
        elif a == "--report-only":
            report_only = True
        elif a == "--smoke":
            smoke = True
        else:
            cfgp = a
        i += 1
    with open(cfgp, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    parts = parts or ["P1", "P2", "P3", "P4", "P5", "P6"]
    os.makedirs(OUT, exist_ok=True)
    state = {}
    for name in cfg["backends"]:
        fn = f"e24_{name}.json"
        if os.path.exists(os.path.join(OUT, fn)):
            state[name] = jload(fn)
    if not report_only:
        for name in cfg["backends"]:
            try:
                run_backend(name, cfg, parts, smoke, state)
            except Exception as e:  # record and continue with the next backend
                import traceback
                traceback.print_exc()
                state.setdefault(name, {"backend": name})["error"] = repr(e)
                jdump(state[name], f"e24_{name}.json")
    write_report(state, cfg, os.path.join(OUT, "REPORT.md"))
    make_figures(state)
    with open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8") as f:
        import qiskit, qiskit_aer, qiskit_ibm_runtime
        json.dump({"generated": datetime.now(timezone.utc).isoformat(), "config": cfg, "parts": parts, "smoke": smoke,
                   "numpy": np.__version__, "qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__,
                   "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__}, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
