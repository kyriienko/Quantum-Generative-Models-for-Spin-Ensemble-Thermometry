"""E41: moment-matching spoofers against the thermal IQP model.

For each circuit and occupation the exact model distribution is compared with
classical samplers built from its low-order parities: a mixture of product
distributions and bounded-parent Bayesian networks (after arXiv:2612.00529),
next to the surrogates of E26.  One npz per instance in results/e41/inst,
written as it finishes, so the run can be stopped and resumed.

    python experiments/e41_spoofers.py --sizes 12 14 16 18 20 --procs 14
    python experiments/e41_spoofers.py --sizes 24 --procs 5
    python experiments/e41_spoofers.py --budget 16 20 --threads 8
    python experiments/e41_spoofers.py --herding 16 20
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from iqpgibbs import hardness as hd  # noqa: E402
from iqpgibbs import spoof as sp  # noqa: E402

OUT = ROOT / "results" / "e41"
INST = OUT / "inst"

FAMILIES = {"L1": True, "C1b": True, "R3": True, "R5": True, "SP3": False,
            "R8": True, "R12": True}  # R8, R12: added 3 Dec, run at n = 16, 20, 24 only
DEFAULT_FAMILIES = ("L1", "C1b", "R3", "R5", "SP3")
Q_VALUES = (0.0, 0.02, 0.05, 0.10)
BN_K = (2, 4, 8, 12)
# (tag, K_fit, R, heavy)
MIX_MAIN = (("mixK6_R1000", 6, 1000, False), ("mixK10_R1000", 10, 1000, False),
            ("mixK10_R100", 10, 100, False), ("mixK10_R1000_heavy", 10, 1000, True))
if os.environ.get("E41_FAST"):  # only the main mixture (used for R8, R12 on 3 Dec)
    MIX_MAIN = MIX_MAIN[1:2]
MIX_BUDGET = tuple((f"mixK10_R{R}", 10, R, False) for R in (10, 100, 1000, 10000))
SIGMA2 = (1.0, 0.25, 0.0625)  # in units of n
STEPS, BATCH = 2000, 2048


def build(family, n, target, rng):
    if family == "SP3":
        return hd.sparse_family_spec(n, 3.0, rng)
    if family == "L1":
        g = hd.compact_square(n)
    elif family == "C1b":
        g = hd.with_chords(hd.compact_square(n), max(1, round(n / 4)), rng)
    else:
        g = hd.random_regular(n, int(family[1:]), rng)
    return hd.disordered_spec(g, target, rng)[0]


def task_name(family, n, target, idx, mode):
    t = "na" if target is None else f"{target:g}"
    return f"{mode}_{family}_n{n}_t{t}_i{idx:02d}"


def add_scores(out, key, p, s, n, w, m):
    sc = sp.score(p, s, n, w, m)
    for k, v in sc.items():
        out[f"{key}/{k}"] = v
    for s2 in SIGMA2:
        out[f"{key}/mmd2_s{s2:g}n"] = sp.mmd2_from_delta(sc["d2_by_order"], n, s2 * n)
    out[f"{key}/Mrej_xeb"] = hd.rejection_samples(p, s, n)
    return sc


def analyse(spec, mixes, steps=STEPS, batch=BATCH, seed=0, qs=Q_VALUES):
    n = spec.n
    N = 1 << n
    w = hd.popcount(n)
    c = hd.spectrum(hd.base_distribution(spec))
    idx1 = [1 << j for j in range(n)]
    out = dict(n=n, n_edges=len(spec.edges), c1=c[idx1])
    for q in qs:
        tag = f"q{q:g}"
        p = hd.project(hd.from_spectrum(c * hd.thermal_factor(q, n)))
        m = hd.spectrum(p)
        target = lambda masks, m=m: m[masks]  # noqa: E731
        out[f"{tag}/H_bits_per_qubit"] = sp.entropy(p) / hd.LOG2 / n
        out[f"{tag}/W_by_order"] = np.bincount(w, weights=m * m, minlength=n + 1)
        mmax = np.zeros(n + 1)
        np.maximum.at(mmax, w, np.abs(m))
        out[f"{tag}/mmax_by_order"] = mmax

        # reference surrogates of E26
        ref = {"uniform": np.full(N, 1.0 / N),
               "indep": hd.project(hd.from_spectrum(hd._product_spectrum(m[idx1], n)))}
        for ell in (2, 4):
            ref[f"deg{ell}"] = hd.project(hd.from_spectrum(np.where(w <= ell, m, 0.0)))
        ref["topn3"] = hd.SparseTruncation(m, p).dist(min(n ** 3, N))
        for name, s in ref.items():
            add_scores(out, f"{tag}/{name}", p, s, n, w, m)
        del ref

        # Bayesian networks: three orders, the one with the lowest cross-entropy
        # (computable from marginals alone) is the spoofer's choice
        orders = {"chowliu": sp.chow_liu_order(n, target),
                  "bfs": sp.graph_bfs_order(n, spec.edges),
                  "natural": list(range(n))}
        nets = {name: sp.fit_bayesnet(n, target, o, [k for k in BN_K if k < n])
                for name, o in orders.items()}
        for k in BN_K:
            if k >= n:
                continue
            ce = {name: nets[name][k].cross_entropy for name in orders}
            best = min(ce, key=ce.get)
            out[f"{tag}/bn{k}/order"] = best
            out[f"{tag}/bn{k}/ce_bits_per_qubit"] = ce[best] / hd.LOG2 / n
            add_scores(out, f"{tag}/bn{k}", p, nets[best][k].distribution(), n, w, m)
        del nets

        # mixtures of products (not at q = 0.02, to save time)
        for mtag, K, R, heavy in (() if q == 0.02 else mixes):
            if heavy and q != 0.05:  # the variant with heavy parities only at q = 0.05
                continue
            extra = None
            if heavy:
                cand = np.nonzero(w > K)[0]
                if cand.size:
                    top = cand[np.argsort(-np.abs(m[cand]), kind="stable")[: n ** 3]]
                    extra = top.astype(np.int64)
            t0 = time.perf_counter()
            mix, trace = sp.fit_mixture(n, target, min(K, n), R, m1=m[idx1], steps=steps,
                                        batch=batch, seed=seed, extra=extra)
            out[f"{tag}/{mtag}/fit_seconds"] = time.perf_counter() - t0
            out[f"{tag}/{mtag}/loss_trace"] = trace
            add_scores(out, f"{tag}/{mtag}", p, mix.distribution(), n, w, m)
    return out


def run_task(task):
    family, n, target, idx, mode, threads = task
    import torch

    torch.set_num_threads(threads)
    path = INST / (task_name(family, n, target, idx, mode) + ".npz")
    if path.exists():
        return path.name, 0.0
    # same seeds as E26, so the circuits coincide with its instances
    seed = [zlib.crc32(family.encode()), n, int(round(1000 * (target or 0))), idx]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    t0 = time.perf_counter()
    spec = build(family, n, target, rng)
    if mode == "main":
        out = analyse(spec, MIX_MAIN, seed=idx)
    else:
        out = analyse(spec, MIX_BUDGET if n <= 20 else MIX_BUDGET[:3],
                      seed=idx, qs=(0.0, 0.05))
    dt = time.perf_counter() - t0
    out.update(family=family, target=np.nan if target is None else target, idx=idx, seconds=dt,
               edges=np.array(spec.edges), theta=np.array(spec.theta), phi=np.array(spec.phi))
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return path.name, dt


def herding_runs(sizes):
    """CF Theorem 1 at small n: MMD falls, total variation does not."""
    rows = {}
    for n in sizes:
        rng = np.random.default_rng([n, 41])
        spec = build("R5", n, 0.2, rng)
        c = hd.spectrum(hd.base_distribution(spec))
        for q in (0.0, 0.05):
            p = hd.project(hd.from_spectrum(c * hd.thermal_factor(q, n)))
            m = hd.spectrum(p)
            for cc in (1.0, 0.25):
                for eps in (0.3, 0.1):
                    k = min(n, int(np.ceil(2.0 / (cc * eps ** 2))))
                    L = int(np.ceil(16.0 / eps ** 2))
                    xs, hist = sp.herding(m, n, cc * n, k, L)
                    s = sp.list_distribution(xs, n)
                    key = f"n{n}/q{q:g}/c{cc:g}/eps{eps:g}"
                    rows[key + "/hist"] = hist
                    rows[key + "/tv"] = hd.tv(p, s)
                    rows[key + "/k"] = k
                    rows[key + "/L"] = L
                    rows[key + "/distinct"] = len(set(xs))
                    print(f"{key}: k={k} L={L} distinct={len(set(xs))} "
                          f"MMD={np.sqrt(hist[-1, 1]):.4f} TV={rows[key + '/tv']:.4f}", flush=True)
    np.savez_compressed(OUT / "herding.npz", **rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="*", default=[])
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--families", nargs="*", default=list(DEFAULT_FAMILIES))
    ap.add_argument("--targets", type=float, nargs="*", default=[0.2])
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--budget", type=int, nargs="*", default=[])
    ap.add_argument("--herding", type=int, nargs="*", default=[])
    a = ap.parse_args()
    INST.mkdir(parents=True, exist_ok=True)
    ts = []
    for n in a.sizes:
        for fam in a.families:
            for tg in (a.targets if FAMILIES[fam] else (None,)):
                ts += [(fam, n, tg, i, "main", a.threads) for i in range(a.instances)]
    for n in a.budget:
        for fam in ("L1", "R5"):
            ts += [(fam, n, 0.2, i, "budget", a.threads) for i in range(2)]
    if ts:
        print(f"{len(ts)} instances, {a.procs} processes", flush=True)
        t0 = time.perf_counter()
        with Pool(a.procs) as pool:
            for done, (name, dt) in enumerate(pool.imap_unordered(run_task, ts, chunksize=1), 1):
                print(f"[{done}/{len(ts)}] {name} {dt:.0f}s  elapsed {time.perf_counter() - t0:.0f}s",
                      flush=True)
    if a.herding:
        herding_runs(a.herding)
