"""E41, low-occupation extension (4 Dec 2026).

Which occupations keep the Bayesian-network spoofer away from the model?
Same circuits as e41_spoofers.py (same seeds), many occupation profiles:

  u<q>        uniform occupation q
  lam<L>      uniform q = L / n   (fixed mean number of thermal excitations)
  dev<g>      q_j log-uniform in [g/sqrt(6), g*sqrt(6)]  (device-like spread, ratio 6)
  hot<k>      k qubits at 0.10, the others at 0.0025

One npz per (circuit, profile) in results/e41/lowq, written as it finishes.

    python experiments/e41_lowq.py --sizes 16 18 20 22 --procs 14
    python experiments/e41_lowq.py --sizes 24 --procs 6
    python experiments/e41_lowq.py --sizes 20 --families R5 R12 --targets 0.1 0.4 --procs 12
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
from experiments.e41_spoofers import build  # noqa: E402

OUT = ROOT / "results" / "e41" / "lowq"

U_VALUES = (0.0, 0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15)
LAM_VALUES = (0.125, 0.25, 0.5, 1.0, 2.0)
DEV_VALUES = (0.005, 0.01, 0.02, 0.05)
HOT_VALUES = (1, 2, 4, 8)
SPREAD = 6.0
Q_HOT, Q_COLD = 0.10, 0.0025
KMAX = 12
BN_SCORED = (4, 8, 12)


def profiles(short=False):
    if isinstance(short, (list, tuple)):
        return list(short)
    ps = [f"u{q:g}" for q in U_VALUES]
    if not short:
        ps += [f"lam{x:g}" for x in LAM_VALUES] + [f"dev{g:g}" for g in DEV_VALUES]
        ps += [f"hot{k}" for k in HOT_VALUES]
    return ps


def occupations(profile, n, rng):
    if profile.startswith("u"):
        return np.full(n, float(profile[1:]))
    if profile.startswith("lam"):
        return np.full(n, float(profile[3:]) / n)
    if profile.startswith("dev"):
        g = float(profile[3:])
        return g * np.exp(rng.uniform(-0.5, 0.5, n) * np.log(SPREAD))
    if profile.startswith("hot"):
        q = np.full(n, Q_COLD)
        q[rng.choice(n, int(profile[3:]), replace=False)] = Q_HOT
        return q
    raise ValueError(profile)


def circuit_name(family, n, target, idx):
    return f"{family}_n{n}_t{target:g}_i{idx:02d}"


def analyse(spec, c, q, w):
    n = spec.n
    idx1 = [1 << j for j in range(n)]
    p = hd.project(hd.from_spectrum(c * hd.thermal_factor(q, n)))
    m = hd.spectrum(p)
    target = lambda masks: m[masks]  # noqa: E731
    H = sp.entropy(p)
    out = dict(q=q, sum_q=q.sum(), H_bits_per_qubit=H / hd.LOG2 / n,
               W_by_order=np.bincount(w, weights=m * m, minlength=n + 1))

    def add(key, s):
        sc = sp.score(p, s, n, w, m)
        for k in ("tv", "kl_bits_per_qubit", "bhatt", "d2_by_order"):
            out[f"{key}/{k}"] = sc[k]

    add("indep", hd.project(hd.from_spectrum(hd._product_spectrum(m[idx1], n))))
    add("deg4", hd.project(hd.from_spectrum(np.where(w <= 4, m, 0.0))))

    orders = {"chowliu": sp.chow_liu_order(n, target),
              "bfs": sp.graph_bfs_order(n, spec.edges),
              "natural": list(range(n))}
    ks = list(range(1, KMAX + 1))
    nets = {name: sp.fit_bayesnet(n, target, o, ks) for name, o in orders.items()}
    # relative entropy for every number of parents, from the cross-entropy alone
    for name in orders:
        ce = np.array([nets[name][k].cross_entropy for k in ks])
        out[f"klcurve_{name}"] = (ce - H) / hd.LOG2 / n  # bits per qubit, k = 1..KMAX
    for k in BN_SCORED:
        ce = {name: nets[name][k].cross_entropy for name in orders}
        best = min(ce, key=ce.get)
        out[f"bn{k}/order"] = best
        add(f"bn{k}", nets[best][k].distribution())
    return out


def run_task(task):
    family, n, target, idx, short = task
    name = circuit_name(family, n, target, idx)
    todo = [pr for pr in profiles(short) if not (OUT / f"{name}_{pr}.npz").exists()]
    if not todo:
        return name, 0.0
    seed = [zlib.crc32(family.encode()), n, int(round(1000 * target)), idx]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    t0 = time.perf_counter()
    spec = build(family, n, target, rng)
    w = hd.popcount(n)
    c = hd.spectrum(hd.base_distribution(spec))
    for pr in todo:
        t1 = time.perf_counter()
        prng = np.random.default_rng(np.random.SeedSequence(seed + [zlib.crc32(pr.encode())]))
        out = analyse(spec, c, occupations(pr, n, prng), w)
        out.update(family=family, n=n, target=target, idx=idx, profile=pr,
                   seconds=time.perf_counter() - t1, c1=c[[1 << j for j in range(n)]])
        path = OUT / f"{name}_{pr}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **out)
        os.replace(tmp, path)
    return name, time.perf_counter() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--families", nargs="*", default=["L1", "R3", "R5", "R8", "R12"])
    ap.add_argument("--targets", type=float, nargs="*", default=[0.2])
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--short", action="store_true", help="uniform profiles only")
    ap.add_argument("--profiles", nargs="*", default=None, help="explicit list of profiles")
    a = ap.parse_args()
    if a.profiles:
        a.short = tuple(a.profiles)
    OUT.mkdir(parents=True, exist_ok=True)
    # instance by instance, so that one circuit of every family finishes first
    ts = [(fam, n, tg, i, a.short) for n in a.sizes for i in range(a.instances)
          for tg in a.targets for fam in a.families]
    print(f"{len(ts)} circuits, {a.procs} processes", flush=True)
    t0 = time.perf_counter()
    with Pool(a.procs) as pool:
        for done, (name, dt) in enumerate(pool.imap_unordered(run_task, ts, chunksize=1), 1):
            print(f"[{done}/{len(ts)}] {name} {dt:.0f}s  elapsed {time.perf_counter() - t0:.0f}s",
                  flush=True)
