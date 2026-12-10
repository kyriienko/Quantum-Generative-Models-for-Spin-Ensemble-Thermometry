"""E41 low occupation: converged mixture of products at small q (cross-check of
the network spoofer of e41_lowq.py).  32,000 steps, 1,000 components, orders
up to 10.  One npz per (circuit, q) in results/e41/lowq_mix.

    python experiments/e41_lowq_mix.py --sizes 20 --procs 9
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

OUT = ROOT / "results" / "e41" / "lowq_mix"
STEPS, BATCH, R, K = 32000, 2048, 1000, 10


def run(task):
    fam, n, idx, q = task
    import torch

    torch.set_num_threads(1)
    path = OUT / f"{fam}_n{n}_i{idx:02d}_u{q:g}.npz"
    if path.exists():
        return path.name, 0.0
    rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(fam.encode()), n, 200, idx]))
    spec = build(fam, n, 0.2, rng)
    w = hd.popcount(n)
    c = hd.spectrum(hd.base_distribution(spec))
    idx1 = [1 << j for j in range(n)]
    p = hd.project(hd.from_spectrum(c * hd.thermal_factor(q, n)))
    m = hd.spectrum(p)
    t0 = time.perf_counter()
    mix, trace = sp.fit_mixture(n, lambda masks: m[masks], K, R, m1=m[idx1],
                                steps=STEPS, batch=BATCH, seed=idx)
    out = dict(family=fam, n=n, idx=idx, q=q, fit_seconds=time.perf_counter() - t0, loss_trace=trace)
    out.update(sp.score(p, mix.distribution(), n, w, m))
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return path.name, out["fit_seconds"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=["L1", "R5", "R12"])
    ap.add_argument("--sizes", type=int, nargs="*", default=[20])
    ap.add_argument("--instances", type=int, default=1)
    ap.add_argument("--qs", type=float, nargs="*", default=[0.005, 0.01, 0.02])
    ap.add_argument("--procs", type=int, default=9)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ts = [(f, n, i, q) for n in a.sizes for i in range(a.instances) for f in a.families for q in a.qs]
    with Pool(a.procs) as pool:
        for name, dt in pool.imap_unordered(run, ts, chunksize=1):
            print(name, f"{dt:.0f}s", flush=True)
