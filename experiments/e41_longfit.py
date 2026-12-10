"""E41: converged mixture of products, and the correlations across a half cut.

The mixtures of the main grid use 2,000 steps and are under-fitted
(results/e41/REPORT.md, Section 2.3).  Here: 32,000 steps, 1,000 components,
orders up to 10, on the circuits of the main grid.  Also stored: the mutual
information between two halves of the model output, and the fit time.
One npz per circuit in results/e41/longfit.

    python experiments/e41_longfit.py --procs 6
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

OUT = ROOT / "results" / "e41" / "longfit"
QS = (0.0, 0.05)
STEPS, BATCH, R, K = 32000, 2048, 1000, 10


def half_cut_information(p, n, edges):
    """Mutual information (bits) between the first n/2 qubits and the rest, and
    the same for the best of 20 random balanced splits is not searched: the
    natural split is a column cut on the lattice and arbitrary on random graphs."""
    h = n // 2
    P = p.reshape(1 << (n - h), 1 << h)  # row: high bits, column: low bits
    return (sp.entropy(P.sum(0)) + sp.entropy(P.sum(1)) - sp.entropy(p)) / hd.LOG2


def run(task):
    fam, n, idx = task
    import torch

    torch.set_num_threads(1)
    path = OUT / f"{fam}_n{n}_i{idx:02d}.npz"
    if path.exists():
        return path.name, 0.0
    rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(fam.encode()), n, 200, idx]))
    spec = build(fam, n, 0.2, rng)
    w = hd.popcount(n)
    c = hd.spectrum(hd.base_distribution(spec))
    idx1 = [1 << j for j in range(n)]
    out = dict(family=fam, n=n, idx=idx, cut_edges=sum((a < n // 2) != (b < n // 2) for a, b in spec.edges))
    t00 = time.perf_counter()
    for q in QS:
        tag = f"q{q:g}"
        p = hd.project(hd.from_spectrum(c * hd.thermal_factor(q, n)))
        m = hd.spectrum(p)
        out[f"{tag}/half_cut_information_bits"] = half_cut_information(p, n, spec.edges)
        t0 = time.perf_counter()
        mix, trace = sp.fit_mixture(n, lambda masks, m=m: m[masks], K, R, m1=m[idx1],
                                    steps=STEPS, batch=BATCH, seed=idx)
        out[f"{tag}/fit_seconds"] = time.perf_counter() - t0
        sc = sp.score(p, mix.distribution(), n, w, m)
        for k, v in sc.items():
            out[f"{tag}/{k}"] = v
        out[f"{tag}/loss_trace"] = trace
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return path.name, time.perf_counter() - t00


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=["L1", "R5", "R12"])
    ap.add_argument("--sizes", type=int, nargs="*", default=[16, 20, 24])
    ap.add_argument("--instances", type=int, default=3)
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ts = [(f, n, i) for n in a.sizes for f in a.families for i in range(a.instances)]
    with Pool(a.procs) as pool:
        for name, dt in pool.imap_unordered(run, ts, chunksize=1):
            print(name, f"{dt:.0f}s", flush=True)
