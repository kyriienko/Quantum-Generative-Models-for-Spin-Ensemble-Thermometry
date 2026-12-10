"""E41 check: does a mixture with 10,000 components improve on 1,000 with a long fit?

The first circuit of the family (idx = 0 of the main grid), orders up to 10,
32,000 steps, batch 2048, as in e41_convergence.py but with R components.
One npz per (family, n, q, R) in results/e41/components; finished files are skipped.

    python experiments/e41_components.py R5 20 0.05 10000
"""
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iqpgibbs import hardness as hd  # noqa: E402
from iqpgibbs import spoof as sp  # noqa: E402
from experiments.e41_spoofers import build  # noqa: E402

fam, n, q, R = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
STEPS, BATCH, K = 32000, 2048, 10
OUT = ROOT / "results" / "e41" / "components"
OUT.mkdir(parents=True, exist_ok=True)
path = OUT / f"{fam}_n{n}_q{q:g}_R{R}.npz"
if path.exists():
    print("exists", path.name)
    sys.exit(0)
torch.set_num_threads(4)
rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(fam.encode()), n, 200, 0]))
spec = build(fam, n, 0.2, rng)
w = hd.popcount(n)
c = hd.spectrum(hd.base_distribution(spec))
p = hd.project(hd.from_spectrum(c * hd.thermal_factor(q, n)))
m = hd.spectrum(p)
idx1 = [1 << j for j in range(n)]
t0 = time.perf_counter()
mix, trace = sp.fit_mixture(n, lambda masks: m[masks], K, R, m1=m[idx1], steps=STEPS, batch=BATCH, seed=0)
dt = time.perf_counter() - t0
sc = sp.score(p, mix.distribution(), n, w, m)
out = dict(family=fam, n=n, q=q, R=R, steps=STEPS, batch=BATCH, seconds=dt, loss_trace=trace, **sc)
tmp = path.with_suffix(".tmp.npz")
np.savez_compressed(tmp, **out)
os.replace(tmp, path)
print(f"{fam} n={n} q={q:g} R={R} TV={sc['tv']:.4f} KL/n={sc['kl_bits_per_qubit']:.5f} {dt:.0f}s", flush=True)
