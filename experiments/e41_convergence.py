"""E41 check: does the mixture of products improve with longer optimisation?

One instance per family (the idx = 0 circuit of the main grid), n = 20, q = 0.05,
K_fit = 10, R = 1000.  Writes results/e41/convergence_{family}.npz.

    python experiments/e41_convergence.py R5        (n = 20, four settings)
    python experiments/e41_convergence.py R5 24     (other sizes: 32,000 steps only)
"""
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

fam, q = sys.argv[1], 0.05
n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
torch.set_num_threads(4)
rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(fam.encode()), n, 200, 0]))
spec = build(fam, n, 0.2, rng)
w = hd.popcount(n)
c = hd.spectrum(hd.base_distribution(spec))
p = hd.project(hd.from_spectrum(c * hd.thermal_factor(q, n)))
m = hd.spectrum(p)
idx1 = [1 << j for j in range(n)]
out = {}
GRID = ((2000, 2048), (8000, 2048), (32000, 2048), (8000, 16384)) if n == 20 else ((32000, 2048),)
for steps, batch in GRID:
    t0 = time.perf_counter()
    mix, trace = sp.fit_mixture(n, lambda masks: m[masks], 10, 1000, m1=m[idx1],
                                steps=steps, batch=batch, seed=0)
    dt = time.perf_counter() - t0
    sc = sp.score(p, mix.distribution(), n, w, m)
    key = f"s{steps}_b{batch}"
    out[key + "/tv"] = sc["tv"]
    out[key + "/kl_bits_per_qubit"] = sc["kl_bits_per_qubit"]
    out[key + "/d2_by_order"] = sc["d2_by_order"]
    out[key + "/dmax_by_order"] = sc["dmax_by_order"]
    out[key + "/seconds"] = dt
    out[key + "/loss_trace"] = trace
    print(fam, n, key, f"TV={sc['tv']:.4f} KL/n={sc['kl_bits_per_qubit']:.5f} "
          f"dmax(4)={sc['dmax_by_order'][4]:.4f} {dt:.0f}s", flush=True)
    np.savez_compressed(ROOT / "results" / "e41" / (f"convergence_{fam}.npz" if n == 20 else f"convergence_{fam}_n{n}.npz"), **out)
