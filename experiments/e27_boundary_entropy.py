"""E27: entanglement of the boundary state in a column sweep with measurement.

Square lattice of width w, swept along its length; the surviving column state
is what a sweep simulator stores.  If its entropy along the column saturates
with w the lattice is easy for that method at any size; if it grows in
proportion to w it is not.

    python experiments/e27_boundary_entropy.py --timing
    python experiments/e27_boundary_entropy.py --procs 8
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from iqpgibbs import hardness as hd  # noqa: E402

OUT = ROOT / "results" / "e27"
ANGLES = [1 / 16, 3 / 32, 1 / 8, 5 / 32, 3 / 16, 7 / 32, 1 / 4]  # theta0 / pi
WIDTHS = [4, 6, 8, 10, 12, 14, 16, 18, 20]
L, BURN = 24, 8


def n_traj(w):
    return 12 if w <= 14 else (6 if w <= 18 else 3)


def task(t):
    kind, a, w, i = t
    rng = np.random.default_rng([int(a * 320), w, i, 0 if kind == "uniform" else 1])
    th0 = a * np.pi
    if kind == "uniform":
        th_h = np.full((L - 1, w), th0)
        th_v = np.full((L, w - 1), th0)
        phi = np.full((L, w), np.pi / 8)
    else:
        th_h = th0 * (1 + 0.3 * rng.uniform(-1, 1, (L - 1, w))) * rng.choice([-1.0, 1.0], (L - 1, w))
        th_v = th0 * (1 + 0.3 * rng.uniform(-1, 1, (L, w - 1))) * rng.choice([-1.0, 1.0], (L, w - 1))
        phi = rng.uniform(np.pi / 16, 3 * np.pi / 16, (L, w)) * rng.choice([-1.0, 1.0], (L, w))
    t0 = time.perf_counter()
    out = hd.boundary_sweep(w, L, th_h, th_v, phi, rng=rng, entropy_from=BURN)
    E = out["entropies"]                      # [columns, cuts]
    chi = []
    for sv in out["mid_spectra"]:
        srt = np.sort(sv)[::-1]
        chi.append(np.log2(np.searchsorted(np.cumsum(srt), 0.99) + 1))
    return dict(kind=kind, a=a, w=w, idx=i, S_mid=float(E[:, w // 2 - 1].mean()),
                S_max=float(E.max(axis=1).mean()), S_mid_cols=E[:, w // 2 - 1].tolist(),
                profile=E.mean(axis=0).tolist(), log2chi_mid=float(np.mean(chi)),
                seconds=time.perf_counter() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--widths", type=int, nargs="*", default=WIDTHS)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.timing:
        for w in (8, 12, 16, 18, 20):
            r = task(("disordered", 1 / 8, w, 0))
            print(f"w={w:2d} {r['seconds']:7.1f}s S_mid={r['S_mid']:.3f} S_max={r['S_max']:.3f}", flush=True)
        sys.exit()
    ts = [(k, ang, w, i) for w in a.widths for k in ("uniform", "disordered") for ang in ANGLES
          for i in range(n_traj(w))]
    print(len(ts), "trajectories", flush=True)
    rows = []
    t0 = time.perf_counter()
    with Pool(a.procs) as pool:
        for j, r in enumerate(pool.imap_unordered(task, ts)):
            rows.append(r)
            if (j + 1) % 100 == 0:
                print(f"{j + 1}/{len(ts)} elapsed {time.perf_counter() - t0:.0f}s", flush=True)
                (OUT / "sweep.json").write_text(json.dumps(rows))
    (OUT / "sweep.json").write_text(json.dumps(rows))
    print(f"finished in {time.perf_counter() - t0:.0f}s", flush=True)
