"""E28: what a matrix-product simulator pays at 20 to 100 qubits.

Part A (``--scale``): exact entropy and bond dimension along the best ordering
found, from the cut edges alone, for n = 20, 30, 40, 60, 100.
Part B (``--validate``): at n = 16, 18, 20, truncate the exact state to bond
dimension chi and measure the total variation of the sampled distribution, to
tie the bond-dimension numbers of part A to a sampling error.

    python experiments/e28_mps_cost.py --timing
    python experiments/e28_mps_cost.py --scale --validate --procs 8
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from iqpgibbs import hardness as hd  # noqa: E402
from e26_hardness_scaling import build  # noqa: E402

OUT = ROOT / "results" / "e28"
FAMS = [("L1", 0.2), ("L1", 0.05), ("C1b", 0.2), ("C1b", 0.05), ("C1c", 0.2), ("C1c", 0.05),
        ("R3", 0.2), ("R3", 0.05), ("R4", 0.2), ("R4", 0.05), ("R5", 0.2), ("R5", 0.05),
        ("R6", 0.2), ("R6", 0.05), ("SP3cap", None)]
SIZES = [20, 30, 40, 60, 100]
MAX_SIDE = 12


def _rng(fam, tg, n, i, salt):
    return np.random.default_rng([zlib.crc32(fam.encode()), int(1000 * (tg or 0)), n, i, salt])


def scale_task(task):
    fam, tg, n, i = task
    rng = _rng(fam, tg, n, i, 28)
    t0 = time.perf_counter()
    spec, meta = build(fam, n, tg, rng)
    row = dict(family=fam, target=tg, n=n, idx=i, theta0=meta["theta0"])
    row.update(hd.learning_cost(hd.visibilities(spec), n))
    row.update(hd.graph_cost(spec))
    m = hd.mps_cost(spec, seed=i, max_side=MAX_SIDE)
    m.pop("order")
    row.update({f"mps_{k}": v for k, v in m.items()})
    A = hd.best_bisection(spec, seed=i)
    b = hd.cut_spectrum_stats(spec, A, max_side=MAX_SIDE)
    row.update({f"bis_{k}": v for k, v in b.items()})
    row["seconds"] = time.perf_counter() - t0
    return row


def validate_task(task):
    fam, tg, n, i = task
    rng = _rng(fam, tg, n, i, 29)
    spec, _ = build(fam, n, tg, rng)
    order = hd.search_ordering(spec, seed=i)
    psi = hd.plus_state_tensor(spec).reshape(-1)
    a = psi.copy()
    hd.fwht_inplace(a)
    p = (a.real ** 2 + a.imag ** 2) / (1 << n)
    m = hd.mps_cost(spec, seed=i)
    row = dict(family=fam, target=tg, n=n, idx=i, S=m["S"], log2_chi_1e2=m["log2_chi_0.01"],
               log2_chi_1e3=m["log2_chi_0.001"], log2_rank=m["log2_rank"], chis=[], tv=[], disc=[])
    for e in range(0, 13):
        chi = 1 << e
        t, disc = hd.tt_truncate(psi, n, order, chi)
        hd.fwht_inplace(t)
        pt = (t.real ** 2 + t.imag ** 2) / (1 << n)
        row["chis"].append(chi)
        row["tv"].append(hd.tv(p, pt))
        row["disc"].append(disc)
        if disc < 1e-13:
            break
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--scale", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.timing:
        for n in SIZES:
            for fam, tg in (("R6", 0.05), ("C1c", 0.2)):
                r = scale_task((fam, tg, n, 0))
                print(f"scale n={n:3d} {fam:4s} {r['seconds']:7.1f}s S={r['mps_S']:.2f} "
                      f"bound={r['mps_bound_max']:.2f} exact={r['mps_exact']} side={r['mps_largest_side']} "
                      f"log2chi={r['mps_log2_chi_0.001']:.1f} tw={r['treewidth_ub']}", flush=True)
        t0 = time.perf_counter()
        r = validate_task(("R6", 0.05, 20, 0))
        print(f"validate n=20 R6 {time.perf_counter() - t0:.1f}s tv={np.round(r['tv'], 3)}", flush=True)
    with Pool(a.procs) as pool:
        if a.scale:
            ts = [(f, t, n, i) for n in SIZES for f, t in FAMS for i in range(a.instances)]
            rows = []
            for k, r in enumerate(pool.imap_unordered(scale_task, ts)):
                rows.append(r)
                if (k + 1) % 100 == 0:
                    print(f"scale {k + 1}/{len(ts)}", flush=True)
                    (OUT / "scale.json").write_text(json.dumps(rows, default=float))
            (OUT / "scale.json").write_text(json.dumps(rows, default=float))
        if a.validate:
            vf = [("L1", 0.2), ("C1c", 0.2), ("R4", 0.2), ("R6", 0.2), ("R6", 0.05), ("SP3cap", None)]
            ts = [(f, t, n, i) for n in (16, 18, 20) for f, t in vf for i in range(5)]
            rows = list(pool.imap_unordered(validate_task, ts))
            (OUT / "validate.json").write_text(json.dumps(rows, default=float))
            print("validate done", len(rows), flush=True)
