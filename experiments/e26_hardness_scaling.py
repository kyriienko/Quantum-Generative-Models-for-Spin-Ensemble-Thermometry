"""E26: cost drivers of classical samplers against size.

One npz per instance in results/e26/inst, written as it finishes, so the run can
be stopped and resumed.  Examples:

    python experiments/e26_hardness_scaling.py --timing
    python experiments/e26_hardness_scaling.py --sizes 8 10 12 14 16 18 20 --procs 8
    python experiments/e26_hardness_scaling.py --graph-only 40 100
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

from iqpgibbs import hardness as hd  # noqa: E402

OUT = ROOT / "results" / "e26"
INST = OUT / "inst"

TARGETS = (0.2, 0.05)
# family tag -> needs a visibility target
FAMILIES = {
    "L0": True, "L1": True, "HOLES": True, "HEX": True,
    "C1a": True, "C1b": True, "C1c": True,
    "R3": True, "R4": True, "R5": True, "R6": True,
    "SP2.5": False, "SP3": False, "SP3cap": False,
}
CHORDS = {"C1a": 8, "C1b": 4, "C1c": 2}  # k = n / value


def build(family, n, target, rng):
    """Return (spec, meta) for one instance."""
    meta = {}
    if family.startswith("SP"):
        gamma = 2.5 if family == "SP2.5" else 3.0
        cap = 6 if family == "SP3cap" else None
        spec = hd.sparse_family_spec(n, gamma, rng, cap=cap)
        return spec, dict(theta0=np.pi / 8, reached=True)
    if family in ("L0", "L1"):
        g = hd.compact_square(n)
    elif family == "HOLES":
        g = hd.square_with_holes(n, rng)
    elif family == "HEX":
        g = hd.heavy_hex_patch(n)
    elif family in CHORDS:
        g = hd.with_chords(hd.compact_square(n), max(1, round(n / CHORDS[family])), rng)
    elif family.startswith("R"):
        g = hd.random_regular(n, int(family[1:]), rng)
    else:
        raise ValueError(family)
    spec, t0, reached = hd.disordered_spec(g, target, rng, uniform=(family == "L0"))
    return spec, dict(theta0=t0, reached=reached)


def task_name(family, n, target, idx):
    t = "na" if target is None else f"{target:g}"
    return f"{family}_n{n}_t{t}_i{idx:02d}"


def run_task(task):
    family, n, target, idx, entangle = task
    path = INST / (task_name(family, n, target, idx) + ".npz")
    if path.exists():
        return path.name, 0.0, True
    seed = [zlib.crc32(family.encode()), n, int(round(1000 * (target or 0))), idx]
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    t0 = time.perf_counter()
    spec, meta = build(family, n, target, rng)
    out = hd.analyse(spec, rng, entangle=entangle)
    dt = time.perf_counter() - t0
    out.update(family=family, target=np.nan if target is None else target, idx=idx,
               seconds=dt, edges=np.array(spec.edges), theta=np.array(spec.theta),
               phi=np.array(spec.phi), **meta)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return path.name, dt, False


def tasks_for(sizes, instances, families, n20_instances=None, entangle=True):
    ts = []
    for n in sizes:
        for fam in families:
            targets = TARGETS if FAMILIES[fam] else (None,)
            for tg in targets:
                k = 1 if fam in ("L0", "HEX") and False else instances
                if fam == "L0":
                    k = 1
                elif n >= 20 and n20_instances is not None:
                    k = n20_instances
                for i in range(k):
                    ts.append((fam, n, tg, i, entangle))
    return ts


def timing(sizes):
    INST.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in sizes:
        for fam, tg in (("R4", 0.2), ("C1b", 0.05)):
            rng = np.random.default_rng([n, 99])
            spec, _ = build(fam, n, tg, rng)
            t0 = time.perf_counter()
            hd.analyse(spec, rng)
            dt = time.perf_counter() - t0
            rows.append((n, fam, dt))
            print(f"n={n:2d} {fam:4s} {dt:8.2f} s", flush=True)
    (OUT / "timing.json").write_text(json.dumps(rows))


def graph_only(sizes, instances=10):
    """Graph-level cost at sizes where no state is formed (families with a
    visibility target, target by target)."""
    rows = []
    hd._COMPACT.update({40: (6, 7), 100: (10, 10)})
    hd._HOLES.update({40: (7, 7), 100: (10, 12)})
    for n in sizes:
        for fam in FAMILIES:
            if fam == "HEX":
                continue
            for tg in (TARGETS if FAMILIES[fam] else (None,)):
                for i in range(1 if fam == "L0" else instances):
                    rng = np.random.default_rng([zlib.crc32(fam.encode()), n, i, 7])
                    spec, meta = build(fam, n, tg, rng)
                    row = dict(family=fam, n=n, target=tg, idx=i, **meta,
                               **hd.learning_cost(hd.visibilities(spec), n), **hd.graph_cost(spec))
                    rows.append(row)
        print("graph-only", n, "done", flush=True)
    (OUT / "graph_only.json").write_text(json.dumps(rows, default=float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--timing-sizes", type=int, nargs="*", default=[8, 10, 12, 14, 16, 18, 20])
    ap.add_argument("--sizes", type=int, nargs="*", default=[])
    ap.add_argument("--instances", type=int, default=20)
    ap.add_argument("--n20-instances", type=int, default=10)
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--graph-only", type=int, nargs="*", default=[])
    a = ap.parse_args()
    INST.mkdir(parents=True, exist_ok=True)
    if a.timing:
        timing(a.timing_sizes)
    if a.graph_only:
        graph_only(a.graph_only)
    if a.sizes:
        ts = tasks_for(a.sizes, a.instances, a.families, a.n20_instances)
        print(f"{len(ts)} instances, {a.procs} processes", flush=True)
        t0 = time.perf_counter()
        done = 0
        with Pool(a.procs) as pool:
            for name, dt, skipped in pool.imap_unordered(run_task, ts, chunksize=1):
                done += 1
                if done % 50 == 0 or dt > 60:
                    print(f"[{done}/{len(ts)}] {name} {dt:.1f}s  elapsed {time.perf_counter() - t0:.0f}s",
                          flush=True)
        print(f"finished in {time.perf_counter() - t0:.0f} s", flush=True)
