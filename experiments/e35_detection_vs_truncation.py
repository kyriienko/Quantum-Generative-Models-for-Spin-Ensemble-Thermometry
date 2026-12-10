"""E35: does detection restore the cost of the truncation samplers?

E34 showed that the kept samples of an encoded circuit at occupation q follow the logical
circuit with independent residual flips per logical qubit at rate

    q_eff = q^r / ((1 - q)^r + q^r)        (repetition with r qubits per block).

The opponent may work on the logical circuit directly, so its task is the logical
distribution at q_eff.  This script therefore needs logical states only, 8 to 20 qubits.
For each logical circuit and each temperature it finds the smallest number K* of Fourier
coefficients (largest first, any order) and the smallest degree l* whose projected
truncation is within total variation 0.1 or 0.2 of the target.

Logical circuits: random 4-regular graphs, edge angles pi/8 (30 % disorder, random signs),
vertex phases in [pi/16, 3pi/16] with random signs.  No visibility constraint, since
learning uses the checks.

Run from the project root:  python experiments/e35_detection_vs_truncation.py
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import hardness as hd  # noqa: E402
from iqpgibbs.circuit import from_graph  # noqa: E402

OUT = os.path.join("results", "e35")
SIZES = {8: 10, 10: 10, 12: 10, 14: 10, 16: 10, 18: 5, 20: 3}
QS = (0.02, 0.05, 0.10)
THR = (0.1, 0.2)


def q_eff(q, r):
    return q ** r / ((1 - q) ** r + q ** r)


def logical_spec(n, rng):
    g = hd.random_regular(n, 4, rng)
    ne = len(g.edges)
    th = (np.pi / 8) * (1 + 0.3 * rng.uniform(-1, 1, ne)) * rng.choice([-1, 1], ne)
    ph = rng.uniform(np.pi / 16, 3 * np.pi / 16, n) * rng.choice([-1, 1], n)
    return from_graph(g, th, ph)


def targets():
    t = [("ideal", 0.0, 0.0)]
    for q in QS:
        t.append(("no code", q, q))
        t.append(("dimers kept", q, q_eff(q, 2)))
        t.append(("r=3 kept", q, q_eff(q, 3)))
    return t


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "e35.json")
    rows = json.load(open(path))["rows"] if os.path.exists(path) else []
    done = {(r["n"], r["instance"]) for r in rows}
    t0 = time.time()
    for n, inst_n in SIZES.items():
        w = hd.popcount(n)
        for inst in range(inst_n):
            if (n, inst) in done:
                continue
            rng = np.random.default_rng([35, n, inst])
            spec = logical_spec(n, rng)
            c = hd.spectrum(hd.base_distribution(spec))
            vis = np.abs(c[[1 << j for j in range(n)]])
            for name, q, qe in targets():
                m = c * hd.thermal_factor(qe, n)
                p = hd.from_spectrum(m)
                sp = hd.SparseTruncation(m, p)
                cur = sp.curve()
                ld = hd.lowdegree_curve(m, w, n, p)
                row = dict(n=n, instance=inst, target=name, q=q, q_eff=qe,
                           tv_uniform=float(cur[0]), collision=float((p ** 2).sum() * (1 << n)),
                           vis_median=float(np.median(vis)))
                for thr in THR:
                    row[f"Kstar_{thr:g}"] = int(sp.kstar(cur, thr))
                    row[f"lstar_{thr:g}"] = int(hd.first_below(ld, thr))
                rows.append(row)
            json.dump(dict(rows=rows), open(path, "w"))
            print(f"n={n} instance {inst} done ({time.time() - t0:.0f} s)", flush=True)

    print("\nmedian log2 K* at total variation 0.1 (and 0.2); l* at 0.1")
    names = [(t[0], t[1]) for t in targets()]
    print("target            q    " + "  ".join(f"n={n:<10d}" for n in SIZES))
    for name, q in names:
        cells = []
        for n in SIZES:
            sel = [r for r in rows if r["n"] == n and r["target"] == name and r["q"] == q]
            a = np.median([np.log2(r["Kstar_0.1"]) for r in sel])
            b = np.median([np.log2(r["Kstar_0.2"]) for r in sel])
            l_ = np.median([r["lstar_0.1"] for r in sel])
            cells.append(f"{a:4.1f} ({b:4.1f}) {l_:2.0f}")
        print(f"{name:14s} {q:5.2f}   " + "  ".join(cells))
    for n in SIZES:
        sel = [r for r in rows if r["n"] == n and r["target"] == "ideal"]
        print(f"n={n}: median logical visibility {np.median([r['vis_median'] for r in sel]):.3f}, "
              f"collision 2^n sum p^2 = {np.median([r['collision'] for r in sel]):.2f}")


if __name__ == "__main__":
    main()
