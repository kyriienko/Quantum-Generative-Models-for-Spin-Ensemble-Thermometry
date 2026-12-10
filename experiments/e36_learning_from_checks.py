"""E36: occupations learned from check parities with a finite number of shots.

Encoded circuits with thermal input, shots drawn from the exact distribution.  Three
estimators of the occupations of the physical qubits:

  checks    r = 3:  (1 - 2 q_i)^2 = m_ij m_ik / m_jk  (needs no knowledge of the circuit)
  mixed     r = 2:  (1 - 2 q_i)^2 = m_ij <Z_i> / <Z_j>  (needs no knowledge of the circuit)
  singles   q_i = (1 - <Z_i> / C_a) / 2 with the exact logical coefficient C_a (the
            closed form of the paper, applied to the encoded circuit)

Logical angle scale theta0 from pi/16 to pi/4 (30 % disorder, random signs), so the
logical visibility goes from large to nearly zero.

Run from the project root:  python experiments/e36_learning_from_checks.py
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import checks as ck  # noqa: E402
from iqpgibbs import hardness as hd  # noqa: E402
from iqpgibbs.circuit import from_graph  # noqa: E402

OUT = os.path.join("results", "e36")
SCALES = {"pi/16": np.pi / 16, "pi/8": np.pi / 8, "3pi/16": 3 * np.pi / 16, "pi/4": np.pi / 4}
SHOTS = (10_000, 100_000, 1_000_000)
INST, DRAWS = 5, 3
CASES = (("r3", 6, 3), ("dimers", 10, 2))


def logical_spec(n, theta0, rng):
    g = hd.random_regular(n, 3, rng)
    ne = len(g.edges)
    th = theta0 * (1 + 0.3 * rng.uniform(-1, 1, ne)) * rng.choice([-1, 1], ne)
    ph = theta0 * (1 + 0.3 * rng.uniform(-1, 1, n)) * rng.choice([-1, 1], n)
    return from_graph(g, th, ph)


def bit(j):
    return 1 << j


def estimate(m, lay, C, r):
    """Occupation estimates from the empirical spectrum ``m``; nan where a square root
    of a negative number would be needed."""
    n = sum(len(b) for b in lay)
    est = {k: np.full(n, np.nan) for k in ("checks", "singles")}
    with np.errstate(invalid="ignore", divide="ignore"):
        for a, b in enumerate(lay):
            for i in b:
                est["singles"][i] = 0.5 * (1 - m[bit(i)] / C[a])
            if r == 3:
                for i, j, k in ((b[0], b[1], b[2]), (b[1], b[0], b[2]), (b[2], b[0], b[1])):
                    v = m[bit(i) | bit(j)] * m[bit(i) | bit(k)] / m[bit(j) | bit(k)]
                    est["checks"][i] = 0.5 * (1 - np.sqrt(v)) if v > 0 else np.nan
            else:
                i, j = b
                for x, y in ((i, j), (j, i)):
                    v = m[bit(i) | bit(j)] * m[bit(x)] / m[bit(y)]
                    est["checks"][x] = 0.5 * (1 - np.sqrt(v)) if v > 0 else np.nan
    return est


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(36)
    rows = []
    for name, n_l, r in CASES:
        lay = ck.repetition_layout(n_l, r)
        for sname, th0 in SCALES.items():
            for inst in range(INST):
                spec = logical_spec(n_l, th0, rng)
                C = hd.spectrum(hd.base_distribution(spec))[[1 << a for a in range(n_l)]]
                terms, n = ck.repetition_terms(spec, r)
                q = rng.uniform(0.02, 0.10, n)
                P = ck.thermal(ck.base_distribution(terms, n), q, n)
                P = np.clip(P, 0, None)
                P /= P.sum()
                pair_true = np.array([np.prod(1 - 2 * q[b[:2]]) for b in lay])
                for M in SHOTS:
                    for d in range(DRAWS):
                        cnt = rng.multinomial(M, P).astype(float) / M
                        m = hd.spectrum(cnt)
                        est = estimate(m, lay, C, r)
                        pair = np.array([m[bit(b[0]) | bit(b[1])] for b in lay])
                        row = dict(case=name, n=n, n_logical=n_l, r=r, scale=sname, instance=inst, shots=M, draw=d,
                                   C_abs_min=float(np.abs(C).min()), C_abs_median=float(np.median(np.abs(C))),
                                   pair_product_err=float(np.median(np.abs(pair - pair_true))))
                        for k, e in est.items():
                            err = np.abs(e - q)
                            row[f"{k}_median_err"] = float(np.nanmedian(err)) if np.isfinite(err).any() else None
                            row[f"{k}_max_err"] = float(np.nanmax(err)) if np.isfinite(err).any() else None
                            row[f"{k}_failed"] = int(np.isnan(e).sum())
                        rows.append(row)
            print(f"{name} {sname} done ({time.time() - t0:.0f} s)", flush=True)
    json.dump(dict(rows=rows, seconds=time.time() - t0), open(os.path.join(OUT, "e36.json"), "w"), indent=1)

    def med(sel, key):
        v = [r_[key] for r_ in sel if r_[key] is not None]
        return float(np.median(v)) if v else float("nan")

    print("\ncase   scale   |C| median  shots   checks med/max err (failed)   singles med/max err   pair-product err")
    for name, _, _ in CASES:
        for sname in SCALES:
            for M in SHOTS:
                sel = [r_ for r_ in rows if r_["case"] == name and r_["scale"] == sname and r_["shots"] == M]
                print(f"{name:6s} {sname:7s} {med(sel, 'C_abs_median'):8.4f}  {M:8d}  "
                      f"{med(sel, 'checks_median_err'):.4f} / {med(sel, 'checks_max_err'):.4f} ({sum(r_['checks_failed'] for r_ in sel)})   "
                      f"{med(sel, 'singles_median_err'):.4f} / {med(sel, 'singles_max_err'):.4f}   {med(sel, 'pair_product_err'):.5f}")


if __name__ == "__main__":
    main()
