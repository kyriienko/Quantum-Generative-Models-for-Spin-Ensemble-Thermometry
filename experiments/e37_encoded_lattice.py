"""E37: the dimer-encoded square lattice at strong logical angles.

The boundary entropy of the sweep simulator on the logical lattice was measured in E27
(widths 4 to 20, uniform and disordered angles); it is read from results/e27/sweep.json.
This script adds what E27 could not say about the encoded circuit:

  1. the samples that pass the checks follow the logical lattice (heterogeneous q);
  2. the entanglement of the encoded state across a cut that splits no dimer equals that
     of the logical state, so a simulator pays for the logical width;
  3. the occupation product of every dimer is learned from its check parity at angles
     where the single-qubit visibility is gone;
  4. how far the logical distribution is from uniform, and its collision number.

Run from the project root:  python experiments/e37_encoded_lattice.py
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import checks as ck  # noqa: E402
from iqpgibbs import hardness as hd  # noqa: E402

OUT = os.path.join("results", "e37")
ANGLES = {"pi/8": 1 / 8, "3pi/16": 3 / 16, "7pi/32": 7 / 32, "pi/4": 1 / 4}
INST = 5
SHOTS = (10_000, 100_000)


def lattice(w, L, a, rng):
    th0 = a * np.pi
    th_h = th0 * (1 + 0.3 * rng.uniform(-1, 1, (L - 1, w))) * rng.choice([-1.0, 1.0], (L - 1, w))
    th_v = th0 * (1 + 0.3 * rng.uniform(-1, 1, (L, w - 1))) * rng.choice([-1.0, 1.0], (L, w - 1))
    phi = rng.uniform(np.pi / 16, 3 * np.pi / 16, (L, w)) * rng.choice([-1.0, 1.0], (L, w))
    return hd.lattice_spec(w, L, th_h, th_v, phi)


def entropy(amp, n, k):
    """Entropy (bits) between the first k qubits and the rest (qubit 0 = lowest bit)."""
    sv = np.linalg.svd(amp.reshape(1 << (n - k), 1 << k), compute_uv=False) ** 2
    sv = sv[sv > 1e-15]
    sv /= sv.sum()
    return float(-(sv * np.log2(sv)).sum())


def encoded_case(w, L, a, rng):
    spec = lattice(w, L, a, rng)
    nl = spec.n
    pl = hd.base_distribution(spec)
    terms, n = ck.repetition_terms(spec, 2)
    lay = ck.repetition_layout(nl, 2)
    p0 = ck.base_distribution(terms, n)
    q = rng.uniform(0.02, 0.10, n)
    P = np.clip(ck.thermal(p0, q, n), 0, None)
    P /= P.sum()
    kept, dec = ck.decode(P, n, lay, "repetition")
    qe = np.array([q[b[0]] * q[b[1]] / ((1 - q[b[0]]) * (1 - q[b[1]]) + q[b[0]] * q[b[1]]) for b in lay])
    want = ck.thermal(pl, qe, nl)
    # entanglement: logical cut after the first column of the lattice (w logical qubits)
    amp_l = np.exp(1j * ck.phase(ck.terms_from_spec(spec), nl)) / np.sqrt(float(1 << nl))
    amp_p = np.exp(1j * ck.phase(terms, n)) / np.sqrt(float(1 << n))
    cl = hd.spectrum(pl)
    vis = np.abs(cl[[1 << j for j in range(nl)]])
    row = dict(w=w, L=L, n_logical=nl, n_physical=n, kept=kept,
               tv_kept_vs_logical_at_qeff=hd.tv(dec, want),
               S_logical=entropy(amp_l, nl, w), S_encoded=entropy(amp_p, n, 2 * w),
               vis_median=float(np.median(vis)), vis_max=float(vis.max()),
               collision=float((pl ** 2).sum() * (1 << nl)), tv_uniform=float(0.5 * np.abs(pl - 1.0 / (1 << nl)).sum()))
    true = np.array([(1 - 2 * q[b[0]]) * (1 - 2 * q[b[1]]) for b in lay])
    for M in SHOTS:
        m = hd.spectrum(rng.multinomial(M, P).astype(float) / M)
        pair = np.array([m[(1 << b[0]) | (1 << b[1])] for b in lay])
        # mean occupation of the dimer from the check: (1 - 2 qbar)^2 = m_ij
        qbar = 0.5 * (1 - np.sqrt(np.clip(pair, 0, None)))
        qbar_true = 0.5 * (1 - np.sqrt(true))
        single = np.array([0.5 * (1 - m[1 << j] / cl[1 << (j // 2)]) for j in range(n)])
        row[f"pair_err_{M}"] = float(np.median(np.abs(pair - true)))
        row[f"dimer_q_err_{M}"] = float(np.median(np.abs(qbar - qbar_true)))
        row[f"dimer_q_maxerr_{M}"] = float(np.abs(qbar - qbar_true).max())
        row[f"single_q_err_{M}"] = float(np.median(np.abs(single - q)))
    return row


def logical_case(w, L, a, rng):
    spec = lattice(w, L, a, rng)
    pl = hd.base_distribution(spec)
    nl = spec.n
    cl = hd.spectrum(pl)
    vis = np.abs(cl[[1 << j for j in range(nl)]])
    return dict(w=w, L=L, n_logical=nl, vis_median=float(np.median(vis)),
                collision=float((pl ** 2).sum() * (1 << nl)),
                tv_uniform=float(0.5 * np.abs(pl - 1.0 / (1 << nl)).sum()))


def e27_table():
    path = os.path.join("results", "e27", "sweep.json")
    rows = json.load(open(path))
    out = {}
    for name, a in ANGLES.items():
        for w in (4, 6, 8, 10, 12, 16, 20):
            v = [r["S_mid"] for r in rows if r["kind"] == "disordered" and abs(r["a"] - a) < 1e-9 and r["w"] == w]
            if v:
                out[f"{name}|{w}"] = [float(np.mean(v)), float(np.std(v, ddof=1) / np.sqrt(len(v))), len(v)]
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = dict(encoded=[], logical=[], e27_disordered=e27_table())
    for name, a in ANGLES.items():
        for (w, L) in ((3, 3), (2, 5)):
            for inst in range(INST):
                rng = np.random.default_rng([37, int(a * 320), w, L, inst])
                r = encoded_case(w, L, a, rng)
                r.update(angle=name, instance=inst)
                res["encoded"].append(r)
        for (w, L) in ((4, 4), (4, 5)):
            for inst in range(INST):
                rng = np.random.default_rng([37, int(a * 320), w, L, inst, 1])
                r = logical_case(w, L, a, rng)
                r.update(angle=name, instance=inst)
                res["logical"].append(r)
        print(f"{name} done ({time.time() - t0:.0f} s)", flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(OUT, "e37.json"), "w"), indent=1)

    med = lambda sel, k: float(np.median([r[k] for r in sel]))
    mx = lambda sel, k: float(np.max([r[k] for r in sel]))
    print("\nencoded lattices (18 and 20 physical qubits)")
    for name in ANGLES:
        for (w, L) in ((3, 3), (2, 5)):
            s = [r for r in res["encoded"] if r["angle"] == name and r["w"] == w and r["L"] == L]
            print(f"{name:7s} {w}x{L}: max TV kept vs logical {mx(s, 'tv_kept_vs_logical_at_qeff'):.1e} | "
                  f"max |S_enc - S_log| {max(abs(r['S_encoded'] - r['S_logical']) for r in s):.1e} (S {med(s, 'S_logical'):.2f}) | "
                  f"vis {med(s, 'vis_median'):.4f} | dimer q err 1e4: {med(s, 'dimer_q_err_10000'):.4f} (max {mx(s, 'dimer_q_maxerr_10000'):.4f}), "
                  f"1e5: {med(s, 'dimer_q_err_100000'):.4f} | single q err 1e5: {med(s, 'single_q_err_100000'):.3f} | kept {med(s, 'kept'):.2f}")
    print("\nlogical lattices: visibility, collision number 2^n sum p^2, TV to uniform")
    for name in ANGLES:
        for (w, L) in ((3, 3), (4, 4), (4, 5)):
            s = [r for r in (res["encoded"] if (w, L) == (3, 3) else res["logical"]) if r["angle"] == name and r["w"] == w and r["L"] == L]
            print(f"{name:7s} {w}x{L}: vis {med(s, 'vis_median'):.4f}  collision {med(s, 'collision'):.2f}  TV to uniform {med(s, 'tv_uniform'):.3f}")
    print("\nE27, disordered: boundary entropy (bits) by logical width")
    for k, v in res["e27_disordered"].items():
        print(k, f"{v[0]:.2f} +- {v[1]:.2f} ({v[2]})")


if __name__ == "__main__":
    main()
