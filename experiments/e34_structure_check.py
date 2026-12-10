"""E34: structure check and table of the flagged-circuit analysis.  Exact states, 12 to 20 physical qubits.  Writes results/e34/e34.json.

Run from the project root:  python experiments/e34_structure_check.py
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

OUT = os.path.join("results", "e34")
QS = (0.02, 0.05, 0.10)
INST = 5


def logical_spec(n, rng, lo=0.2, hi=0.7):
    g = hd.random_regular(n, 3, rng)
    th = rng.uniform(lo, hi, len(g.edges)) * rng.choice([-1, 1], len(g.edges))
    ph = rng.uniform(lo, hi, n) * rng.choice([-1, 1], n)
    return from_graph(g, th, ph)


def structure(terms, n, designed, rng, direct=False):
    """Items 1, 2 and 4 of section 1 for one circuit."""
    p0 = ck.base_distribution(terms, n)
    K = ck.span(ck.symmetry_basis(terms, n))
    c = hd.spectrum(p0)
    unit = ck.unit_parities(p0)
    q = rng.uniform(0.02, 0.10, n)
    P = ck.direct_thermal(terms, n, q) if direct else ck.thermal(p0, q, n)
    m = hd.spectrum(P)
    want = hd.thermal_factor(q, n)
    Ka = np.array(K)
    rest = np.ones(1 << n, bool)
    rest[Ka] = False
    return dict(n=n, dim_designed=designed, dim_found=int(np.log2(len(K))),
                K_equals_unit_parities=bool(K == unit),
                min_c_on_K=float(c[Ka].min()),
                max_abs_c_off_K=float(np.abs(c[rest]).max()),
                max_err_check_parity=float(np.abs(m[Ka] - want[Ka]).max()),
                singles_with_c_1=int(sum(abs(abs(c[1 << j]) - 1) < 1e-9 for j in range(n))),
                thermal_by="direct mixture" if direct else "convolution")


def fanout_identity(n_l, r, rng):
    """U = H^n D_enc H^n equals F (H D_L H on the first qubit of each block) F as matrices,
    F = CNOTs from the first qubit of each block to the others."""
    spec = logical_spec(n_l, rng) if n_l >= 4 else from_graph(
        type("G", (), dict(n=n_l, edges=[(i, j) for i in range(n_l) for j in range(i + 1, n_l)], name="k"))(),
        rng.uniform(0.2, 0.7, n_l * (n_l - 1) // 2), rng.uniform(0.2, 0.7, n_l))
    terms, n = ck.repetition_terms(spec, r)
    N = 1 << n
    Hn = np.array([[1.0]])
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for _ in range(n):
        Hn = np.kron(Hn, h)
    U_enc = Hn @ np.diag(np.exp(1j * ck.phase(terms, n))) @ Hn
    lay = ck.repetition_layout(n_l, r)
    x = np.arange(N)
    fx = x.copy()
    for b in lay:
        for j in b[1:]:
            fx ^= ((x >> b[0]) & 1) << j
    F = np.zeros((N, N))
    F[fx, x] = 1
    # logical circuit on the first qubits: terms on those qubits only
    lt = [(sum(1 << lay[k][0] for k in range(n_l) if (mask >> k) & 1), a) for mask, a in ck.terms_from_spec(spec)]
    reps = sum(1 << b[0] for b in lay)
    A = np.exp(1j * ck.phase(lt, n))
    # H on first qubits only: build by Kronecker (qubit 0 is the least significant bit)
    Hr = np.array([[1.0]])
    for j in reversed(range(n)):
        Hr = np.kron(Hr, h if (reps >> j) & 1 else np.eye(2))
    U_fan = F @ Hr @ np.diag(A) @ Hr @ F
    return dict(n_logical=n_l, r=r, max_abs_difference=float(np.abs(U_enc - U_fan).max()))


def detection_rows(kind, n_l_or_blocks, size, rng):
    rows = []
    if kind == "repetition":
        spec = logical_spec(n_l_or_blocks, rng)
        terms, n = ck.repetition_terms(spec, size)
        lay = ck.repetition_layout(n_l_or_blocks, size)
        pl = hd.base_distribution(spec)
        nl = spec.n
    else:
        terms, n = ck.parity_block_terms(n_l_or_blocks, size, rng)
        lay = ck.parity_block_layout(n_l_or_blocks, size)
        nl = n_l_or_blocks * (size - 1)
        pl = None
    p0 = ck.base_distribution(terms, n)
    k0, dec0 = ck.decode(p0, n, lay, kind)
    if pl is None:
        pl = dec0
    for q in QS:
        P = ck.thermal(p0, q, n)
        kept, dec = ck.decode(P, n, lay, kind)
        kf, res = ck.flip_statistics(np.full(n, q), lay, kind)
        row = dict(kind=kind, n=n, n_logical=nl, block=size, q=q, kept=kept, kept_formula=kf,
                   kept_at_q0=k0, tv_decoded_q0_vs_logical=hd.tv(dec0, pl),
                   tv_kept_vs_ideal=hd.tv(dec, pl), flip_pattern_given_kept=res,
                   tv_unencoded_vs_ideal=hd.tv(ck.thermal(pl, q, nl), pl))
        if kind == "repetition" and size >= 3:
            _, maj = ck.decode(P, n, lay, kind, "majority")
            row["tv_majority_vs_ideal"] = hd.tv(maj, pl)
        rows.append(row)
    return rows


def pair_formula(rng):
    """r = 3: (1 - 2 q_i)^2 = m_ij m_ik / m_jk from exact check parities."""
    spec = logical_spec(4, rng)
    terms, n = ck.repetition_terms(spec, 3)
    q = rng.uniform(0.02, 0.2, n)
    m = hd.spectrum(ck.thermal(ck.base_distribution(terms, n), q, n))
    err = 0.0
    for b in ck.repetition_layout(4, 3):
        for i, j, k in ((b[0], b[1], b[2]), (b[1], b[0], b[2]), (b[2], b[0], b[1])):
            est = 0.5 * (1 - np.sqrt(m[(1 << i) | (1 << j)] * m[(1 << i) | (1 << k)] / m[(1 << j) | (1 << k)]))
            err = max(err, abs(est - q[i]))
    return dict(max_abs_error_q=float(err))


def table_100():
    rows = []
    for name, lay, kind in (("dimers", ck.repetition_layout(50, 2), "repetition"),
                            ("blocks of 4", ck.parity_block_layout(25, 4), "parity"),
                            ("repetition r=3 (99 qubits)", ck.repetition_layout(33, 3), "repetition")):
        for q in QS:
            n = sum(len(b) for b in lay)
            kept, _ = ck.flip_statistics(np.full(n, q), lay, kind)
            _, per_block = ck.flip_statistics(np.full(len(lay[0]), q), lay[:1], kind)
            rows.append(dict(code=name, q=q, kept=kept, residual_per_block=per_block))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(34)
    res = dict(structure=[], fanout=[], detection=[])
    cases = [("dimers", "repetition", 6, 2), ("dimers", "repetition", 8, 2), ("dimers", "repetition", 10, 2),
             ("repetition r=3", "repetition", 4, 3), ("repetition r=3", "repetition", 6, 3),
             ("blocks of 4", "parity", 3, 4), ("blocks of 4", "parity", 4, 4), ("blocks of 4", "parity", 5, 4),
             ("global parity", "global", 11, 0), ("global parity", "global", 15, 0)]
    for name, kind, a, size in cases:
        for inst in range(INST):
            if kind == "repetition":
                terms, n = ck.repetition_terms(logical_spec(a, rng), size)
                designed = n - a
            elif kind == "parity":
                terms, n = ck.parity_block_terms(a, size, rng)
                designed = a
            else:
                # 3-regular needs an even number of logical qubits
                spec = logical_spec(a + 1, rng)
                terms, n = ck.global_parity_terms(spec)
                designed = 1
            row = structure(terms, n, designed, rng, direct=(n <= 12 and inst == 0))
            row.update(family=name, instance=inst)
            res["structure"].append(row)
        print(f"{name:16s} n={n:2d} done  ({time.time() - t0:.0f} s)", flush=True)
    # an idle qubit added to a two-body circuit: the only single qubit with c = 1
    spec = logical_spec(10, rng)
    terms = ck.terms_from_spec(spec)
    c = hd.spectrum(ck.base_distribution(terms, 11))
    res["idle_qubit"] = dict(singles_with_c_1=[j for j in range(11) if abs(abs(c[1 << j]) - 1) < 1e-9],
                             largest_other_single=float(np.abs([c[1 << j] for j in range(10)]).max()))
    res["fanout"] = [fanout_identity(3, 2, rng), fanout_identity(2, 3, rng), fanout_identity(4, 2, rng)]
    for kind, a, size in (("repetition", 8, 2), ("repetition", 10, 2), ("repetition", 6, 3),
                          ("parity", 4, 4), ("parity", 5, 4)):
        for inst in range(3):
            for r in detection_rows(kind, a, size, rng):
                r["instance"] = inst
                res["detection"].append(r)
        print(f"detection {kind} {a}x{size} done  ({time.time() - t0:.0f} s)", flush=True)
    res["pair_formula_r3"] = pair_formula(rng)
    res["table_100_qubits"] = table_100()
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(OUT, "e34.json"), "w"), indent=1)

    S = res["structure"]
    print("\nstructure: all dims as designed:", all(r["dim_designed"] == r["dim_found"] for r in S),
          "| K = unit parities:", all(r["K_equals_unit_parities"] for r in S),
          "| max check-parity error:", max(r["max_err_check_parity"] for r in S),
          "| largest |c| off K:", max(r["max_abs_c_off_K"] for r in S),
          "| singles with c=1:", sum(r["singles_with_c_1"] for r in S))
    print("idle:", res["idle_qubit"])
    print("fanout:", res["fanout"])
    print("pair formula:", res["pair_formula_r3"])
    for r in res["detection"]:
        if r["instance"] == 0:
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()})
    for r in res["table_100_qubits"]:
        print(r)


if __name__ == "__main__":
    main()
