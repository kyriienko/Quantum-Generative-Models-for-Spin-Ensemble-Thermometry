"""E40: flags on a lattice circuit with Clifford entanglers.

Logical circuit: square lattice, entangling angle pi/4 on every edge (CZ type), vertex
phases -k pi/8 with k uniform in {0,1,2,3}.  This is the gate content of the lattice
family behind the second construction of Rajakumar and Watson (without their fixed
boundary qubits).  Every qubit gets r - 1 flags.

Samples are drawn from the structure verified exactly in E34: a logical sample, repeated
on its block, with independent flips on all physical qubits.  This needs the logical
state only, so 20 logical (60 to 80 physical) qubits are possible.

Measured: (1) what single qubits and the bare logical circuit reveal about the spectrum,
(2) the occupations from the flag parities, (3) majority decoding against the bound
[4 q (1 - q)]^(r/2), (4) the consistency statistic for r = 4, with independent flips and
with an added correlated double flip inside a block.

Run from the project root:  python experiments/e40_flagged_clifford_lattice.py
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from iqpgibbs import hardness as hd  # noqa: E402

OUT = os.path.join("results", "e40")
SHOTS = (10_000, 100_000)
RANGES = {"0.02-0.10": (0.02, 0.10), "0.05-0.20": (0.05, 0.20)}
SIZES = ((3, 3), (4, 4), (4, 5))


def logical(w, L, rng):
    th_h = np.full((L - 1, w), np.pi / 4)
    th_v = np.full((L, w - 1), np.pi / 4)
    phi = -rng.integers(0, 4, (L, w)) * np.pi / 8
    return hd.lattice_spec(w, L, th_h, th_v, phi)


def draw(pl, nl, r, q, M, rng, pair_corr=0.0):
    """M physical samples as a bool array [M, nl, r]; q has shape [nl, r]."""
    t = rng.choice(len(pl), size=M, p=pl)
    bits = ((t[:, None] >> np.arange(nl)[None, :]) & 1).astype(bool)
    x = np.repeat(bits[:, :, None], r, axis=2)
    x ^= rng.random((M, nl, r)) < q[None]
    if pair_corr:
        both = rng.random((M, nl)) < pair_corr      # flips qubits 0 and 1 of a block together
        x[:, :, 0] ^= both
        x[:, :, 1] ^= both
    return x, bits


def pair_parity(s, i, j):
    return (s[:, :, i] * s[:, :, j]).mean(axis=0)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = dict(learning=[], logical=[], decoding=[], consistency=[])
    for (w, L) in SIZES:
        for inst in range(3):
            rng = np.random.default_rng([40, w, L, inst])
            spec = logical(w, L, rng)
            nl = spec.n
            pl = np.clip(hd.base_distribution(spec), 0, None)
            pl /= pl.sum()
            c = hd.spectrum(pl)
            wts = hd.popcount(nl)
            low = (wts >= 1) & (wts <= 3)
            res["logical"].append(dict(w=w, L=L, instance=inst, n_logical=nl,
                                       max_abs_c_single=float(np.abs(c[wts == 1]).max()),
                                       nonzero_parities_up_to_order_3=int((np.abs(c[low]) > 1e-9).sum()),
                                       parities_up_to_order_3=int(low.sum()),
                                       collision=float((pl ** 2).sum() * (1 << nl)),
                                       tv_uniform=float(0.5 * np.abs(pl - 1.0 / (1 << nl)).sum())))
            for rname, (lo, hi) in RANGES.items():
                r = 3
                q = rng.uniform(lo, hi, (nl, r))
                for M in SHOTS:
                    x, bits = draw(pl, nl, r, q, M, rng)
                    s = 1.0 - 2.0 * x
                    m01, m02, m12 = pair_parity(s, 0, 1), pair_parity(s, 0, 2), pair_parity(s, 1, 2)
                    est = np.zeros((nl, r))
                    with np.errstate(invalid="ignore"):
                        est[:, 0] = 0.5 * (1 - np.sqrt(m01 * m02 / m12))
                        est[:, 1] = 0.5 * (1 - np.sqrt(m01 * m12 / m02))
                        est[:, 2] = 0.5 * (1 - np.sqrt(m02 * m12 / m01))
                    err = np.abs(est - q)
                    single = np.abs(s.mean(axis=0))
                    res["learning"].append(dict(w=w, L=L, instance=inst, n_physical=nl * r, q_range=rname, shots=M,
                                                median_err=float(np.nanmedian(err)), max_err=float(np.nanmax(err)),
                                                sum_err=float(np.nansum(err)), failed=int(np.isnan(est).sum()),
                                                max_abs_single_average=float(single.max()),
                                                noise_level=float(1 / np.sqrt(M))))
            for qv in (0.05, 0.10, 0.20):
                for r in (3, 5, 7, 9):
                    M = 100_000
                    x, bits = draw(pl, nl, r, np.full((nl, r), qv), M, rng)
                    wrong = ((x.sum(axis=2) * 2 > r) != bits)
                    res["decoding"].append(dict(w=w, L=L, instance=inst, q=qv, r=r,
                                                block_failure=float(wrong.mean()),
                                                bound=float((4 * qv * (1 - qv)) ** (r / 2)),
                                                shots_with_failure=float(wrong.any(axis=1).mean())))
            # four qubits per block: m01 m23 = m02 m13 if the flips are independent
            for corr in (0.0, 0.003, 0.01):
                r, M = 4, 100_000
                q = rng.uniform(0.02, 0.10, (nl, r))
                x, _ = draw(pl, nl, r, q, M, rng, pair_corr=corr)
                s = 1.0 - 2.0 * x
                d = pair_parity(s, 0, 1) * pair_parity(s, 2, 3) - pair_parity(s, 0, 2) * pair_parity(s, 1, 3)
                res["consistency"].append(dict(w=w, L=L, instance=inst, pair_corr=corr, shots=M, blocks=nl,
                                               mean_stat=float(d.mean()),
                                               sd_over_blocks=float(d.std(ddof=1)),
                                               z=float(d.mean() / (d.std(ddof=1) / np.sqrt(nl)))))
        print(f"{w}x{L} done ({time.time() - t0:.0f} s)", flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(os.path.join(OUT, "e40.json"), "w"), indent=1)

    med = lambda v: float(np.median(v))
    print("\nlogical circuit (no flags)")
    for r_ in res["logical"]:
        if r_["instance"] == 0:
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r_.items()})
    print("\nlearning from flags (r = 3)")
    for (w, L) in SIZES:
        for rname in RANGES:
            for M in SHOTS:
                s = [r_ for r_ in res["learning"] if (r_["w"], r_["L"], r_["q_range"], r_["shots"]) == (w, L, rname, M)]
                print(f"{w}x{L} ({s[0]['n_physical']} qubits) q {rname} M={M}: median err {med([r_['median_err'] for r_ in s]):.4f} "
                      f"max {max(r_['max_err'] for r_ in s):.4f} sum {med([r_['sum_err'] for r_ in s]):.3f} "
                      f"failed {sum(r_['failed'] for r_ in s)} | max |single average| "
                      f"{max(r_['max_abs_single_average'] for r_ in s):.4f} (noise {s[0]['noise_level']:.4f})")
    print("\nmajority decoding, 4x5 logical")
    for qv in (0.05, 0.10, 0.20):
        for r in (3, 5, 7, 9):
            s = [r_ for r_ in res["decoding"] if (r_["w"], r_["L"], r_["q"], r_["r"]) == (4, 5, qv, r)]
            print(f"q={qv} r={r}: block failure {med([r_['block_failure'] for r_ in s]):.2e} bound {s[0]['bound']:.2e} "
                  f"shots with a failure {med([r_['shots_with_failure'] for r_ in s]):.4f}")
    print("\nconsistency statistic (r = 4), mean over blocks and z")
    for corr in (0.0, 0.003, 0.01):
        s = [r_ for r_ in res["consistency"] if r_["pair_corr"] == corr]
        print(f"pair correlation {corr}: " + ", ".join(f"{r_['w']}x{r_['L']}: {r_['mean_stat']:+.4f} (z {r_['z']:+.1f})" for r_ in s))


if __name__ == "__main__":
    main()
