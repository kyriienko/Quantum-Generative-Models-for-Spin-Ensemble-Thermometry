"""E41: mutual information between two halves of the model output.

A mixture of R product distributions carries at most log2(R) bits between any
two parts of the register.  This script computes that mutual information for
the model on the circuits of the main grid: the split into the first and the
second half of the qubits, and the largest of five random balanced splits.
Writes results/e41/cutinfo.npz.

    python experiments/e41_cutinfo.py
"""
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from iqpgibbs import hardness as hd  # noqa: E402
from iqpgibbs import spoof as sp  # noqa: E402
from experiments.e41_spoofers import build  # noqa: E402

FAMS = {"L1": (12, 14, 16, 18, 20, 22, 24), "R3": (12, 16, 20, 24), "R5": (12, 14, 16, 18, 20, 22, 24),
        "R8": (16, 20, 24), "R12": (16, 20, 24)}
QS = (0.0, 0.05)


def info(p, n, left):
    """I(left; rest) in bits.  Bit j of the index is qubit j."""
    left = list(left)
    right = [j for j in range(n) if j not in left]
    T = p.reshape((2,) * n)  # axis a is qubit n - 1 - a
    T = T.transpose([n - 1 - j for j in left] + [n - 1 - j for j in right])
    P = T.reshape(1 << len(left), 1 << len(right))
    return (sp.entropy(P.sum(1)) + sp.entropy(P.sum(0)) - sp.entropy(p)) / hd.LOG2


SAVE = ROOT / "results" / "e41" / "cutinfo.npz"
out = dict(np.load(SAVE)) if SAVE.exists() else {}  # resume: finished circuits are kept
for fam, sizes in FAMS.items():
    for n in sizes:
        for idx in range(3):
            if all(f"{fam}/n{n}/i{idx}/q{q:g}" in out for q in QS):
                continue
            rng = np.random.default_rng(np.random.SeedSequence([zlib.crc32(fam.encode()), n, 200, idx]))
            spec = build(fam, n, 0.2, rng)
            c = hd.spectrum(hd.base_distribution(spec))
            r2 = np.random.default_rng([n, idx, 7])
            splits = [list(range(n // 2))] + [list(r2.permutation(n)[: n // 2]) for _ in range(5)]
            for q in QS:
                p = hd.project(hd.from_spectrum(c * hd.thermal_factor(q, n)))
                v = [info(p, n, s) for s in splits]
                out[f"{fam}/n{n}/i{idx}/q{q:g}"] = np.array(v)
            print(fam, n, idx, np.round(out[f"{fam}/n{n}/i{idx}/q0"], 3), np.round(out[f"{fam}/n{n}/i{idx}/q0.05"], 3), flush=True)
            np.savez_compressed(SAVE, **out)
