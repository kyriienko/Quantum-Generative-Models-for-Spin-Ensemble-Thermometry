"""Closed-form points of Fig. 8(c): relative entropy per qubit averaged over
independent training sets of M = 10^4 samples.

The target (lattice, angles, occupations) is that of make_fig3_baselines.py.
16 and 20 qubits: exact relative entropy.  36 and 64 qubits: excess negative
log-likelihood on the held-out strings stored in data/fig3_size_<side>.npz.

    python make_fig3c_average.py [repetitions]

writes data/fig3c_average.npz with, for each size, the values of all
repetitions (in bits per qubit).
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from iqpgibbs import circuit, graphs, sampling, learn, sweep  # noqa: E402

THETA = PHI = math.pi / 8
QLO, QHI, QCLIP = 0.02, 0.13, 1e-4
M = 10_000
LN2 = math.log(2)
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 20


def qhat_of(bits, c):
    return np.clip(0.5 * (1 - (1 - 2 * bits.mean(axis=0)) / c), QCLIP, 0.5)


def exact_size(a, b, q):
    g = graphs.square(a, b)
    spec = circuit.from_graph(g, THETA, PHI)
    ex = sampling.ExactSampler(spec)
    c = learn.base_singletons(spec)
    p = ex.distribution(q)
    vals = []
    for s in range(REPS):
        rng = np.random.default_rng([20261214, g.n, s])
        bits = sampling.unpack_bits(ex.sample(q, M, rng), g.n)
        pm = ex.distribution(qhat_of(bits, c))
        vals.append(float(np.sum(p * (np.log(p) - np.log(pm)))) / g.n / LN2)
    return np.array(vals)


def heldout_size(side):
    old = np.load(os.path.join(HERE, "data", "fig3_size_%d.npz" % side), allow_pickle=True)
    q, held, lp_true = old["q_true"], old["held"], old["logp_true"]
    g = graphs.square(side, side)
    spec = circuit.from_graph(g, THETA, PHI)
    S = sweep.SquareSweep(spec, side, side)
    c = learn.base_singletons(spec)
    vals = []
    for s in range(REPS):
        t0 = time.perf_counter()
        rng = np.random.default_rng([20261214, g.n, s])
        qh = qhat_of(S.sample(q, M, rng), c)
        d = lp_true - S.log_prob(held, qh)
        vals.append(float(np.mean(np.exp(-d) - 1 + d)) / g.n / LN2)   # control variate, as in excess()
        print("  n=%d rep %d: %.3e  (%.0f s)" % (g.n, s, vals[-1], time.perf_counter() - t0), flush=True)
    return np.array(vals)


if __name__ == "__main__":
    out = {}
    q16 = np.load(os.path.join(HERE, "data", "fig3_size_4.npz"), allow_pickle=True)["q_true"]
    q20 = np.load(os.path.join(HERE, "data", "fig3_n20_M10000.npz"), allow_pickle=True)["q_true"]
    out["n16"] = exact_size(4, 4, q16)
    out["n20"] = exact_size(4, 5, q20)
    for k in ("n16", "n20"):
        print(k, "mean %.3e  std %.3e" % (out[k].mean(), out[k].std(ddof=1)), flush=True)
    for side in (6, 8):
        k = "n%d" % (side * side)
        out[k] = heldout_size(side)
        print(k, "mean %.3e  std %.3e" % (out[k].mean(), out[k].std(ddof=1)), flush=True)
        np.savez(os.path.join(HERE, "data", "fig3c_average.npz"), M=M, reps=REPS, **out)
    np.savez(os.path.join(HERE, "data", "fig3c_average.npz"), M=M, reps=REPS, **out)
