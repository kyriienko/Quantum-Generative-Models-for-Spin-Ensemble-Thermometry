"""Fig. 3: classical spoofers of the trained model.

After Crognaletti et al., arXiv:2612.00529.  The closed-form model is trained on
the same strings as in make_fig3_baselines.py.  A classical sampler is then
fitted to the parities of the trained model, which are known in closed form:

    bn8   Bayesian network, at most 8 parents per qubit
    mix   mixture of 1,000 product distributions, orders up to 10, 32,000 steps

Stored (data/fig3s_*.npz): relative entropy and total variation to the true
target, error of correlations by order, fit time.

    python figure_scripts/make_fig3_spoofers.py --part n20_M10000 --threads 2
    python figure_scripts/make_fig3_spoofers.py --part timing      # alone on the machine
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402
import torch  # noqa: E402
from iqpgibbs import circuit, graphs, sampling, learn, compare  # noqa: E402
from iqpgibbs import spoof as sp  # noqa: E402

THETA = PHI = math.pi / 8
QLO, QHI, QCLIP = 0.02, 0.13, 1e-4
M_GRID = [100, 1_000, 10_000, 100_000, 1_000_000]
M_SIZE = 10_000
BN_K, MIX_R, MIX_K, MIX_STEPS = 8, 1000, 10, 32000


def qhat_of(bits, c):
    return np.clip(0.5 * (1 - (1 - 2 * bits.mean(axis=0)) / c), QCLIP, 0.5)


def setup(side_or_n20, M):
    """Target, training strings and trained occupations, as in make_fig3_baselines.py."""
    if side_or_n20 == "n20":
        g = graphs.square(4, 5)
        rng = np.random.default_rng(20261123)
        spec = circuit.from_graph(g, THETA, PHI)
        q = rng.uniform(QLO, QHI, g.n)
        ex = sampling.ExactSampler(spec)
        xs = ex.sample(q, max(M_GRID), rng)
        bits = sampling.unpack_bits(xs[:M], g.n)
    else:
        g = graphs.square(4, 4)
        rng = np.random.default_rng([20261123, 4])
        spec = circuit.from_graph(g, THETA, PHI)
        q = rng.uniform(QLO, QHI, g.n)
        ex = sampling.ExactSampler(spec)
        bits = sampling.unpack_bits(ex.sample(q, M, rng), g.n)
    qh = qhat_of(bits, learn.base_singletons(spec))
    return g, spec, ex.distribution(q), ex.distribution(qh), qh


def fit_spoofers(n, spec, p_model, steps=MIX_STEPS):
    """Both spoofers fitted to the exact parities of the trained model."""
    m = compare.fwht_np(p_model)
    target = lambda masks: m[masks]  # noqa: E731
    out = {}
    t0 = time.perf_counter()
    orders = {"chowliu": sp.chow_liu_order(n, target),
              "bfs": sp.graph_bfs_order(n, spec.edges), "natural": list(range(n))}
    nets = {k: sp.fit_bayesnet(n, target, o, [BN_K])[BN_K] for k, o in orders.items()}
    best = min(nets, key=lambda k: nets[k].cross_entropy)
    out["bn8"] = (nets[best].distribution(), time.perf_counter() - t0)
    t0 = time.perf_counter()
    mix, _ = sp.fit_mixture(n, target, MIX_K, MIX_R, m1=m[[1 << j for j in range(n)]],
                            steps=steps, batch=2048, seed=0)
    out["mix"] = (mix.distribution(), time.perf_counter() - t0)
    return out


def summarize(res, p, p_model, n):
    m_true = compare.fwht_np(p)
    k = compare.popcount_table(n)
    cnt = np.bincount(k, minlength=n + 1)
    out = {}
    for name, (pm, secs) in res.items():
        pm = pm / pm.sum()
        out["kl_" + name] = float(np.sum(p * (np.log(p) - np.log(np.clip(pm, 1e-300, None)))))
        out["klmodel_" + name] = float(np.sum(p_model * (np.log(p_model) - np.log(np.clip(pm, 1e-300, None)))))
        out["tv_" + name] = float(0.5 * np.abs(p - pm).sum())
        err2 = (compare.fwht_np(pm) - m_true) ** 2
        out["ord_" + name] = np.sqrt(np.bincount(k, weights=err2, minlength=n + 1) / cnt)
        out["sec_" + name] = secs
    return out


def part(which, M):
    def compute():
        g, spec, p, p_model, qh = setup(which, M)
        print("  %s, M=%d" % (which, M), flush=True)
        out = summarize(fit_spoofers(g.n, spec, p_model), p, p_model, g.n)
        out.update(M=M, n=g.n, q_hat=qh)
        print("   ", {k: v for k, v in out.items() if k[:2] in ("kl", "tv", "se")}, flush=True)
        return out
    return fs.cached("fig3s_%s_M%d" % (which, M) if which == "n20" else "fig3s_size_4", compute)


def timing():
    """Fit times at n = 20, M = 10^4, alone on the machine, all threads."""
    def compute():
        g, spec, p, p_model, qh = setup("n20", M_SIZE)
        res = fit_spoofers(g.n, spec, p_model)
        return dict(n=g.n, M=M_SIZE, threads=torch.get_num_threads(),
                    sec_bn8=res["bn8"][1], sec_mix=res["mix"][1])
    return fs.cached("fig3s_timing", compute)


PARTS = {"n20_M%d" % M: (lambda M=M: part("n20", M)) for M in M_GRID}
PARTS["size_4"] = lambda: part("size4", M_SIZE)
PARTS["timing"] = timing

if __name__ == "__main__":
    if "--threads" in sys.argv:
        torch.set_num_threads(int(sys.argv[sys.argv.index("--threads") + 1]))
    if "--part" not in sys.argv or sys.argv[sys.argv.index("--part") + 1] not in PARTS:
        sys.exit("usage: python make_fig3_spoofers.py --part {%s} [--threads N]\n"
                 "Each part takes hours and writes data/fig3s_*.npz; make_fig3_baselines.py draws the figure."
                 % ", ".join(PARTS))
    PARTS[sys.argv[sys.argv.index("--part") + 1]]()
