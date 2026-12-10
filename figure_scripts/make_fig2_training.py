"""Fig. 2: closed-form training on square lattices (plain plots of the stored numbers).

Plots: learned against true occupation (8x8, pi/8, M = 1e6); residual learned - true
occupation with one-standard-error bars and the certified half-width; relative entropy per
qubit (bits) against training samples for 4x4, 6x6, 8x8; exact TVD on 4x4 with its two bounds.

Data: figure_scripts/data/fig2_*.npz (one file per lattice and angle) and fig2_tv_4x4_*.npz.
The first compute takes about two hours; --recompute redoes it.
Run from figure_scripts:  python make_fig2_training.py
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figures")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402
from iqpgibbs import circuit, graphs, sampling, learn, sweep  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

PHI = math.pi / 8
ANG = {"pi16": (math.pi / 16, r"$\pi/16$"), "pi8": (math.pi / 8, r"$\pi/8$")}
CHECK = [1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000]   # training sizes
NLL_M = [1_000, 10_000, 100_000, 1_000_000]                           # sizes with exact NLL
DELTA = 0.05
LN2 = math.log(2)       # stored relative entropies use the natural logarithm; plots are in bits
QLO, QHI, QCLIP = 0.02, 0.13, 1e-4
# (side, angle key, number of held-out strings for the NLL)
RUNS = [(4, "pi8", 0), (6, "pi8", 10_000), (8, "pi8", 2_000),
        (4, "pi16", 0), (6, "pi16", 10_000), (8, "pi16", 1_000)]


def qhat_of(m, c):
    return np.clip(0.5 * (1 - m / c), QCLIP, 0.5)


def compute_run(side, key, K):
    def compute():
        theta = ANG[key][0]
        g = graphs.square(side, side)
        n = g.n
        spec = circuit.from_graph(g, theta, PHI)
        c = learn.base_singletons(spec)
        rng = np.random.default_rng([20261122, side, int(1e6 * theta)])
        q_true = rng.uniform(QLO, QHI, size=n)
        S = sweep.SquareSweep(spec, side, side)
        # training: cumulative single-qubit sums at the checkpoints
        ones = np.zeros(n)
        m_check, done = [], 0
        for Mc in CHECK:
            ones += S.sample(q_true, Mc - done, rng).sum(axis=0)
            done = Mc
            m_check.append(1 - 2 * ones / Mc)
            print("  %dx%d %s trained to M=%d" % (side, side, key, Mc), flush=True)
        m_check = np.array(m_check)
        out = dict(side=side, theta=theta, phi=PHI, q_true=q_true, c=c, M_check=np.array(CHECK),
                   m_check=m_check, coords=np.array(g.coords), edges=np.array(g.edges),
                   M_nll=np.array(NLL_M))
        # exact excess NLL = KL(p_q* || p_qhat)
        qh = [qhat_of(m_check[CHECK.index(Mn)], c) for Mn in NLL_M]
        if K == 0:      # small lattice: exact sum over all outcomes
            ex = sampling.ExactSampler(spec)
            p = ex.distribution(q_true)
            out["kl"] = np.array([float(np.sum(p * (np.log(p) - np.log(ex.distribution(h)))))
                                  for h in qh])
            out["kl_se"] = np.zeros(len(NLL_M))
        else:           # held-out strings, paired differences of exact log-likelihoods
            x = S.sample(q_true, K, rng)
            lp0 = S.log_prob(x, q_true)
            lps = []
            for Mn, h in zip(NLL_M, qh):
                lps.append(S.log_prob(x, h))
                print("  %dx%d %s likelihood at M=%d" % (side, side, key, Mn), flush=True)
            lps = np.array(lps)
            out["logp_true"], out["logp_hat"] = lp0, lps      # raw, per held-out string
            out["kl"] = (lp0[None] - lps).mean(axis=1)
            out["kl_se"] = (lp0[None] - lps).std(axis=1, ddof=1) / math.sqrt(K)
        return out
    return fs.cached("fig2_%dx%d_%s" % (side, side, key), compute)


def excess_nll(r):
    """Excess NLL (total) and its standard error from the stored data.

    For sampled lattices use KL = E_p[w - 1 - log w] with w = p_hat/p.  It equals the
    plain mean of log(p/p_hat) in expectation, because E_p[w] = 1, but each term is
    nonnegative and of second order, so the error is a few percent instead of
    exceeding the value at large M.
    """
    if "logp_true" not in r:
        return r["kl"], r["kl_se"]
    d = r["logp_true"][None] - r["logp_hat"]
    g = np.exp(-d) - 1 + d
    return g.mean(axis=1), g.std(axis=1, ddof=1) / math.sqrt(d.shape[1])


def compute_tv(key, d):
    """Exact total variation distance between target and learned model on the 4x4 lattice
    at every training size, with the two bounds of Eq. (6): max_j |c_j||dq_j| and sum_j |dq_j|.
    Uses the stored single-qubit averages, so no new samples are drawn."""
    def compute():
        g = graphs.square(4, 4)
        spec = circuit.from_graph(g, ANG[key][0], PHI)
        ex = sampling.ExactSampler(spec)
        p = ex.distribution(d["q_true"])
        tv, lo, hi = [], [], []
        for m in d["m_check"]:
            qh = qhat_of(m, d["c"])
            dq = np.abs(qh - d["q_true"])
            tv.append(0.5 * float(np.abs(p - ex.distribution(qh)).sum()))
            lo.append(float((np.abs(d["c"]) * dq).max()))
            hi.append(float(dq.sum()))
        return dict(M=d["M_check"], tv=np.array(tv), lower=np.array(lo), upper=np.array(hi))
    return fs.cached("fig2_tv_4x4_%s" % key, compute)


def kl_coin(a, b):
    return a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))


if __name__ == "__main__":
    fs.use()
    D = {(s, k): compute_run(s, k, K) for s, k, K in RUNS}
    if "--compute-only" in sys.argv:
        sys.exit(0)

    TV = {k: compute_tv(k, D[(4, k)]) for k in ANG}
    fig, ax = plt.subplots(1, 4, figsize=(16, 3))

    d = D[(8, "pi8")]
    q_true, n = d["q_true"], len(d["q_true"])
    qh = qhat_of(d["m_check"][-1], d["c"])
    ax[0].scatter(q_true, qh, s=6, label="learned")
    ax[0].plot([0, 0.14], [0, 0.14], label="y = x")
    ax[0].set_xlabel("true occupation q_j")
    ax[0].set_ylabel("learned occupation")
    ax[0].set_title("8x8, pi/8, M=1e6: learned vs true")
    ax[0].legend()

    M = float(d["M_check"][-1])
    for key in ["pi8", "pi16"]:
        r = D[(8, key)]
        c, m = r["c"], r["m_check"][-1]
        res = 1e3 * (0.5 * (1 - m / c) - r["q_true"])
        sig = 1e3 * np.sqrt((1 - m ** 2) / M) / (2 * np.abs(c))
        hw = 1e3 * (learn.hoeffding_radius(M, n, DELTA) / (2 * np.abs(c))).max()
        l = ax[1].errorbar(r["q_true"], res, yerr=sig, fmt="o", ms=3, label="theta=" + key)
        ax[1].axhline(hw, color=l[0].get_color(), label="95%% certified (%s)" % key)
        ax[1].axhline(-hw, color=l[0].get_color())
        print("8x8 %s: max |err| %.4f, certified half-width %.4f" % (key, np.abs(res).max() / 1e3, hw / 1e3))
    ax[1].set_xlabel("true occupation q_j")
    ax[1].set_ylabel("learned - true (1e-3)")
    ax[1].set_title("8x8 residuals, M=1e6")
    ax[1].legend(fontsize=6)

    for side in [4, 6, 8]:
        for key in ["pi8", "pi16"]:
            r = D[(side, key)]
            nn = side * side
            kl, se = excess_nll(r)
            ax[2].errorbar(r["M_nll"], kl / nn / LN2, yerr=se / nn / LN2, fmt="o-", ms=3,
                           label="%dx%d %s" % (side, side, key))
    mm = np.array([3e4, 1e6])
    ax[2].plot(mm, 8 / mm, "k--", label="8/M")
    ax[2].set_xscale("log")
    ax[2].set_yscale("log")
    ax[2].set_xlabel("training samples M")
    ax[2].set_ylabel("relative entropy per qubit (bits)")
    ax[2].set_title("relative entropy per qubit")
    ax[2].legend(fontsize=6)

    for key in ["pi8", "pi16"]:
        t = TV[key]
        l, = ax[3].plot(t["M"], t["tv"], "o-", label="TVD " + key)
        ax[3].plot(t["M"], t["upper"], "--", color=l.get_color(), label="upper bound " + key)
        ax[3].plot(t["M"], t["lower"], ":", color=l.get_color(), label="lower bound " + key)
        print("4x4 %s: TV %s" % (key, np.round(t["tv"], 4)))
        print("        lower %s upper %s" % (np.round(t["lower"], 4), np.round(t["upper"], 4)))
    ax[3].set_xscale("log")
    ax[3].set_yscale("log")
    ax[3].set_xlabel("training samples M")
    ax[3].set_ylabel("TVD")
    ax[3].set_title("exact TVD on 4x4 with bounds")
    ax[3].legend(fontsize=6)

    fig.tight_layout()
    fs.save(fig, FIGS, "fig2_training.png")
