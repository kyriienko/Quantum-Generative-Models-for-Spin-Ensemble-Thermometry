"""Fig. 3: the closed-form method against other generative models.

Target: square lattice, theta = phi = pi/8, occupations uniform in [0.02, 0.13].
All models see the same training strings.

Pieces of data (figure_scripts/data/):
    fig3_n20_M<M>.npz    4x5 lattice, exact KL and exact correlations for all models
    fig3_size_<side>.npz side x side lattice at M = 10^4 (exact for 4x4, held-out
                         strings with exact target likelihood for 6x6 and 8x8)

Run from the project root:
    python figure_scripts/make_fig3_baselines.py                 # compute what is missing, draw
    python figure_scripts/make_fig3_baselines.py --part n20_M10000 --threads 3   # one piece only
"""
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figures")
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import figstyle as fs  # noqa: E402
import torch  # noqa: E402
from iqpgibbs import circuit, graphs, sampling, learn, sweep, compare, exact  # noqa: E402

THETA = PHI = math.pi / 8
QLO, QHI, QCLIP = 0.02, 0.13, 1e-4
M_GRID = [100, 1_000, 10_000, 100_000, 1_000_000]
M_SIZE = 10_000
SIDES = [4, 6, 8]
K_HELD = {6: 5_000, 8: 1_000}
MODELS = ["ours", "mmd_q", "iqp_graph", "iqp_all", "maxent", "made", "flow"]
SEEDS = [0, 1, 2]        # IQP seeds of fig3_rerun.py
IQP_STEPS, MMDQ_STEPS = 1500, 2000
LN2 = math.log(2)       # stored relative entropies use the natural logarithm; plots are in bits


def qhat_of(bits, c):
    return np.clip(0.5 * (1 - (1 - 2 * bits.mean(axis=0)) / c), QCLIP, 0.5)


def nets(n, bits, seed):
    """Train the autoregressive network and the discrete flow; returns {name: (model, steps, s)}."""
    out = {}
    big = bits.shape[0] >= 100_000
    for name, cls in (("made", compare.MADE), ("flow", compare.DiscreteFlow)):
        torch.manual_seed(seed)
        model = cls(n)
        steps, secs = compare.train_nll(model, bits, batch=512 if big else 256, seed=seed)
        out[name] = (model, steps, secs)
        print("    %s: %d steps, %.0f s" % (name, steps, secs), flush=True)
    return out


def exact_models(g, spec, q, bits, seed, quantum=True):
    """All models on a lattice small enough for exact distributions.  Returns
    {name: (distribution, training seconds)} and the target distribution."""
    n = g.n
    ex = sampling.ExactSampler(spec)
    p = ex.distribution(q)
    res = {}
    t0 = time.perf_counter()
    c = learn.base_singletons(spec)
    qh = qhat_of(bits, c)
    t_ours = time.perf_counter() - t0
    res["ours"] = (ex.distribution(qh), t_ours)
    md = compare.empirical_moments(bits)
    w = compare.mmd_weights(n, compare.default_sigmas(n))
    if quantum:
        qm, _, s = compare.mmd_same_model(exact.fwht(ex.base_distribution()), md, w, steps=MMDQ_STEPS)
        res["mmd_q"] = (ex.distribution(np.clip(qm, QCLIP, 0.5)), s)
        print("    mmd_q: %.0f s" % s, flush=True)
        allpairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        for name, edges in (("iqp_graph", spec.edges), ("iqp_all", allpairs)):
            pm, _, hist, s = compare.mmd_iqp(n, edges, md, w, steps=IQP_STEPS, seed=seed)
            res[name] = (pm, s)
            res[name + "_hist"] = hist
            print("    %s: %.0f s, loss %.2e -> %.2e" % (name, s, hist[0], hist.min()), flush=True)
    pe, s = compare.pairwise_maxent(md, n, lam=1.0 / bits.shape[0])
    res["maxent"] = (pe, s)
    for name, (model, steps, s) in nets(n, bits, seed).items():
        res[name] = (compare.full_distribution(model, n), s)
    return res, p


def summarize(res, p, n):
    """KL to the target, RMS error of correlations by order, and training time."""
    m_true = compare.fwht_np(p)
    k = compare.popcount_table(n)
    cnt = np.bincount(k, minlength=n + 1)
    out = {"order_count": cnt}
    for name in MODELS:
        if name not in res:
            continue
        pm, secs = res[name]
        pm = pm / pm.sum()
        out["kl_" + name] = float(np.sum(p * (np.log(p) - np.log(np.clip(pm, 1e-300, None)))))
        out["tv_" + name] = float(0.5 * np.abs(p - pm).sum())
        err2 = (compare.fwht_np(pm) - m_true) ** 2
        out["ord_" + name] = np.sqrt(np.bincount(k, weights=err2, minlength=n + 1) / cnt)
        out["sec_" + name] = secs
        if name + "_hist" in res:
            out["hist_" + name] = res[name + "_hist"]
    out["ord_signal"] = np.sqrt(np.bincount(k, weights=m_true ** 2, minlength=n + 1) / cnt)
    return out


def part_n20(M):
    def compute():
        g = graphs.square(4, 5)
        spec = circuit.from_graph(g, THETA, PHI)
        rng = np.random.default_rng(20261123)
        q = rng.uniform(QLO, QHI, g.n)
        xs = sampling.ExactSampler(spec).sample(q, max(M_GRID), rng)     # nested training sets
        bits = sampling.unpack_bits(xs[:M], g.n)
        print("  4x5, M=%d" % M, flush=True)
        res, p = exact_models(g, spec, q, bits, seed=1)
        out = summarize(res, p, g.n)
        out.update(M=M, n=g.n, q_true=q)
        return out
    return fs.cached("fig3_n20_M%d" % M, compute)


def part_size(side):
    def compute():
        g = graphs.square(side, side)
        n = g.n
        spec = circuit.from_graph(g, THETA, PHI)
        rng = np.random.default_rng([20261123, side])
        q = rng.uniform(QLO, QHI, n)
        print("  %dx%d, M=%d" % (side, side, M_SIZE), flush=True)
        if side == 4:
            bits = sampling.unpack_bits(sampling.ExactSampler(spec).sample(q, M_SIZE, rng), n)
            res, p = exact_models(g, spec, q, bits, seed=1)
            out = summarize(res, p, n)
            out.update(M=M_SIZE, n=n, q_true=q)
            return out
        S = sweep.SquareSweep(spec, side, side)
        bits = S.sample(q, M_SIZE, rng)
        held = S.sample(q, K_HELD[side], rng)
        t0 = time.perf_counter()
        qh = qhat_of(bits, learn.base_singletons(spec))
        out = dict(M=M_SIZE, n=n, q_true=q, q_hat=qh, held=held, sec_ours=time.perf_counter() - t0)
        out["logp_true"] = S.log_prob(held, q)
        out["logp_ours"] = S.log_prob(held, qh)
        print("    target likelihoods done", flush=True)
        for name, (model, steps, s) in nets(n, bits, seed=1).items():
            out["logp_" + name] = compare.log_prob_np(model, held)
            out["sec_" + name] = s
        return out
    return fs.cached("fig3_size_%d" % side, compute)


PARTS = {"n20_M%d" % M: (part_n20, M) for M in M_GRID}
PARTS.update({"size_%d" % s: (part_size, s) for s in SIDES})


def excess(r, name):
    """Excess NLL (total) with standard error from held-out strings."""
    d = r["logp_true"] - r["logp_" + name]
    K = len(d)
    if name == "ours":       # control variate, see make_fig2_training.excess_nll
        g = np.exp(-d) - 1 + d
        return g.mean(), g.std(ddof=1) / math.sqrt(K)
    return d.mean(), d.std(ddof=1) / math.sqrt(K)


if __name__ == "__main__":
    if "--threads" in sys.argv:
        torch.set_num_threads(int(sys.argv[sys.argv.index("--threads") + 1]))
    if "--part" in sys.argv:
        f, a = PARTS[sys.argv[sys.argv.index("--part") + 1]]
        f(a)
        sys.exit(0)
    D = {k: f(a) for k, (f, a) in PARTS.items()}

    # ---- rerun data (fig3_rerun.py): IQP seeds, tuned networks, clean timings ----
    def R(name):
        return np.load(os.path.join(HERE, "data", "fig3r_%s.npz" % name), allow_pickle=True)

    def iqp(n, M):
        """All random starts on file, ordered by final training loss."""
        import glob
        files = glob.glob(os.path.join(HERE, "data", "fig3r_iqp_n%d_M%d_s*.npz" % (n, M)))
        runs = [np.load(f, allow_pickle=True) for f in files]
        return sorted(runs, key=lambda r: float(r["best_loss"]))

    def mid(runs):
        """The start with the median training loss: the typical outcome."""
        return runs[(len(runs) - 1) // 2]

    def net(kind, n, M=M_SIZE):
        """(relative entropy, standard error, order errors or None) of the tuned network."""
        if n == 20 and M != M_SIZE:
            r = R("best_n20_M%d" % M)
            return float(r["kl_" + kind]), 0.0, r["ord_" + kind]
        r = R("grid_%s_n%d" % (kind, n))
        b = int(r["best"])
        return float(r["score"][b]), float(r["score_se"][b]), r["ord_best"]

    T = R("timing")

    # ---- classical spoofers of the trained model (make_fig3_spoofers.py) ----
    def Sp(name):
        return np.load(os.path.join(HERE, "data", "fig3s_%s.npz" % name), allow_pickle=True)

    SP = {M: Sp("n20_M%d" % M) for M in M_GRID}
    SP16, TS = Sp("size_4"), Sp("timing")
    SPOOF = ("bn8", "mix")
    ref = D["n20_M%d" % M_SIZE]
    n20 = 20

    import matplotlib.pyplot as plt
    fs.use()
    LABEL = {"ours": "closed form (this work)", "mmd_q": "same model, MMD", "maxent": "pairwise max. entropy",
             "made": "autoregressive network", "flow": "discrete flow",
             "bn8": "spoofer: Bayesian network", "mix": "spoofer: product mixture"}
    order = ["flow", "made", "maxent", "mix", "bn8", "iqp", "mmd_q", "ours"]

    def split(runs):
        """Runs sorted by loss, cut at the largest gap in log loss: (successful, failed)."""
        ll = np.log([float(r["best_loss"]) for r in runs])
        k = int(np.argmax(np.diff(ll))) + 1
        return runs[:k], runs[k:]

    def gmean(rs, n):
        return float(np.exp(np.mean([math.log(float(r["kl"])) for r in rs]))) / n / LN2

    def gmean_tv(rs):
        return float(np.exp(np.mean([math.log(float(r["tv"])) for r in rs])))

    runs = {M: iqp(n20, M) for M in M_GRID}
    ok = {int(r["seed"]) for r in split(runs[M_SIZE])[0]}     # IQP starts that succeed at M = 10^4
    good = lambda M: [r for r in runs[M] if int(r["seed"]) in ok]
    bad = lambda M: [r for r in runs[M] if int(r["seed"]) not in ok]

    fig, axs = plt.subplots(1, 5, figsize=(20, 3))

    # relative entropy per qubit against training samples, 4x5 lattice
    ax = axs[0]
    for name in ("ours", "mmd_q", "maxent"):
        ax.plot(M_GRID, [float(D["n20_M%d" % M]["kl_" + name]) / n20 / LN2 for M in M_GRID], "o-", label=LABEL[name])
    for name in ("made", "flow"):
        ax.plot(M_GRID, [net(name, n20, M)[0] / n20 / LN2 for M in M_GRID], "o-", label=LABEL[name])
    for name in SPOOF:
        ax.plot(M_GRID, [float(SP[M]["kl_" + name]) / n20 / LN2 for M in M_GRID], "o-", label=LABEL[name])
    ax.plot(M_GRID, [gmean(good(M), n20) for M in M_GRID], "o-", label="IQP circuit, MMD (successful starts)")
    ax.plot(M_GRID, [gmean(bad(M), n20) for M in M_GRID], "o-", label="IQP circuit, MMD (failed starts)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training samples M")
    ax.set_ylabel("relative entropy per qubit (bits)")
    ax.set_title("4x5 lattice: relative entropy vs M")
    ax.legend(fontsize=6)

    # exact total variation distance to the target against training samples, 4x5 lattice
    ax = axs[1]
    for name in ("ours", "mmd_q", "maxent", "made", "flow"):
        ax.plot(M_GRID, [float(D["n20_M%d" % M]["tv_" + name]) for M in M_GRID], "o-", label=LABEL[name])
    for name in SPOOF:
        ax.plot(M_GRID, [float(SP[M]["tv_" + name]) for M in M_GRID], "o-", label=LABEL[name])
    ax.plot(M_GRID, [gmean_tv(good(M)) for M in M_GRID], "o-", label="IQP circuit, MMD (successful starts)")
    ax.plot(M_GRID, [gmean_tv(bad(M)) for M in M_GRID], "o-", label="IQP circuit, MMD (failed starts)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training samples M")
    ax.set_ylabel("TVD")
    ax.set_title("4x5 lattice: TVD vs M")
    ax.legend(fontsize=6)
    print("TVD by M:", {nm: ["%.4f" % float(D["n20_M%d" % M]["tv_" + nm]) for M in M_GRID]
                        for nm in ("ours", "mmd_q", "maxent", "made", "flow")})

    # relative entropy per qubit against size at M = 10^4
    ax = axs[2]
    ns = [16, 20, 36, 64]
    old = dict(zip(ns, [D["size_4"], ref, D["size_6"], D["size_8"]]))
    y, e = [], []
    for nn in ns:
        if "kl_ours" in old[nn]:
            y.append(float(old[nn]["kl_ours"]) / nn / LN2), e.append(0.0)
        else:
            v, s_ = excess(old[nn], "ours")
            y.append(v / nn / LN2), e.append(s_ / nn / LN2)
    avg_file = os.path.join(HERE, "data", "fig3c_average.npz")
    if os.path.exists(avg_file):  # means over independent training sets (make_fig3c_average.py)
        avg = np.load(avg_file)
        y = [float(avg["n%d" % nn].mean()) for nn in ns]
        e = [float(avg["n%d" % nn].std(ddof=1)) for nn in ns]
    ax.errorbar(ns, y, yerr=e, fmt="o-", label=LABEL["ours"])
    ax.plot(ns[:2], [float(old[nn]["kl_maxent"]) / nn / LN2 for nn in ns[:2]], "o-", label=LABEL["maxent"])
    for name in ("made", "flow"):
        v = [net(name, nn) for nn in ns]
        ax.errorbar(ns, [a[0] / nn / LN2 for a, nn in zip(v, ns)],
                    yerr=[a[1] / nn / LN2 for a, nn in zip(v, ns)], fmt="o-", label=LABEL[name])
    for name in SPOOF:
        ax.plot(ns[:2], [float(SP16["kl_" + name]) / 16 / LN2, float(SP[M_SIZE]["kl_" + name]) / 20 / LN2],
                "o-", label=LABEL[name])
    runs_n = {nn: iqp(nn, M_SIZE) for nn in ns[:2]}
    sp = {nn: split(runs_n[nn]) for nn in ns[:2]}
    ax.plot(ns[:2], [gmean(sp[nn][0], nn) for nn in ns[:2]], "o-", label="IQP circuit, MMD (successful starts)")
    ax.plot(ns[:2], [gmean(sp[nn][1], nn) for nn in ns[:2]], "o-", label="IQP circuit, MMD (failed starts)")
    ax.set_yscale("log")
    ax.set_xlabel("qubits n")
    ax.set_ylabel("relative entropy per qubit (bits)")
    ax.set_title("relative entropy vs size, M=1e4")
    ax.legend(fontsize=6)

    # error of correlations by order, 4x5 lattice, M = 10^4 (relative to the signal)
    ax = axs[3]
    ks = np.arange(1, 11)
    sig = ref["ord_signal"][ks]
    ordv = {"ours": ref["ord_ours"], "maxent": ref["ord_maxent"], "iqp": mid(runs[M_SIZE])["ord"],
            "made": net("made", n20)[2], "flow": net("flow", n20)[2],
            "bn8": SP[M_SIZE]["ord_bn8"], "mix": SP[M_SIZE]["ord_mix"]}
    for name in order:
        if name in ordv:
            ax.plot(ks, ordv[name][ks] / sig, "o-", label="IQP circuit, MMD (median start)" if name == "iqp" else LABEL[name])
    ax.plot(ks, 1 / math.sqrt(M_SIZE) / sig, "k--", label="direct estimate")
    ax.set_yscale("log")
    ax.set_xlabel("correlation order |S|")
    ax.set_ylabel("relative error")
    ax.set_title("correlation error by order, M=1e4")
    ax.legend(fontsize=6)

    # training time, 4x5 lattice, M = 10^4, each model alone on the machine
    ax = axs[4]
    names = order[::-1]
    key = {"iqp": "sec_iqp_graph"}
    secs = [float((TS if nm in SPOOF else T)[key.get(nm, "sec_" + nm)]) for nm in names]
    ax.barh(range(len(names)), secs)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([LABEL.get(nm, "IQP circuit, MMD") for nm in names], fontsize=6)
    ax.set_xscale("log")
    ax.set_xlabel("training time (s)")
    ax.set_title("training time, 4x5, M=1e4")
    fig.tight_layout()
    fs.save(fig, FIGS, "fig3_baselines.png")

    # ---- numbers for the text (bits per qubit unless stated) ----
    print("M        ours      mmd_q     iqp(best; others)              maxent    made      flow")
    for M in M_GRID:
        d = D["n20_M%d" % M]
        print("%-8d %.2e  %.2e  %.2e (%s)  %.2e  %.2e  %.2e" % (
            M, float(d["kl_ours"]) / n20 / LN2, float(d["kl_mmd_q"]) / n20 / LN2,
            float(runs[M][0]["kl"]) / n20 / LN2,
            ", ".join("%.2e" % (float(r["kl"]) / n20 / LN2) for r in runs[M][1:]),
            float(d["kl_maxent"]) / n20 / LN2, net("made", n20, M)[0] / n20 / LN2,
            net("flow", n20, M)[0] / n20 / LN2))
    for nn in ns:
        print("n=%d  made %.2e  flow %.2e" % (nn, net("made", nn)[0] / nn / LN2, net("flow", nn)[0] / nn / LN2),
              " cfg made", R("grid_made_n%d" % nn)["grid"][int(R("grid_made_n%d" % nn)["best"])],
              " cfg flow", R("grid_flow_n%d" % nn)["grid"][int(R("grid_flow_n%d" % nn)["best"])])
    for nn in ns[:2]:
        print("n=%d iqp, %d starts by loss:" % (nn, len(runs_n[nn])),
              " ".join("%.1e" % (float(r["kl"]) / nn / LN2) for r in runs_n[nn]))
    print("seconds:", dict(zip(names, ["%.3g" % s for s in secs])))
    for name in SPOOF:
        print("spoofer %-4s bits/qubit by M:" % name,
              " ".join("%.2e" % (float(SP[M]["kl_" + name]) / n20 / LN2) for M in M_GRID),
              " n=16: %.2e" % (float(SP16["kl_" + name]) / 16 / LN2),
              " TV at 1e4, 1e6: %.3f %.3f" % (float(SP[10000]["tv_" + name]), float(SP[1000000]["tv_" + name])),
              " rel. ord err 2,4,10: " + " ".join("%.2f" % (SP[M_SIZE]["ord_" + name][k] / sig[k - 1]) for k in (2, 4, 10)))
    print("ours TV at 1e4, 1e6: %.4f %.4f" % (float(D["n20_M10000"]["tv_ours"]), float(D["n20_M1000000"]["tv_ours"])))
    inst = [R("inst_n20_i%d" % i) for i in range(1, 5)]
    for nm in ("ours", "mmd_q", "maxent", "made"):
        a = np.array([r["kl_" + nm] for r in inst]) / n20 / LN2
        print("instances %-7s" % nm, " ".join("%.1e-%.1e" % (a[:, j].min(), a[:, j].max()) for j in range(5)))
