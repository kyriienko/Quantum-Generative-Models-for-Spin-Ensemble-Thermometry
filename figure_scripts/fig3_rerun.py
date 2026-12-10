"""Long rerun for Fig. 3: IQP baseline with seeds, tuned classical models, timings.

Every task writes its own file figure_scripts/data/fig3r_<task>.npz when it finishes and is
skipped if that file exists, so the run can be stopped at any time and started again.
The IQP trainings also checkpoint every 250 steps (figure_scripts/build/fig3r_<task>.pt) and
resume from there.

    python figure_scripts/fig3_rerun.py --all [--workers 5]     # run everything that is missing
    python figure_scripts/fig3_rerun.py --task <name>           # one task
    python figure_scripts/fig3_rerun.py --list                  # tasks and their state

Tasks, in the order they are queued:
    iqp_n<n>_M<M>_s<seed>   IQP circuit on the known graph, exact MMD^2, 3000 Adam steps
    grid_made_n<n>, grid_flow_n<n>   hyperparameter grids at M = 10^4, selected on validation
    best_n20_M<M>           the selected network settings at the other training sizes
    inst_n20_i<k>           further target instances for the fast models
    timing                  clean timings, run alone at the end
"""
import math
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import torch  # noqa: E402
from iqpgibbs import circuit, graphs, sampling, learn, sweep, compare, exact  # noqa: E402

SMOKE = "--smoke" in sys.argv
PREFIX = "fig3smoke_" if SMOKE else "fig3r_"
DATA, BUILD = os.path.join(HERE, "data"), os.path.join(HERE, "build")
THETA = PHI = math.pi / 8
QLO, QHI, QCLIP = 0.02, 0.13, 1e-4
M_GRID = [100, 1_000, 10_000, 100_000, 1_000_000]
M_SIZE = 10_000
SEEDS = [0, 1, 2]
IQP_STEPS, IQP_CKPT, IQP_LR0, IQP_LR1 = (30, 10, 0.02, 0.001) if SMOKE else (3000, 250, 0.02, 0.001)
MMDQ_STEPS = 30 if SMOKE else 2000
NET_STEPS = 100 if SMOKE else 20000
MADE_GRID = [(h, l) for h in (64, 256, 1024) for l in (1, 2, 3)]
FLOW_GRID = [(f, tau) for f in (1, 2, 4) for tau in (0.1, 0.5)]
if SMOKE:
    MADE_GRID, FLOW_GRID = MADE_GRID[:2], FLOW_GRID[:2]
SHAPES = {16: (4, 4), 20: (4, 5), 36: (6, 6), 64: (8, 8)}
N_INST = 4


def out_path(name):
    return os.path.join(DATA, PREFIX + name + ".npz")


def save(name, **arrays):
    tmp = out_path(name) + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out_path(name))          # atomic: a file is either complete or absent
    print("saved", out_path(name), flush=True)


# ---------------------------------------------------------------------------
# data: the same targets and training strings as make_fig3_baselines.py
# ---------------------------------------------------------------------------
def data_exact(n, M, inst=0):
    """Target and training bits on 4x4 or 4x5 (exact distribution available)."""
    w, L = SHAPES[n]
    g = graphs.square(w, L)
    spec = circuit.from_graph(g, THETA, PHI)
    ex = sampling.ExactSampler(spec)
    if inst == 0 and n == 20:
        rng = np.random.default_rng(20261123)
        q = rng.uniform(QLO, QHI, n)
        bits = sampling.unpack_bits(ex.sample(q, max(M_GRID), rng)[:M], n)
    elif inst == 0 and n == 16:
        assert M == M_SIZE
        rng = np.random.default_rng([20261123, 4])
        q = rng.uniform(QLO, QHI, n)
        bits = sampling.unpack_bits(ex.sample(q, M_SIZE, rng), n)
    else:
        rng = np.random.default_rng([20261123, 100 + inst, n])
        q = rng.uniform(QLO, QHI, n)
        bits = sampling.unpack_bits(ex.sample(q, max(M_GRID), rng)[:M], n)
    return g, spec, q, bits, ex


def data_large(n):
    """6x6 or 8x8: training bits regenerated, held-out strings and target likelihoods loaded."""
    side = SHAPES[n][0]
    old = np.load(os.path.join(DATA, "fig3_size_%d.npz" % side))
    g = graphs.square(side, side)
    spec = circuit.from_graph(g, THETA, PHI)
    rng = np.random.default_rng([20261123, side])
    q = rng.uniform(QLO, QHI, n)
    assert np.allclose(q, old["q_true"]), "target differs from the stored one"
    bits = sweep.SquareSweep(spec, side, side).sample(q, M_SIZE, rng)
    return bits, old["held"], old["logp_true"]


def score_exact(p, pm, n):
    """Relative entropy (natural log), TV, and rms error of correlations by order."""
    pm = np.clip(pm, 0, None)
    pm = pm / pm.sum()
    k = compare.popcount_table(n)
    cnt = np.bincount(k, minlength=n + 1)
    err2 = (compare.fwht_np(pm) - compare.fwht_np(p)) ** 2
    return (float(np.sum(p * (np.log(p) - np.log(np.clip(pm, 1e-300, None))))),
            float(0.5 * np.abs(p - pm).sum()),
            np.sqrt(np.bincount(k, weights=err2, minlength=n + 1) / cnt))


# ---------------------------------------------------------------------------
# IQP circuit on the known graph, exact MMD^2, with checkpoints
# ---------------------------------------------------------------------------
def task_iqp(n, M, seed):
    name = "iqp_n%d_M%d_s%d" % (n, M, seed)
    g, spec, q, bits, ex = data_exact(n, M)
    p = ex.distribution(q)
    md = torch.as_tensor(compare.empirical_moments(bits))
    w = torch.as_tensor(compare.mmd_weights(n, compare.default_sigmas(n)))
    S = compare.sign_matrix(n)
    ia = torch.as_tensor([a for a, b in spec.edges])
    ib = torch.as_tensor([b for a, b in spec.edges])
    gen = torch.Generator().manual_seed(seed)
    F64 = torch.float64
    theta = (0.2 * torch.randn(len(spec.edges), generator=gen, dtype=F64)).requires_grad_()
    phi = (0.2 * torch.randn(n, generator=gen, dtype=F64)).requires_grad_()
    anc = (0.3 + 0.05 * torch.randn(n, generator=gen, dtype=F64)).requires_grad_()
    params = [theta, phi, anc]
    opt = torch.optim.Adam(params, lr=IQP_LR0)
    ckpt = os.path.join(BUILD, PREFIX + name + ".pt")
    st = dict(step=0, hist=[], track=[], best=math.inf, best_params=None, secs=0.0)
    if os.path.exists(ckpt):
        c = torch.load(ckpt, weights_only=False)
        with torch.no_grad():
            for t, v in zip(params, c["params"]):
                t.copy_(v)
        opt.load_state_dict(c["opt"])
        st = c["st"]
        print("resumed %s at step %d" % (name, st["step"]), flush=True)

    def model_p(ps):
        with torch.no_grad():
            pm = compare.fwht_t(compare.iqp_ancilla_moments(S, ia, ib, *ps)) / (1 << n)
        return pm.numpy()

    t0 = time.perf_counter()
    while st["step"] < IQP_STEPS:
        lr = IQP_LR1 + 0.5 * (IQP_LR0 - IQP_LR1) * (1 + math.cos(math.pi * st["step"] / IQP_STEPS))
        for gr in opt.param_groups:
            gr["lr"] = lr
        opt.zero_grad()
        loss = (w * (compare.iqp_ancilla_moments(S, ia, ib, theta, phi, anc) - md) ** 2).sum()
        loss.backward()
        lv = loss.item()
        if lv < st["best"]:
            st["best"], st["best_params"] = lv, [t.detach().clone() for t in params]
        opt.step()
        st["hist"].append(lv)
        st["step"] += 1
        if st["step"] % IQP_CKPT == 0 or st["step"] == IQP_STEPS:
            kl = score_exact(p, model_p(st["best_params"]), n)[0]
            st["track"].append((st["step"], st["best"], kl))
            st["secs"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            torch.save(dict(params=[t.detach() for t in params], opt=opt.state_dict(), st=st), ckpt)
            print("%s step %d  loss %.3e  KL %.4f  (%.0f s)" % (name, st["step"], st["best"], kl, st["secs"]),
                  flush=True)
    kl, tv, ordv = score_exact(p, model_p(st["best_params"]), n)
    save(name, n=n, M=M, seed=seed, steps=IQP_STEPS, kl=kl, tv=tv, ord=ordv, hist=np.array(st["hist"]),
         track=np.array(st["track"]), secs=st["secs"], best_loss=st["best"],
         theta=st["best_params"][0].numpy(), phi=st["best_params"][1].numpy(),
         anc=st["best_params"][2].numpy())


# ---------------------------------------------------------------------------
# classical networks: grids at M = 10^4, selected on the validation split
# ---------------------------------------------------------------------------
def build_net(kind, n, cfg):
    if kind == "made":
        return compare.MADE(n, hidden=int(cfg[0]), layers=int(cfg[1]))
    return compare.DiscreteFlow(n, flows=int(cfg[0]), tau=float(cfg[1]))


def train_and_score(kind, n, cfg, bits, ctx, seed=1):
    """Returns (validation NLL, score, score s.e., steps, seconds, order errors or None)."""
    torch.manual_seed(seed)
    model = build_net(kind, n, cfg)
    steps, secs = compare.train_nll(model, bits, max_steps=NET_STEPS,
                                    batch=512 if bits.shape[0] >= 100_000 else 256, seed=seed)
    if "p" in ctx:
        kl, _, ordv = score_exact(ctx["p"], compare.full_distribution(model, n), n)
        return model.best_val, kl, 0.0, steps, secs, ordv
    d = ctx["logp_true"] - compare.log_prob_np(model, ctx["held"])
    return model.best_val, float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d))), steps, secs, None


def task_grid(kind, n):
    name = "grid_%s_n%d" % (kind, n)
    if n <= 20:
        g, spec, q, bits, ex = data_exact(n, M_SIZE)
        ctx = dict(p=ex.distribution(q))
    else:
        bits, held, lpt = data_large(n)
        ctx = dict(held=held, logp_true=lpt)
    grid = MADE_GRID if kind == "made" else FLOW_GRID
    rows, ords = [], []
    for cfg in grid:
        val, sc, se, steps, secs, ordv = train_and_score(kind, n, cfg, bits, ctx)
        rows.append((val, sc, se, steps, secs))
        ords.append(ordv if ordv is not None else np.zeros(1))
        print("%s cfg %s: val %.4f  score %.4f  steps %d  %.0f s" % (name, cfg, val, sc, steps, secs),
              flush=True)
    rows = np.array(rows)
    best = int(np.argmin(rows[:, 0]))
    save(name, n=n, M=M_SIZE, grid=np.array(grid, float), val=rows[:, 0], score=rows[:, 1],
         score_se=rows[:, 2], steps=rows[:, 3], secs=rows[:, 4], best=best, ord_best=ords[best])


def best_cfg(kind, n=20):
    f = out_path("grid_%s_n%d" % (kind, n))
    if os.path.exists(f):
        d = np.load(f)
        return tuple(d["grid"][int(d["best"])])
    return (256, 2) if kind == "made" else (2, 0.1)          # default of the first draft


def task_best(M):
    name = "best_n20_M%d" % M
    g, spec, q, bits, ex = data_exact(20, M)
    ctx = dict(p=ex.distribution(q))
    out = dict(n=20, M=M)
    for kind in ("made", "flow"):
        cfg = best_cfg(kind)
        val, kl, _, steps, secs, ordv = train_and_score(kind, 20, cfg, bits, ctx)
        out.update({"cfg_" + kind: np.array(cfg, float), "kl_" + kind: kl, "ord_" + kind: ordv,
                    "steps_" + kind: steps, "secs_" + kind: secs})
        print("%s %s cfg %s: KL %.4f  %.0f s" % (name, kind, cfg, kl, secs), flush=True)
    save(name, **out)


# ---------------------------------------------------------------------------
# further target instances for the fast models (smooths the curves)
# ---------------------------------------------------------------------------
def task_inst(k):
    name = "inst_n20_i%d" % k
    n = 20
    kl = {m: [] for m in ("ours", "mmd_q", "maxent", "made")}
    for M in M_GRID:
        g, spec, q, bits, ex = data_exact(n, M, inst=k)
        p = ex.distribution(q)
        c = learn.base_singletons(spec)
        qh = np.clip(0.5 * (1 - (1 - 2 * bits.mean(axis=0)) / c), QCLIP, 0.5)
        kl["ours"].append(score_exact(p, ex.distribution(qh), n)[0])
        md = compare.empirical_moments(bits)
        w = compare.mmd_weights(n, compare.default_sigmas(n))
        qm = compare.mmd_same_model(exact.fwht(ex.base_distribution()), md, w, steps=MMDQ_STEPS)[0]
        kl["mmd_q"].append(score_exact(p, ex.distribution(np.clip(qm, QCLIP, 0.5)), n)[0])
        kl["maxent"].append(score_exact(p, compare.pairwise_maxent(md, n, lam=1.0 / M)[0], n)[0])
        kl["made"].append(train_and_score("made", n, best_cfg("made"), bits, dict(p=p))[1])
        print("%s M=%d: %s" % (name, M, {m: "%.2e" % v[-1] for m, v in kl.items()}), flush=True)
    save(name, n=n, M=np.array(M_GRID), q_true=q, **{"kl_" + m: np.array(v) for m, v in kl.items()})


# ---------------------------------------------------------------------------
# clean timings: one training of each model, alone, all threads
# ---------------------------------------------------------------------------
def task_timing():
    n, M = 20, M_SIZE
    g, spec, q, bits, ex = data_exact(n, M)
    out = dict(n=n, M=M, threads=torch.get_num_threads())
    t0 = time.perf_counter()
    for _ in range(200):
        c = learn.base_singletons(spec)
        qh = np.clip(0.5 * (1 - (1 - 2 * bits.mean(axis=0)) / c), QCLIP, 0.5)
    out["sec_ours"] = (time.perf_counter() - t0) / 200
    md = compare.empirical_moments(bits)
    w = compare.mmd_weights(n, compare.default_sigmas(n))
    out["sec_mmd_q"] = compare.mmd_same_model(exact.fwht(ex.base_distribution()), md, w, steps=MMDQ_STEPS)[2]
    probe = 10 if SMOKE else 150
    s = compare.mmd_iqp(n, spec.edges, md, w, steps=probe, seed=0)[3]
    out["sec_iqp_per_step"] = s / probe
    out["sec_iqp_graph"] = s / probe * IQP_STEPS          # extrapolated from `probe` steps
    out["sec_maxent"] = compare.pairwise_maxent(md, n, lam=1.0 / M)[1]
    ctx = dict(p=ex.distribution(q))
    for kind in ("made", "flow"):
        out["sec_" + kind] = train_and_score(kind, n, best_cfg(kind), bits, ctx)[4]
    print({k: v for k, v in out.items() if k.startswith("sec")}, flush=True)
    save("timing", **out)


# ---------------------------------------------------------------------------
# task table and driver
# ---------------------------------------------------------------------------
def task_table():
    T = []
    for s in SEEDS:
        T.append(("iqp_n16_M%d_s%d" % (M_SIZE, s), task_iqp, (16, M_SIZE, s)))
    for M in M_GRID:
        T.append(("iqp_n20_M%d_s0" % M, task_iqp, (20, M, 0)))
    for n in (20, 16, 36, 64):
        for kind in ("made", "flow"):
            T.append(("grid_%s_n%d" % (kind, n), task_grid, (kind, n)))
    for M in M_GRID:
        if M != M_SIZE:
            T.append(("best_n20_M%d" % M, task_best, (M,)))
    for s in SEEDS[1:]:
        for M in M_GRID:
            T.append(("iqp_n20_M%d_s%d" % (M, s), task_iqp, (20, M, s)))
    for k in range(1, N_INST + 1):
        T.append(("inst_n20_i%d" % k, task_inst, (k,)))
    for s in SEEDS_MORE[16]:          # more random starts, to estimate how often training succeeds
        T.append(("iqp_n16_M%d_s%d" % (M_SIZE, s), task_iqp, (16, M_SIZE, s)))
    for s in SEEDS_MORE[20]:
        T.append(("iqp_n20_M%d_s%d" % (M_SIZE, s), task_iqp, (20, M_SIZE, s)))
    return T


SEEDS_MORE = {16: range(3, 20), 20: range(3, 10)}


def keep_awake():
    """Ask Windows not to idle-sleep while this process runs (released when it exits)."""
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception as ex:   # not on Windows
        print("keep-awake not set:", ex)


def run_all(workers, threads):
    keep_awake()
    T = task_table()
    if SMOKE:
        keep = ("iqp_n16_M10000_s0", "grid_made_n16", "grid_flow_n36", "best_n20_M100", "inst_n20_i1")
        T = [t for t in T if t[0] in keep]
    queue = [t[0] for t in T if not os.path.exists(out_path(t[0]))]
    print("%s: %d tasks to run, %d workers" % (time.strftime("%H:%M:%S"), len(queue), workers), flush=True)
    running = {}
    flags = ["--smoke"] if SMOKE else []
    while queue or running:
        while queue and len(running) < workers:
            name = queue.pop(0)
            log = open(os.path.join(BUILD, PREFIX + name + ".log"), "a")
            pr = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--task", name,
                                   "--threads", str(threads)] + flags, stdout=log, stderr=subprocess.STDOUT,
                                  cwd=ROOT)
            running[name] = (pr, log, time.time())
            print("%s start  %s" % (time.strftime("%H:%M:%S"), name), flush=True)
        time.sleep(5)
        for name in list(running):
            pr, log, t0 = running[name]
            if pr.poll() is not None:
                log.close()
                print("%s %s %s (%.0f min)" % (time.strftime("%H:%M:%S"), "done  " if pr.returncode == 0
                                               else "FAILED", name, (time.time() - t0) / 60), flush=True)
                del running[name]
    if not os.path.exists(out_path("timing")):
        print("%s start  timing (alone)" % time.strftime("%H:%M:%S"), flush=True)
        torch.set_num_threads(os.cpu_count() or 8)
        task_timing()
    print("%s all done" % time.strftime("%H:%M:%S"), flush=True)


if __name__ == "__main__":
    a = sys.argv
    if "--threads" in a:
        torch.set_num_threads(int(a[a.index("--threads") + 1]))
    if "--list" in a:
        for name, _, _ in task_table() + [("timing", None, None)]:
            print("%-26s %s" % (name, "done" if os.path.exists(out_path(name)) else "-"))
    elif "--task" in a:
        name = a[a.index("--task") + 1]
        if os.path.exists(out_path(name)):
            print("exists, skipped:", name)
        elif name == "timing":
            task_timing()
        else:
            f, args = {t[0]: (t[1], t[2]) for t in task_table()}[name]
            f(*args)
    elif "--all" in a:
        run_all(int(a[a.index("--workers") + 1]) if "--workers" in a else 5,
                int(a[a.index("--threads") + 1]) if "--threads" in a else 3)
