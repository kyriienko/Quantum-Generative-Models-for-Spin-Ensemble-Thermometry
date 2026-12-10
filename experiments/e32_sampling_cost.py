"""E32, sampling: cost of one exact sample of a one-layer IQP circuit by the
gate-by-gate method (Bravyi, Gosset, Liu), specialised to commuting gates.

The state before the last Hadamard layer is D|+>^n, and a Z-basis string z of it is
uniform. The Hadamards are then applied one qubit at a time. After the Hadamards on a set
A, the amplitude of a string (x_A, z_B) is a sum over the spins of A only,

    psi(x_A, z_B) ~ sum_{z_A} exp(i Phi(z_A, z_B)) (-1)^(x_A . z_A),

because the spins of B are fixed. Its cost is the contraction cost of the induced
subgraph G[A]. Each step needs the two amplitudes that differ in the new qubit. One
sample therefore costs sum_k 2 cost(G[A_k]) along a nested sequence A_1 < ... < A_n = V,
and the sequence is free.

    python experiments/e32_sampling_cost.py validate
    python experiments/e32_sampling_cost.py run [workers]
    python experiments/e32_sampling_cost.py fit
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
OUT = "results/e32"
SIZES = (40, 60, 80, 100, 150)
DEGREES = (3, 4, 5, 6, 8, 10, 12, 16, 20, 24)
GRAPHS = 10
TAIL = 30  # bits below the full cost at which the sum over steps is cut


def order_cost(n, edges, order):
    """Elimination cost (log2 operations) of the given order of the given vertices."""
    A = np.zeros((n, n), bool)
    for i, j in edges:
        A[i, j] = A[j, i] = True
    logs = []
    for v in order:
        nb = np.flatnonzero(A[v])
        logs.append(len(nb) + 1)
        A[np.ix_(nb, nb)] = True
        A[nb, nb] = False
        A[v, :] = False
        A[:, v] = False
    logs = np.array(logs, float)
    m = logs.max()
    return float(m + np.log2(np.sum(2.0 ** (logs - m))))


def best_order(n, edges, rng, restarts=8):
    """Best minimum-fill order found, as (log2 operations, order)."""
    from e32_contraction_cost import elimination_cost

    best = None
    for rule in ("fill", "degree"):
        for _ in range(restarts):
            c, _, order = elimination_cost(n, edges, rng, rule, return_order=True)
            if best is None or c < best[0]:
                best = (c, order)
    return best


def induced(edges, keep):
    keep = set(int(v) for v in keep)
    return [(i, j) for i, j in edges if i in keep and j in keep]


def one(task):
    from iqpgibbs.hardness import random_regular

    n, d, k = task
    g = random_regular(n, d, np.random.default_rng([32, n, d, k]))
    rng = np.random.default_rng([34, n, d, k])
    t0 = time.time()
    c_full, order = best_order(n, g.edges, rng)
    # sequence 1: drop the spins that are eliminated last, keep the same order
    seq1 = [c_full]
    for j in range(1, n):
        keep = order[: n - j]
        c = order_cost(n, induced(g.edges, keep), keep)
        seq1.append(c)
        if c < c_full - TAIL:
            break
    # sequence 2: drop the spin of highest remaining degree, search a new order each time
    seq2 = [c_full]
    keep = list(range(n))
    edges = list(g.edges)
    for j in range(1, n):
        deg = np.zeros(n, int)
        for a, b in edges:
            deg[a] += 1
            deg[b] += 1
        top = np.flatnonzero(deg == deg.max())
        v = int(rng.choice(top))
        keep.remove(v)
        edges = induced(edges, keep)
        if not edges:
            break
        c = best_order(n, edges, rng, restarts=2)[0]
        seq2.append(c)
        if c < c_full - TAIL:
            break

    def total(seq):  # log2 of sum_k 2 * 2^c_k
        s = np.array(seq)
        return float(1 + s.max() + np.log2(np.sum(2.0 ** (s - s.max()))))

    t1, t2 = total(seq1), total(seq2)
    return dict(n=n, d=d, graph=k, edges=len(g.edges), log2_amp=c_full,
                log2_sample_fixed=t1, log2_sample_research=t2, log2_sample=min(t1, t2),
                drop1_fixed=seq1[0] - seq1[1], drop1_research=seq2[0] - seq2[1],
                seconds=time.time() - t0)


def run(workers):
    from multiprocessing import Pool

    path = f"{OUT}/sampling.json"
    rows = json.load(open(path))["rows"] if os.path.exists(path) else []
    done = {(r["n"], r["d"], r["graph"]) for r in rows}
    tasks = [(n, d, k) for n in SIZES for d in DEGREES for k in range(GRAPHS)
             if d < n and (n, d, k) not in done]
    tasks.sort(key=lambda t: t[0] * t[1])
    print(len(tasks), "tasks", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks)):
            rows.append(r)
            if i % 20 == 0 or i == len(tasks) - 1:
                json.dump(dict(tail=TAIL, rows=rows), open(path, "w"), indent=1)
                print(i + 1, len(tasks), "%.0fs" % (time.time() - t0), flush=True)


def fit():
    rows = json.load(open(f"{OUT}/sampling.json"))["rows"]
    year = np.log2(1e18 * 3.156e7)
    res = []
    print("d  | amplitudes per sample (log2, mean+-std) by n | slope | n: 1e4 samples = 1 exascale-year | = 1 day")
    for d in sorted({r["d"] for r in rows}):
        sub = [r for r in rows if r["d"] == d]
        ns = sorted({r["n"] for r in sub})
        ratio = [np.array([r["log2_sample"] - r["log2_amp"] for r in sub if r["n"] == n]) for n in ns]
        x = np.array([r["n"] for r in sub], float)
        y = np.array([r["log2_sample"] for r in sub])
        a, b = np.polyfit(x, y, 1)
        need = year - np.log2(1e4)
        res.append(dict(d=d, slope=a, intercept=b, n_year=(need - b) / a,
                        n_day=(need - np.log2(365.25) - b) / a,
                        ratio_mean=float(np.mean(np.concatenate(ratio))),
                        ratio_std=float(np.std(np.concatenate(ratio))),
                        by_n={n: dict(mean=float(np.mean([r["log2_sample"] for r in sub if r["n"] == n])),
                                      std=float(np.std([r["log2_sample"] for r in sub if r["n"] == n], ddof=1)))
                              for n in ns}))
        print(f"{d:<2d} | " + " ".join(f"{v.mean():.2f}+-{v.std():.2f}" for v in ratio)
              + f" | {a:.3f} | {res[-1]['n_year']:.0f} | {res[-1]['n_day']:.0f}")
    json.dump(res, open(f"{OUT}/sampling_fit.json", "w"), indent=1)
    for d, n in ((12, 100), (16, 100), (12, 150)):
        v = np.array([r["log2_sample"] for r in rows if r["d"] == d and r["n"] == n])
        print(f"d={d} n={n}: log2 ops per sample {v.mean():.1f}+-{v.std(ddof=1):.1f}; "
              f"1e4 samples = {2 ** v.mean() * 1e4 / 1e18 / 86400:.3g} days at 1e18/s")


def validate(n=10, d=4, seed=0):
    """Exact check: the gate-by-gate chain reproduces |psi|^2 at every step, and the
    amplitudes equal sums over the spins of A only."""
    import networkx as nx

    rng = np.random.default_rng(seed)
    G = nx.random_regular_graph(d, n, seed=seed)
    edges = list(G.edges)
    th = rng.uniform(0.1, 0.6, len(edges)) * rng.choice([-1, 1], len(edges))
    ph = rng.uniform(-0.5, 0.5, n)
    z = np.array(np.meshgrid(*[[0, 1]] * n, indexing="ij")).reshape(n, -1)
    s = 1 - 2 * z
    Phi = sum(t * s[i] * s[j] for t, (i, j) in zip(th, edges)) + ph @ s
    psi = (np.exp(1j * Phi) / 2 ** (n / 2)).reshape((2,) * n)
    Hd = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    P = np.abs(psi) ** 2
    worst = 0.0
    for k in range(n):
        psi = np.moveaxis(np.tensordot(Hd, psi, axes=(1, k)), 0, k)
        w = np.abs(psi) ** 2
        pair = w + np.flip(w, axis=k)
        P = (P + np.flip(P, axis=k)) * w / pair
        worst = max(worst, np.abs(P - w).max())
        if k == 3:  # amplitude as a sum over the spins of A = {0..3} with the rest fixed
            x = (1, 0, 1, 1)
            zb = tuple(rng.integers(2, size=n - 4))
            sb = np.zeros(n)
            sb[4:] = 1 - 2 * np.array(zb)
            tot = 0
            for za in np.ndindex(2, 2, 2, 2):
                sb[:4] = 1 - 2 * np.array(za)
                phase = sum(t * sb[i] * sb[j] for t, (i, j) in zip(th, edges)) + ph @ sb
                tot += np.exp(1j * phase) * (-1) ** int(np.dot(x, za))
            direct = tot / 2 ** (n / 2) / 2 ** 2
            print("amplitude from spins of A only: difference", abs(direct - psi[x + zb]))
    out = np.abs(psi) ** 2
    print("chain distribution against |psi|^2: max difference over all steps", worst,
          "; final total variation", 0.5 * np.abs(P - out).sum())


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
    elif sys.argv[1] == "fit":
        fit()
    else:
        validate()
