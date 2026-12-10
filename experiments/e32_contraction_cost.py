"""E32: contraction cost of one amplitude of a one-layer IQP circuit on random regular
graphs, against degree and number of qubits, with several graphs per point.

Network (Ising form): one hyper-index of dimension 2 per qubit, one 2x2 tensor per edge.
The cost does not depend on the angles or on the output string.

    python experiments/e32_contraction_cost.py run [workers]
    python experiments/e32_contraction_cost.py fit
"""
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
OUT = "results/e32"
SIZES = (20, 30, 40, 50, 60, 70, 80, 100, 120, 150, 200)
DEGREES = (3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24)
GRAPHS = 10
RESTARTS = 8


def elimination_cost(n, edges, rng, rule="fill", return_order=False):
    """Sum over spins in a greedy elimination order (minimum fill-in or minimum degree,
    ties broken at random). Eliminating a spin with k remaining neighbours makes a tensor
    on those k spins and costs 2^(k+1) operations. Returns (log2 operations, width)."""
    A = np.zeros((n, n), bool)
    for i, j in edges:
        A[i, j] = A[j, i] = True
    alive = np.ones(n, bool)
    logs = []
    order = []
    for _ in range(n):
        idx = np.flatnonzero(alive)
        deg = A[idx].sum(1)
        if rule == "fill":
            score = np.empty(len(idx))
            for t, v in enumerate(idx):
                nb = np.flatnonzero(A[v])
                k = len(nb)
                score[t] = (k * (k - 1) - A[np.ix_(nb, nb)].sum()) // 2
        else:
            score = deg.astype(float)
        best = np.flatnonzero(score == score.min())
        if rule == "fill" and len(best) > 1:  # among equal fill prefer low degree
            best = best[deg[best] == deg[best].min()]
        t = int(rng.choice(best))
        v = idx[t]
        nb = np.flatnonzero(A[v])
        logs.append(len(nb) + 1)
        order.append(int(v))
        A[np.ix_(nb, nb)] = True
        A[nb, nb] = False
        A[v, :] = False
        A[:, v] = False
        alive[v] = False
    logs = np.array(logs, float)
    m = logs.max()
    out = float(m + np.log2(np.sum(2.0 ** (logs - m)))), float(m - 1)
    return out + (order,) if return_order else out


def one(task):
    from iqpgibbs.hardness import random_regular

    n, d, k = task
    g = random_regular(n, d, np.random.default_rng([32, n, d, k]))
    rng = np.random.default_rng([33, n, d, k])
    t0 = time.time()
    out = dict(n=n, d=d, graph=k, edges=len(g.edges))
    for rule in ("fill", "degree"):
        runs = [elimination_cost(n, g.edges, rng, rule) for _ in range(RESTARTS)]
        ops = np.array([r[0] for r in runs])
        out[f"log2_ops_{rule}"] = float(ops.min())
        out[f"width_{rule}"] = float(min(r[1] for r in runs))
        out[f"restart_spread_{rule}"] = float(ops.max() - ops.min())
    out["log2_ops"] = min(out["log2_ops_fill"], out["log2_ops_degree"])
    out["width"] = min(out["width_fill"], out["width_degree"])
    out["seconds"] = time.time() - t0
    return out


def run(workers):
    from multiprocessing import Pool

    os.makedirs(OUT, exist_ok=True)
    path = f"{OUT}/sweep.json"
    rows = json.load(open(path))["rows"] if os.path.exists(path) else []
    done = {(r["n"], r["d"], r["graph"]) for r in rows}
    tasks = [(n, d, k) for n in SIZES for d in DEGREES for k in range(GRAPHS)
             if d < n and (n * d) % 2 == 0 and (n, d, k) not in done]
    tasks.sort(key=lambda t: t[0] * t[1])
    print(len(tasks), "tasks", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks)):
            rows.append(r)
            if i % 20 == 0 or i == len(tasks) - 1:
                json.dump(dict(restarts=RESTARTS, rows=rows), open(path, "w"), indent=1)
                print(i + 1, len(tasks), "%.0fs" % (time.time() - t0), r, flush=True)


def fit():
    rows = json.load(open(f"{OUT}/sweep.json"))["rows"]
    rng = np.random.default_rng(0)
    res = dict(points=[], slopes=[])
    for d in sorted({r["d"] for r in rows}):
        sub = [r for r in rows if r["d"] == d]
        for n in sorted({r["n"] for r in sub}):
            x = [r for r in sub if r["n"] == n]
            for key in ("log2_ops", "width"):
                v = np.array([r[key] for r in x], float)
                res["points"].append(dict(d=d, n=n, quantity=key, mean=v.mean(),
                                          std=v.std(ddof=1) if len(v) > 1 else 0.0,
                                          min=v.min(), max=v.max(), graphs=len(v)))
        for key in ("log2_ops", "width"):
            big = [r for r in sub if r["n"] >= 40]
            xs = np.array([r["n"] for r in big], float)
            ys = np.array([r[key] for r in big], float)
            if len(set(xs)) < 3:
                continue
            a, b = np.polyfit(xs, ys, 1)
            boot = []
            for _ in range(400):
                idx = rng.integers(len(xs), size=len(xs))
                if len(set(xs[idx])) > 1:
                    boot.append(np.polyfit(xs[idx], ys[idx], 1))
            boot = np.array(boot)
            res["slopes"].append(dict(d=d, quantity=key, slope=a, intercept=b,
                                      slope_err=boot[:, 0].std(), intercept_err=boot[:, 1].std(),
                                      resid=float(np.std(ys - a * xs - b))))
    json.dump(res, open(f"{OUT}/fit.json", "w"), indent=1)
    print("log2 operations per amplitude: mean +- std over graphs")
    ns = sorted({p["n"] for p in res["points"]})
    print("d   | " + " | ".join(f"n={n:<8d}" for n in ns) + " | slope per qubit")
    for d in sorted({p["d"] for p in res["points"]}):
        cells = []
        for n in ns:
            p = [q for q in res["points"] if q["d"] == d and q["n"] == n and q["quantity"] == "log2_ops"]
            cells.append(f"{p[0]['mean']:5.1f}+-{p[0]['std']:3.1f}" if p else "     -    ")
        s = [q for q in res["slopes"] if q["d"] == d and q["quantity"] == "log2_ops"]
        tail = f"{s[0]['slope']:.3f}+-{s[0]['slope_err']:.3f}" if s else "-"
        print(f"{d:<3d} | " + " | ".join(cells) + " | " + tail)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
    else:
        fit()
