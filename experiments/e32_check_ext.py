"""E32 extension (10 Dec 2026): two checks of the operation counts.

(1) search: the general contraction-tree search of e32_pilot.py on more graphs
    (100 qubits, degree 12, 16, 20, three graphs each), next to the elimination
    count of e32_contraction_cost.py on the same graphs.
    Writes results/e32/pilot_ext_n100.json (rows are added as they finish).

(2) timed: amplitudes that are actually contracted, on random regular graphs
    small enough for this machine.  Stores the counted operations, the wall time
    and the value, and checks the value against brute force at 20 qubits.
    Writes results/e32/timed.json.

    python experiments/e32_check_ext.py search
    python experiments/e32_check_ext.py timed
"""
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "e32")


def elim(n, edges, k):
    from experiments.e32_contraction_cost import elimination_cost, RESTARTS
    rng = np.random.default_rng([33, n, len(edges), k])
    best = (np.inf, None)
    for rule in ("fill", "degree"):
        for _ in range(RESTARTS):
            ops, width = elimination_cost(n, edges, rng, rule)
            if ops < best[0]:
                best = (ops, width)
    return dict(log2_ops=float(best[0]), width=float(best[1]))


def search_part():
    import cotengra as ctg
    from experiments.e32_pilot import network, tree_stats
    from iqpgibbs.hardness import random_regular

    def search(g, repeats, methods, seed):
        # as e32_pilot.search without the slicing step, which took an hour per graph at degree 12
        inputs, output, size = network(g)
        t0 = time.time()
        opt = ctg.HyperOptimizer(methods=methods, max_repeats=repeats, minimize="flops",
                                 parallel=True, progbar=False, reconf_opts={}, optlib="random")
        st = tree_stats(opt.search(inputs, output, size))
        st["seconds"] = time.time() - t0
        return dict(plain=st)
    path = os.path.join(OUT, "pilot_ext_n100.json")
    rows = json.load(open(path))["rows"] if os.path.exists(path) else []
    done = {(r["d"], r["graph"]) for r in rows}
    n, repeats = 100, 256
    for d, k in ((12, 1), (16, 0), (20, 0), (12, 2), (16, 1), (20, 1)):
        if True:
            if (d, k) in done:
                continue
            g = random_regular(n, d, np.random.default_rng([32, n, d, k]))
            r = dict(n=n, d=d, graph=k, edges=len(g.edges), elimination=elim(n, g.edges, k))
            r.update(search(g, repeats, ["greedy", "random-greedy", "labels"], k))
            rows.append(r)
            print(json.dumps(r), flush=True)
            json.dump(dict(repeats=repeats, rows=rows), open(path, "w"), indent=1)


def amplitude_network(n, edges, theta, phi, x):
    """<x| H^n D H^n |0> = 2^-n sum_s (-1)^(x.s) exp(i sum theta s s + i sum phi s),
    s = +-1.  One hyper-index per spin, one 2x2 tensor per edge, one vector per spin."""
    import cotengra as ctg
    sgn = np.array([1.0, -1.0])
    inputs, arrays = [], []
    for (i, j), t in zip(edges, theta):
        inputs.append((ctg.get_symbol(i), ctg.get_symbol(j)))
        arrays.append(np.exp(1j * t * np.outer(sgn, sgn)))
    for j in range(n):
        inputs.append((ctg.get_symbol(j),))
        arrays.append(0.5 * np.exp(1j * phi[j] * sgn) * (sgn if x[j] else np.ones(2)))
    size = {ctg.get_symbol(i): 2 for i in range(n)}
    return inputs, size, arrays


def brute(n, edges, theta, phi, x):
    s = 1 - 2 * ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1)
    ph = s @ phi
    for (i, j), t in zip(edges, theta):
        ph = ph + t * s[:, i] * s[:, j]
    return np.sum(np.exp(1j * ph) * np.prod(np.where(np.array(x, bool), s, 1), axis=1)) / 2 ** n


def timed_part():
    import cotengra as ctg
    from iqpgibbs.hardness import random_regular
    path = os.path.join(OUT, "timed.json")
    rows = json.load(open(path))["rows"] if os.path.exists(path) else []
    done = {(r["n"], r["d"]) for r in rows}
    cases = [(20, 5), (40, 5), (50, 5), (60, 5), (70, 5), (30, 12), (40, 12)]
    for n, d in cases:
        if (n, d) in done:
            continue
        rng = np.random.default_rng([34, n, d])
        g = random_regular(n, d, rng)
        edges = [tuple(e) for e in g.edges]
        theta = rng.uniform(0.1, 0.4, len(edges))
        phi = rng.uniform(0.1, 0.4, n)
        x = rng.integers(0, 2, n)
        inputs, size, arrays = amplitude_network(n, edges, theta, phi, x)
        opt = ctg.HyperOptimizer(methods=["greedy", "random-greedy", "labels"], max_repeats=64,
                                 minimize="flops", parallel=False, progbar=False, optlib="random")
        tree = opt.search(inputs, (), size)
        r = dict(n=n, d=d, edges=len(edges), elimination=elim(n, edges, 0),
                 log2_ops_tree=float(np.log2(float(tree.contraction_cost()))),
                 width_tree=float(tree.contraction_width()))
        if r["log2_ops_tree"] > 34 or r["width_tree"] > 28:
            r["skipped"] = "too large to execute here"
        else:
            t0 = time.perf_counter()
            val = complex(tree.contract(arrays))
            r["seconds"] = time.perf_counter() - t0
            r["amplitude_abs"] = abs(val)
            r["ops_per_second"] = 2 ** r["log2_ops_tree"] / r["seconds"]
            if n <= 20:
                r["brute_force_difference"] = abs(val - brute(n, edges, theta, phi, x))
        rows.append(r)
        print(json.dumps(r), flush=True)
        json.dump(dict(rows=rows), open(path, "w"), indent=1)


if __name__ == "__main__":
    dict(search=search_part, timed=timed_part)[sys.argv[1]]()
