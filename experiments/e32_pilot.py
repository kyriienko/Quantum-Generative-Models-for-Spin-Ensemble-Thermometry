"""E32 pilot: contraction cost of one amplitude of a one-layer IQP circuit on random
regular graphs, from a cotengra path search.

Network (Ising form): one hyper-index of dimension 2 per qubit, one 2x2 tensor per edge.
Vertex vectors are absorbed and do not change the cost. The cost does not depend on the
angles or on the output string.

    python experiments/e32_pilot.py [n] [repeats] [degrees comma-separated] [graphs]
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def network(g):
    import cotengra as ctg

    inputs = [(ctg.get_symbol(i), ctg.get_symbol(j)) for i, j in g.edges]
    size = {ctg.get_symbol(i): 2 for i in range(g.n)}
    return inputs, (), size


def tree_stats(tree):
    return dict(log2_ops=float(np.log2(float(tree.contraction_cost()))),
                width=float(tree.contraction_width()),
                slices=int(getattr(tree, "multiplicity", 1) or 1))


def search(g, repeats, methods, seed):
    import cotengra as ctg

    inputs, output, size = network(g)
    out = {}
    t0 = time.time()
    opt = ctg.HyperOptimizer(methods=methods, max_repeats=repeats, minimize="flops",
                             parallel=True, progbar=False, reconf_opts={}, optlib="random")
    tree = opt.search(inputs, output, size)
    out["plain"] = tree_stats(tree)
    out["plain"]["seconds"] = time.time() - t0
    try:
        scores = [float(s) for s in opt.scores]
        out["plain"]["score_best_by_quarter"] = [
            float(min(scores[: max(1, (k + 1) * len(scores) // 4)])) for k in range(4)]
    except Exception:
        pass
    for target in (30, 34):
        t0 = time.time()
        try:
            ts = tree.slice_and_reconfigure(target_size=2 ** target, inplace=False)
            st = tree_stats(ts)
        except Exception as ex:  # keep the pilot going
            st = dict(error=str(ex)[:200])
        st["seconds"] = time.time() - t0
        out[f"sliced_2^{target}"] = st
    return out


def main():
    from iqpgibbs.hardness import random_regular
    from networkx.algorithms.approximation import treewidth_min_fill_in
    import networkx as nx

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    repeats = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    degrees = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [5, 12]
    ngraph = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    methods = ["greedy", "random-greedy", "labels"]  # igraph methods not installed
    rows = []
    os.makedirs("results/e32", exist_ok=True)
    for d in degrees:
        for k in range(ngraph):
            rng = np.random.default_rng([32, n, d, k])
            g = random_regular(n, d, rng)
            G = nx.Graph(list(g.edges))
            tw, _ = treewidth_min_fill_in(G)
            r = dict(n=n, d=d, graph=k, edges=len(g.edges), treewidth_min_fill=int(tw))
            r.update(search(g, repeats, methods, k))
            rows.append(r)
            print(json.dumps(r), flush=True)
            json.dump(dict(methods=methods, repeats=repeats, rows=rows),
                      open(f"results/e32/pilot_n{n}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
