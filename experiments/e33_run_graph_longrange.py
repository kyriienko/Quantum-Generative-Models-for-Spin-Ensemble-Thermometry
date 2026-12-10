"""E33: from the graph that was run on the processor to graphs that are hard to sample.

The 100 qubits and 143 couplers of the device run of
28 Nov 2026 (hardware_runs/results/design_G.json) are kept, and random long-range edges are
added until every qubit has degree d.  For each d and ten random completions:
  - the cost of one exact sample (E32 method, e32_sampling_cost.py);
  - the angle scale and the visibilities when the angles are drawn by the rule of the run
    (smallest single-qubit visibility 0.3), which is what the learning cost depends on.

    python experiments/e33_run_graph_longrange.py run [workers]
    python experiments/e33_run_graph_longrange.py table
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
OUT = os.path.join(ROOT, "results", "e33")
DESIGN = os.path.join(ROOT, "hardware_runs", "results", "design_G.json")
DEGREES = (4, 5, 6, 8, 10, 12, 16, 20)      # 4: the graph as run, nothing added
GRAPHS = 10
TAIL = 30


def base_graph():
    d = json.load(open(DESIGN))
    return len(d["used"]), [tuple(e) for e in d["EDGE_LIST"]]


def complete(n, edges, d, rng):
    """Add random edges until every vertex has degree d (a few vertices may stay one short)."""
    adj = [set() for _ in range(n)]
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    out = list(edges)
    for _ in range(200 * n):
        short = [v for v in range(n) if len(adj[v]) < d]
        if len(short) < 2:
            break
        a = int(rng.choice(short))
        cand = [v for v in short if v != a and v not in adj[a]]
        if not cand:
            # a is adjacent to every other short vertex: break one added edge to make room
            added = [e for e in out[len(edges):] if a not in e and e[0] not in adj[a] and e[1] not in adj[a]]
            if not added:
                break
            u, w = added[int(rng.integers(len(added)))]
            out.remove((u, w))
            adj[u].discard(w)
            adj[w].discard(u)
            for x in (u, w):
                if len(adj[a]) < d:
                    out.append((min(a, x), max(a, x)))
                    adj[a].add(x)
                    adj[x].add(a)
            continue
        b = int(rng.choice(cand))
        out.append((min(a, b), max(a, b)))
        adj[a].add(b)
        adj[b].add(a)
    return out


def sample_cost(n, edges, rng):
    """log2 operations of one amplitude and of one exact sample (as e32_sampling_cost.one)."""
    from e32_sampling_cost import best_order, induced, order_cost

    c_full, order = best_order(n, edges, rng)
    seq1 = [c_full]
    for j in range(1, n):
        keep = order[: n - j]
        c = order_cost(n, induced(edges, keep), keep)
        seq1.append(c)
        if c < c_full - TAIL:
            break
    seq2 = [c_full]
    keep, ee = list(range(n)), list(edges)
    for j in range(1, n):
        deg = np.zeros(n, int)
        for a, b in ee:
            deg[a] += 1
            deg[b] += 1
        v = int(rng.choice(np.flatnonzero(deg == deg.max())))
        keep.remove(v)
        ee = induced(ee, keep)
        if not ee:
            break
        c = best_order(n, ee, rng, restarts=2)[0]
        seq2.append(c)
        if c < c_full - TAIL:
            break

    def total(seq):
        s = np.array(seq)
        return float(1 + s.max() + np.log2(np.sum(2.0 ** (s - s.max()))))

    return c_full, min(total(seq1), total(seq2))


def visibilities(n, edges, theta, phi):
    c = np.cos(2 * np.asarray(phi, float))
    for (a, b), t in zip(edges, theta):
        f = math.cos(2 * t)
        c[a] *= f
        c[b] *= f
    return c


def graph_angles(n, edges, c_min, rng, delta=0.3, phase=math.pi / 16):
    """Edge angles s_e theta0 (1 + delta u_e), u uniform in [-1, 1], random signs s_e, and
    vertex phases +-phase, with theta0 set so that the least visible qubit has |c_j| = c_min."""
    a = 1 + delta * rng.uniform(-1, 1, len(edges))
    se = rng.choice([-1.0, 1.0], len(edges))
    phi = phase * rng.choice([-1.0, 1.0], n)
    lo, hi = 0.0, math.pi / 4 / a.max()
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.abs(visibilities(n, edges, mid * a, phi)).min() > c_min:
            lo = mid
        else:
            hi = mid
    return se * hi * a, phi, hi


def one(task):
    d, k = task
    n, base = base_graph()
    t0 = time.time()
    edges = base if d == 4 else complete(n, base, d, np.random.default_rng([33, d, k]))
    deg = np.bincount(np.array(edges).ravel(), minlength=n)
    amp, smp = sample_cost(n, edges, np.random.default_rng([34, d, k]))
    theta, phi, theta0 = graph_angles(n, sorted(edges), 0.3, np.random.default_rng([35, d, k]), delta=0.3,
                                            phase=np.pi / 16)
    vis = np.abs(visibilities(n, sorted(edges), theta, phi))
    return dict(d=d, graph=k, edges=len(edges), added=len(edges) - len(base), deg_min=int(deg.min()),
                deg_mean=float(deg.mean()), deg_max=int(deg.max()), log2_amp=amp, log2_sample=smp,
                theta0_over_pi=float(theta0 / np.pi), vis_min=float(vis.min()), vis_median=float(np.median(vis)),
                vis_max=float(vis.max()), seconds=time.time() - t0)


def run(workers):
    from multiprocessing import Pool

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "longrange.json")
    rows = json.load(open(path))["rows"] if os.path.exists(path) else []
    done = {(r["d"], r["graph"]) for r in rows}
    tasks = [(d, k) for d in DEGREES for k in range(GRAPHS if d > 4 else 1) if (d, k) not in done]
    print(len(tasks), "tasks", flush=True)
    t0 = time.time()
    with Pool(workers) as pool:
        for i, r in enumerate(pool.imap_unordered(one, tasks)):
            rows.append(r)
            json.dump(dict(design=DESIGN, rows=rows), open(path, "w"), indent=1)
            print(i + 1, len(tasks), r["d"], "%.1f" % r["log2_sample"], "%.0fs" % (time.time() - t0), flush=True)


def table():
    rows = json.load(open(os.path.join(OUT, "longrange.json")))["rows"]
    # the same quantity for random regular graphs of 100 qubits (E32)
    e32 = json.load(open(os.path.join(ROOT, "results", "e32", "sampling.json")))["rows"]
    print("d  | edges | degree min/mean | log2 ops per sample | random regular (E32) | 1e4 samples at 1e18/s | "
          "angle scale/pi | visibility min/median")
    for d in sorted({r["d"] for r in rows}):
        s = [r for r in rows if r["d"] == d]
        v = np.array([r["log2_sample"] for r in s])
        ref = np.array([r["log2_sample"] for r in e32 if r["n"] == 100 and r["d"] == d])
        sec = 2 ** v.mean() * 1e4 / 1e18
        t = "%.2g s" % sec if sec < 3600 else ("%.2g days" % (sec / 86400) if sec < 3.156e7 else "%.2g years" % (sec / 3.156e7))
        print(f"{d:<2d} | {np.mean([r['edges'] for r in s]):5.0f} | {min(r['deg_min'] for r in s)} / {np.mean([r['deg_mean'] for r in s]):.2f} | "
              f"{v.mean():5.1f} +- {v.std(ddof=1) if len(v) > 1 else 0:.1f} | "
              + (f"{ref.mean():5.1f} +- {ref.std(ddof=1):.1f}" if len(ref) else "     -     ")
              + f" | {t} | {np.mean([r['theta0_over_pi'] for r in s]):.4f} | "
              f"{np.mean([r['vis_min'] for r in s]):.2f} / {np.mean([r['vis_median'] for r in s]):.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 16)
    else:
        table()
