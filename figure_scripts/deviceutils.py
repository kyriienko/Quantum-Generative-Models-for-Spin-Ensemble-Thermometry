"""Helpers for the processor-run figures: bare-circuit coefficients, the closed-form training
rule, error composition and confidence half-widths (copied from the run analysis)."""
import itertools
import math

import numpy as np


def neighbours(edges, n):
    nb = [set() for _ in range(n)]
    for a, b in edges:
        nb[a].add(b)
        nb[b].add(a)
    return nb


def c_coeff(S, edges, theta, max_cycles=18):
    """Bare-circuit value of <Z_S>.

    Only edges with exactly one end in S matter (the cut).  c_S = cos(2 theta)^|cut| times the
    sum over even subgraphs T of the cut of (-1)^(|T|/2) tan(2 theta)^|T|.  Without cycles in
    the cut this is cos(2 theta)^|cut|.
    """
    S = set(S)
    cut = [(a, b) for a, b in edges if (a in S) != (b in S)]
    if theta == 0 or not cut:
        return 1.0
    parent, via = {}, {}                  # spanning forest of the cut graph

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    tree_adj, extra = {}, []
    for k, (a, b) in enumerate(cut):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            tree_adj.setdefault(a, []).append((b, k))
            tree_adj.setdefault(b, []).append((a, k))
        else:
            extra.append(k)
    if len(extra) > max_cycles:
        raise ValueError("too many cycles in the cut of this set")

    def path_mask(a, b):                  # edges of the tree path from a to b, as a bit mask
        stack, seen = [(a, 0)], {a}
        while stack:
            u, m = stack.pop()
            if u == b:
                return m
            for v, k in tree_adj.get(u, []):
                if v not in seen:
                    seen.add(v)
                    stack.append((v, m | (1 << k)))
        raise RuntimeError

    basis = [path_mask(*cut[k]) | (1 << k) for k in extra]
    t = math.tan(2 * theta)
    total = 0.0
    for r in range(len(basis) + 1):
        for combo in itertools.combinations(basis, r):
            m = 0
            for b in combo:
                m ^= b
            w = bin(m).count("1")
            if w % 2 == 0:
                total += (-1) ** (w // 2) * t ** w
    return math.cos(2 * theta) ** len(cut) * total


def q_from_m(m, c):
    """Closed-form training rule."""
    return 0.5 * (1 - np.asarray(m) / np.asarray(c))


def compose(q1, q2):
    """Flip rate of two independent flips in sequence."""
    return q1 + q2 - 2 * q1 * q2


def hoeffding_halfwidth(c, n, M, delta=0.05):
    return math.sqrt(2 * math.log(2 * n / delta) / M) / (2 * np.abs(c))


def prediction_error(pred, q, se_q, sets):
    """Standard error of c_S prod_j (1 - 2 q_j) from the errors of the trained occupations."""
    rel = 2 * np.asarray(se_q) / (1 - 2 * np.asarray(q))
    return np.abs(pred) * np.array([np.sqrt((rel[list(S)] ** 2).sum()) for S in sets])
