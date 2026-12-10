"""Cheap membership tests and geometry proposals from low-order statistics.

From empirical singletons and pairs (and optionally triples) of a dataset:

* :func:`sign_test`          -- D3: the connected pair correlation must carry the sign
  of the product of the two magnetisations;
* :func:`warmth_test`        -- D1: magnetisations and pair moments must stay below the
  kernel's own constants for the candidate graph (reference angles by default);
* :func:`ratio_lattice_test` -- D2 on the ratio scale (E14 version, half-widths
  amplified by ``1/|m|``), kept for comparison;
* :func:`lattice_test`       -- D2 on the moment scale: nearest lattice value ``a`` of
  ``m_jk`` to ``a m_j m_k`` in units of ``rho (1 + a(|m_j|+|m_k|))``;
* :func:`correlated_pairs`   -- the skeleton: pairs whose connected correlation exceeds
  ``z rho`` (no amplification);
* :func:`pi8_pair_ratios`    -- the closed-form ratio matrix of ``F_pi/8(E', A')`` (H13);
* :func:`structure_search_pi8` -- greedy local search for ``(E', A')`` minimising the pair
  chi-square ``sum (m_jk - R_jk m_j m_k)^2 / sigma_jk^2`` (the latent cancels);
* :func:`propose_graph`      -- skeleton, then the structure search (mode ``"pi8"``) or
  the triangle-free angle estimate (mode ``"free"``);
* :func:`triple_consistency` -- predicted vs empirical triple parities for a proposed
  circuit, after fitting the polarisations from the singletons.

All uncertainties are Hoeffding half-widths (first-order propagated where needed).
"""

from __future__ import annotations

import numpy as np

from . import exact
from . import moments as _moments
from .circuit import IQPSpec
from .conventions import T_ANGLE
from .graphs import Graph
from .sampling import unpack_signs


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def hoeffding(M, count, delta=0.05):
    if M is None:
        return 0.0
    return float(np.sqrt(2.0 * np.log(2.0 * count / delta) / M))


def histogram(samples, n):
    """Empirical distribution on ``2**n`` strings."""
    counts = np.bincount(np.asarray(samples, dtype=np.int64), minlength=1 << n).astype(float)
    return counts / counts.sum()


def empirical_low_order(samples, n):
    """``(m1, m2)``: singleton vector and pair-moment matrix (diagonal 1)."""
    s = unpack_signs(samples, n).astype(np.float64)
    m1 = s.mean(axis=0)
    m2 = (s.T @ s) / len(s)
    return m1, m2


def empirical_triples(samples, n, triples):
    s = unpack_signs(samples, n).astype(np.float64)
    return np.array([(s[:, i] * s[:, j] * s[:, k]).mean() for i, j, k in triples])


def exact_low_order(P, n):
    """Singletons and pair moments of a distribution (also of an empirical histogram)."""
    m = exact.fwht(np.asarray(P, float))
    m1 = m[[1 << j for j in range(n)]]
    m2 = np.ones((n, n))
    for j in range(n):
        for k in range(j + 1, n):
            m2[j, k] = m2[k, j] = m[(1 << j) | (1 << k)]
    return m1, m2


def exact_triples(P, n, triples):
    m = exact.fwht(np.asarray(P, float))
    return np.array([m[(1 << i) | (1 << j) | (1 << k)] for i, j, k in triples])


def all_triples(n):
    return [(i, j, k) for i in range(n) for j in range(i + 1, n) for k in range(j + 1, n)]


# ---------------------------------------------------------------------------
# D3: sign test
# ---------------------------------------------------------------------------
def sign_test(m1, m2, rho):
    """Pairs are *informative* when both magnetisations and the connected
    correlation are resolved beyond the radius; a violation is an informative pair
    whose connected correlation has the opposite sign to ``m_j m_k``."""
    n = len(m1)
    conn = m2 - np.outer(m1, m1)
    rows = []
    for j in range(n):
        for k in range(j + 1, n):
            informative = abs(m1[j]) > rho and abs(m1[k]) > rho and abs(conn[j, k]) > 3 * rho
            violated = informative and np.sign(conn[j, k]) != np.sign(m1[j] * m1[k])
            rows.append((j, k, bool(informative), bool(violated), float(conn[j, k])))
    n_inf = sum(r[2] for r in rows)
    n_viol = sum(r[3] for r in rows)
    return {"n_pairs": len(rows), "n_informative": n_inf, "n_violations": n_viol,
            "fraction_violated": (n_viol / n_inf) if n_inf else 0.0,
            "violations": [(j, k, c) for j, k, inf, v, c in rows if v]}


# ---------------------------------------------------------------------------
# D1: warmth test for a candidate graph at reference-like angles
# ---------------------------------------------------------------------------
def warmth_test(m1, m2, graph: Graph, rho, theta=T_ANGLE):
    """Most permissive bounds over masks: ``|m_j| <= cos(2 theta)^{d_j}`` and, for
    a pair, ``|m_jk| <= cos(2 theta)^{d_j + d_k - 2[jk in E]} * 2^{t_jk}`` with
    ``t_jk`` common neighbours (the even-subgraph count is at most ``2^t``).
    Exceedances are counted beyond the radius."""
    n = graph.n
    deg = graph.degree()
    adj = {v: set() for v in range(n)}
    for i, j in graph.edges:
        adj[i].add(j)
        adj[j].add(i)
    c = abs(np.cos(2.0 * theta))
    single_bound = np.array([c ** deg[j] for j in range(n)])
    single_exceed = [(j, float(abs(m1[j])), float(single_bound[j]))
                     for j in range(n) if abs(m1[j]) > single_bound[j] + rho]
    pair_exceed = []
    E = set(graph.edges)
    for j in range(n):
        for k in range(j + 1, n):
            t = len(adj[j] & adj[k])
            e = int((j, k) in E)
            b = c ** (deg[j] + deg[k] - 2 * e) * 2.0 ** t
            if abs(m2[j, k]) > b + rho:
                pair_exceed.append((j, k, float(abs(m2[j, k])), float(b)))
    return {"n_single_exceed": len(single_exceed), "n_pair_exceed": len(pair_exceed),
            "single_exceed": single_exceed, "pair_exceed": pair_exceed,
            "single_bounds": single_bound.tolist(),
            "passes": len(single_exceed) == 0 and len(pair_exceed) == 0}


# ---------------------------------------------------------------------------
# D2: ratio lattice (two scales)
# ---------------------------------------------------------------------------
def ratio_matrix(m1, m2, rho, min_signal=3.0):
    """``R_jk = m_jk / (m_j m_k)`` with a first-order half-width
    ``R (rho/|m_jk| + rho/|m_j| + rho/|m_k|)``; a pair is informative when all
    three moments exceed ``min_signal * rho``."""
    n = len(m1)
    R = np.ones((n, n))
    sig = np.zeros((n, n))
    inf = np.zeros((n, n), dtype=bool)
    for j in range(n):
        for k in range(j + 1, n):
            ok = abs(m1[j]) > min_signal * rho and abs(m1[k]) > min_signal * rho and abs(m2[j, k]) > min_signal * rho
            if ok:
                r = m2[j, k] / (m1[j] * m1[k])
                s = abs(r) * (rho / abs(m2[j, k]) + rho / abs(m1[j]) + rho / abs(m1[k]))
                R[j, k] = R[k, j] = r
                sig[j, k] = sig[k, j] = s
                inf[j, k] = inf[k, j] = True
    return R, sig, inf


def ratio_lattice_test(R, sig, informative, allowed=(1.0, 2.0, 4.0, 8.0), tol=2.0):
    """Ratio-scale version (E14): fraction of informative pairs whose ratio lies
    within ``tol`` half-widths of an allowed lattice value, and the largest
    normalised distance."""
    n = R.shape[0]
    dists = []
    rows = []
    for j in range(n):
        for k in range(j + 1, n):
            if informative[j, k]:
                d = min(abs(R[j, k] - a) for a in allowed)
                z = d / max(sig[j, k], 1e-12)
                nearest = min(allowed, key=lambda a: abs(R[j, k] - a))
                dists.append(z)
                rows.append((j, k, float(R[j, k]), float(sig[j, k]), float(nearest), float(z)))
    dists = np.array(dists)
    return {"n_informative": len(dists),
            "fraction_on_lattice": float(np.mean(dists <= tol)) if len(dists) else None,
            "max_z": float(dists.max()) if len(dists) else None,
            "rms_z": float(np.sqrt(np.mean(dists ** 2))) if len(dists) else None,
            "pairs": rows}


def lattice_test(m1, m2, rho, allowed=(1.0, 2.0, 4.0, 8.0), tol=2.0, min_signal=3.0):
    """Moment-scale version (5.2a): for every pair with both singletons resolved,
    the nearest lattice value ``a`` minimises ``|m_jk - a m_j m_k|``; distance in
    units of ``rho (1 + a (|m_j| + |m_k|))``."""
    n = len(m1)
    rows, zs = [], []
    for j in range(n):
        for k in range(j + 1, n):
            if abs(m1[j]) > min_signal * rho and abs(m1[k]) > min_signal * rho:
                prod = m1[j] * m1[k]
                a = min(allowed, key=lambda v: abs(m2[j, k] - v * prod))
                hw = rho * (1.0 + a * (abs(m1[j]) + abs(m1[k])))
                z = abs(m2[j, k] - a * prod) / hw
                zs.append(z)
                rows.append((j, k, float(a), float(z)))
    zs = np.array(zs)
    return {"n_informative": len(zs),
            "fraction_on_lattice": float(np.mean(zs <= tol)) if len(zs) else None,
            "max_z": float(zs.max()) if len(zs) else None,
            "rms_z": float(np.sqrt(np.mean(zs ** 2))) if len(zs) else None,
            "pairs": rows}


# ---------------------------------------------------------------------------
# Skeleton and structure search at the reference (5.2a, stages 1 and 2)
# ---------------------------------------------------------------------------
def correlated_pairs(m1, m2, rho, z=3.0):
    """Pairs whose connected correlation ``m_jk - m_j m_k`` exceeds ``z rho``."""
    n = len(m1)
    conn = m2 - np.outer(m1, m1)
    pairs = [(j, k, float(conn[j, k])) for j in range(n) for k in range(j + 1, n)
             if abs(conn[j, k]) > z * rho]
    return {"pairs": pairs, "edges": [(j, k) for j, k, _ in pairs],
            "n_positive": sum(1 for _, _, c in pairs if c > 0),
            "n_negative": sum(1 for _, _, c in pairs if c < 0)}


def pi8_pair_ratios(adj, marks):
    """Closed-form pair ratio matrix of ``F_pi/8(E', A')`` (H13):
    ``R_jk = 2^[jk in E'] (E_t + a_j a_k O_t)`` with ``t`` common neighbours,
    ``E_t = O_t = 2^(t-1)`` for ``t >= 1`` and ``E_0 = 1, O_0 = 0``."""
    A = np.asarray(adj, dtype=np.int64)
    a = np.asarray(marks, dtype=np.int64)
    t = A @ A
    aa = np.outer(a, a)
    R = np.where(t >= 1, 2.0 ** np.maximum(t - 1, 0) * (1 + aa), 1.0) * (2.0 ** A)
    np.fill_diagonal(R, 1.0)
    return R


def pair_chi2(m1, m2, R, M):
    """``sum_{j<k} (m_jk - R_jk m_j m_k)^2 / sigma_jk^2`` with
    ``sigma_jk^2 = (1 + R_jk^2 (m_j^2 + m_k^2)) / M`` (delta-method variance)."""
    n = len(m1)
    pred = R * np.outer(m1, m1)
    var = (1.0 + R ** 2 * np.add.outer(m1 ** 2, m1 ** 2)) / M
    iu = np.triu_indices(n, 1)
    return float(np.sum((m2[iu] - pred[iu]) ** 2 / var[iu]))


def structure_search_pi8(m1, m2, M, candidate_edges, rng=None, restarts=2, n_anneal=20000,
                         allow_marks=True, max_steps=500):
    """Search for ``(E', A')`` minimising :func:`pair_chi2`: simulated annealing over
    edge toggles (within ``candidate_edges``), mark flips and edge swaps, followed by
    a greedy polish; the best of ``restarts`` chains.  The landscape has many local
    minima because an edge and a both-marked distance-2 pair share ``R = 2`` (H13),
    so a purely greedy search is not enough.  Temperatures are relative to the
    chi-square of the empty graph, which makes the schedule scale-free in ``M``."""
    n = len(m1)
    cands = [(int(j), int(k)) for j, k in candidate_edges]
    cand_set = set(cands)
    if rng is None:
        rng = np.random.default_rng(0)

    iu = np.triu_indices(n, 1)
    mm_u = np.outer(m1, m1)[iu]
    ss_u = np.add.outer(m1 ** 2, m1 ** 2)[iu]
    m2_u = np.asarray(m2, float)[iu]

    def score(adj, marks):
        # same quantity as pair_chi2(m1, m2, pi8_pair_ratios(adj, marks), M), on the
        # upper triangle only
        t = (adj @ adj)[iu]
        aa = np.outer(marks, marks)[iu]
        R = np.where(t >= 1, 2.0 ** np.maximum(t - 1, 0) * (1 + aa), 1.0) * (2.0 ** adj[iu])
        res = m2_u - R * mm_u
        return float(M * np.sum(res * res / (1.0 + R * R * ss_u)))

    def toggle(adj, j, k):
        adj[j, k] = adj[k, j] = 1 - adj[j, k]

    def greedy(adj, marks, cur):
        for _ in range(max_steps):
            moves = []
            for j, k in cands:
                toggle(adj, j, k)
                moves.append((score(adj, marks), ("e", j, k)))
                toggle(adj, j, k)
            if allow_marks:
                for j in range(n):
                    marks[j] ^= 1
                    moves.append((score(adj, marks), ("m", j)))
                    marks[j] ^= 1
            if not moves:
                break
            f, mv = min(moves, key=lambda x: x[0])
            if f < cur - 1e-12:
                if mv[0] == "e":
                    toggle(adj, mv[1], mv[2])
                else:
                    marks[mv[1]] ^= 1
                cur = f
            else:
                break
        return cur

    empty = np.zeros((n, n), dtype=np.int64)
    scale = max(score(empty, np.zeros(n, dtype=np.int64)), 1e-300) / max(len(cands), 1)
    best = None
    for s in range(max(1, restarts)):
        adj = np.zeros((n, n), dtype=np.int64)
        marks = np.zeros(n, dtype=np.int64)
        if s > 0 or not cands:
            for j, k in cands:
                if rng.random() < 0.5:
                    adj[j, k] = adj[k, j] = 1
            if allow_marks:
                marks = (rng.random(n) < 0.5).astype(np.int64)
        cur = score(adj, marks)
        chain_best = (cur, adj.copy(), marks.copy())
        if cands and n_anneal > 0:
            T0, T1 = 0.5 * scale, 1e-4 * scale
            for it in range(n_anneal):
                T = T0 * (T1 / T0) ** (it / max(n_anneal - 1, 1))
                u = rng.random()
                if allow_marks and u < 0.2:
                    j = int(rng.integers(n))
                    marks[j] ^= 1
                    new = score(adj, marks)
                    if new <= cur or rng.random() < np.exp(-(new - cur) / T):
                        cur = new
                    else:
                        marks[j] ^= 1
                elif u < 0.85 or len(cands) < 2:
                    j, k = cands[int(rng.integers(len(cands)))]
                    toggle(adj, j, k)
                    new = score(adj, marks)
                    if new <= cur or rng.random() < np.exp(-(new - cur) / T):
                        cur = new
                    else:
                        toggle(adj, j, k)
                elif u < 0.93:
                    e1 = cands[int(rng.integers(len(cands)))]
                    e2 = cands[int(rng.integers(len(cands)))]
                    if adj[e1] == adj[e2]:
                        continue
                    toggle(adj, *e1)
                    toggle(adj, *e2)
                    new = score(adj, marks)
                    if new <= cur or rng.random() < np.exp(-(new - cur) / T):
                        cur = new
                    else:
                        toggle(adj, *e1)
                        toggle(adj, *e2)
                else:
                    # path move: exchange the pair (j,k) for the two-edge path j-l-k (or back)
                    j, k = cands[int(rng.integers(len(cands)))]
                    l = int(rng.integers(n))
                    if l in (j, k):
                        continue
                    e1 = (min(j, l), max(j, l))
                    e2 = (min(k, l), max(k, l))
                    if e1 not in cand_set or e2 not in cand_set:
                        continue
                    toggle(adj, j, k)
                    toggle(adj, *e1)
                    toggle(adj, *e2)
                    new = score(adj, marks)
                    if new <= cur or rng.random() < np.exp(-(new - cur) / T):
                        cur = new
                    else:
                        toggle(adj, j, k)
                        toggle(adj, *e1)
                        toggle(adj, *e2)
                if cur < chain_best[0]:
                    chain_best = (cur, adj.copy(), marks.copy())
        cur, adj, marks = chain_best[0], chain_best[1].copy(), chain_best[2].copy()
        cur = greedy(adj, marks, cur)
        if best is None or cur < best[0]:
            best = (cur, adj.copy(), marks.copy())
    chi2, adj, marks = best
    edges = [(j, k) for j in range(n) for k in range(j + 1, n) if adj[j, k]]
    npairs = n * (n - 1) // 2
    return {"edges": edges, "mask": [j for j in range(n) if marks[j]], "chi2": chi2,
            "chi2_per_pair": chi2 / npairs, "R": pi8_pair_ratios(adj, marks), "adj": adj}


def pi8_spec_from(n, edges, mask, name="proposed") -> IQPSpec:
    edges = tuple(sorted((min(j, k), max(j, k)) for j, k in edges))
    mask = set(mask)
    return IQPSpec(n=n, edges=edges, theta=tuple(T_ANGLE for _ in edges),
                   phi=tuple(T_ANGLE if j in mask else 0.0 for j in range(n)), name=name)


def propose_graph(m1, m2, rho, z=3.0, M=None, mode="pi8", rng=None, restarts=2, n_anneal=20000):
    """Stage 1: the correlated-pair skeleton.  Stage 2 (``mode="pi8"``): structure
    search for ``(E', A')`` within the skeleton; angles ``pi/8``.  ``mode="free"``:
    the skeleton is the graph and the triangle-free estimate
    ``theta_jk = arccos(R_jk^{-1/2}) / 2`` (``R_jk`` from the connected
    correlation) initialises the angles."""
    n = len(m1)
    sk = correlated_pairs(m1, m2, rho, z)
    if M is None:
        M = 1.0 / max(rho, 1e-12) ** 2
    out = {"skeleton": sk["edges"], "skeleton_positive": sk["n_positive"],
           "skeleton_negative": sk["n_negative"]}
    if mode == "pi8":
        ss = structure_search_pi8(m1, m2, M, sk["edges"], rng=rng, restarts=restarts, n_anneal=n_anneal)
        out.update({"edges": ss["edges"], "mask": ss["mask"], "chi2_per_pair": ss["chi2_per_pair"],
                    "R": ss["R"], "theta": {e: float(T_ANGLE) for e in ss["edges"]}})
    else:
        theta = {}
        for j, k, c in sk["pairs"]:
            prod = m1[j] * m1[k]
            r = 1.0 + c / prod if abs(prod) > 1e-12 else 1.0
            r = max(r, 1.0)
            theta[(j, k)] = float(0.5 * np.arccos(min(1.0, r ** -0.5)))
        out.update({"edges": sk["edges"], "mask": [], "theta": theta})
    return out


def triple_consistency(spec: IQPSpec, m1, m3, triples, rho1, rho3):
    """Fit ``r_j = m_j / c_j`` from the singletons, predict every triple parity
    ``c_S r_j r_k r_l`` and return normalised residuals against the empirical
    triples (radius ``rho3`` plus the propagated singleton radius)."""
    n = spec.n
    c1 = np.array([_moments.cut_term_moment(spec, (j,)) for j in range(n)])
    r = np.clip(m1 / c1, -1.0, 1.0)
    z = []
    for a, S in enumerate(triples):
        cS = _moments.cut_term_moment(spec, S)
        pred = cS * np.prod(r[list(S)])
        tau = abs(cS) * sum((rho1 / abs(c1[j])) * np.prod([abs(r[k]) for k in S if k != j]) for j in S)
        z.append((m3[a] - pred) / (rho3 + tau))
    z = np.array(z)
    return {"max_abs_z": float(np.max(np.abs(z))) if len(z) else 0.0,
            "rms_z": float(np.sqrt(np.mean(z ** 2))) if len(z) else 0.0, "z": z.tolist()}


def edge_recovery(found, true_edges):
    F = set((min(j, k), max(j, k)) for j, k in found)
    T = set((min(j, k), max(j, k)) for j, k in true_edges)
    return {"n_found": len(F), "true_found": len(F & T), "false": len(F - T), "missed": len(T - F),
            "precision": (len(F & T) / len(F)) if F else None,
            "recall": (len(F & T) / len(T)) if T else None, "exact": F == T}


# ---------------------------------------------------------------------------
# One-call report
# ---------------------------------------------------------------------------
def membership_report(m1, m2, graph: Graph, M, delta=0.05, theta=T_ANGLE, rng=None):
    n = graph.n
    rho1 = hoeffding(M, n, delta)
    rho2 = hoeffding(M, n * (n - 1) // 2, delta)
    rho = max(rho1, rho2)
    sgn = sign_test(m1, m2, rho)
    warm = warmth_test(m1, m2, graph, rho, theta)
    R, sig, inf = ratio_matrix(m1, m2, rho)
    lat = ratio_lattice_test(R, sig, inf)
    lat2 = lattice_test(m1, m2, rho)
    prop = propose_graph(m1, m2, rho, M=M, rng=rng)
    rec = edge_recovery(prop["edges"], graph.edges)
    skel = edge_recovery(prop["skeleton"], graph.edges)
    return {"rho": rho, "sign": {k: v for k, v in sgn.items() if k != "violations"},
            "sign_violations": sgn["violations"][:20],
            "warmth": {"passes": warm["passes"], "n_single_exceed": warm["n_single_exceed"],
                       "n_pair_exceed": warm["n_pair_exceed"]},
            "lattice": {k: v for k, v in lat.items() if k != "pairs"},
            "lattice_moment": {k: v for k, v in lat2.items() if k != "pairs"},
            "skeleton": skel,
            "proposal": {"n_edges": rec["n_found"], "true_edges_found": rec["true_found"],
                         "false_edges": rec["false"], "missed_edges": rec["missed"],
                         "mask": prop.get("mask"), "chi2_per_pair": prop.get("chi2_per_pair"),
                         "theta_mean": float(np.mean(list(prop["theta"].values()))) if prop["theta"] else None}}
