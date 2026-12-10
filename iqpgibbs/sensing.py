"""Sensing with unknown geometry (E21).

The register of ``n`` spins is prepared in a product state with polarisations ``r``,
evolves under one fixed commuting sequence ``U = H^n exp(i sum_e theta_e Z_j Z_k) H^n`` on a
graph ``G`` and is read out projectively.  The measured law is the XOR convolution of the
base kernel with the product input, ``p = p_0 *_xor B_q``, so its Walsh spectrum is
``p_hat(S) = c_S(G, theta) prod_{j in S} r_j``.  This module provides

* a fast exact maximum-likelihood fit of ``r`` for a known kernel, with the analytic
  gradient (:func:`ml_fit_r`), and the joint fit of ``(theta, r)`` for a known graph with
  unknown edge angles (:func:`ml_fit_theta_r`);
* graph selection within a candidate class by likelihood and by BIC
  (:func:`candidate_class`, :func:`select_graph`);
* the closed-form ratio estimator of an edge angle (:func:`ratio_angle`);
* two-condition fitting with parametric bootstrap intervals and a likelihood-ratio
  classifier (:func:`two_condition_fit`, :func:`lr_classify`);
* stress models that leave the family: readout flips, a residual edge, correlated dimer
  input, and a weak non-commuting ``XY`` exchange evaluated by dense matrix exponential
  (:func:`readout_flip_distribution`, :func:`dimer_latent_pmf`, :func:`xy_exchange_distribution`);
* the Fisher information of the output law and the product-input bound
  (:func:`fisher_output`, :func:`fisher_input`).

Everything is brute force at ``n <= 16`` (``2**n`` vectors; the Walsh transforms are
``O(n 2**n)``).
"""

from __future__ import annotations

import itertools
import time

import numpy as np
from scipy.optimize import minimize

from . import exact
from .circuit import IQPSpec
from .graphs import Graph, _mk
from .sampling import unpack_signs

R_MAX = 1.0 - 1e-7


# ---------------------------------------------------------------------------
# Spectra and the model distribution
# ---------------------------------------------------------------------------
def product_walsh(r) -> np.ndarray:
    """Walsh spectrum of the product input, ``w(S) = prod_{j in S} r_j`` (index = mask)."""
    w = np.ones(1)
    for rj in np.asarray(r, float):
        w = np.kron(np.array([1.0, rj]), w)  # new qubit becomes the high bit
    return w


def product_walsh_derivatives(r) -> np.ndarray:
    """``dw/dr_j`` for every ``j``: array ``[n, 2**n]``."""
    r = np.asarray(r, float)
    n = len(r)
    out = np.empty((n, 1 << n))
    for j in range(n):
        w = np.ones(1)
        for k in range(n):
            w = np.kron(np.array([0.0, 1.0]) if k == j else np.array([1.0, r[k]]), w)
        out[j] = w
    return out


def kernel_spectrum(spec: IQPSpec) -> np.ndarray:
    """Base coefficients ``c_S`` for every subset mask (unnormalised Walsh transform of ``p_0``)."""
    P0 = exact.p0(spec.edges, spec.theta, spec.phi, n=spec.n)
    return exact.fwht(P0)


def kernel_spectrum_and_grad(edges, theta, n, phi=None):
    """``c_S`` and ``dc_S/dtheta_e`` for every edge (``[E, 2**n]``)."""
    N = 1 << n
    phase = exact.base_phase(edges, theta, phi, n)
    amp = np.exp(1j * phase)
    a = exact.fwht(amp) / N
    P0 = np.abs(a) ** 2
    c = exact.fwht(P0)
    x = np.arange(N)
    dc = np.empty((len(edges), N))
    for e, (i, j) in enumerate(edges):
        chi = (1 - 2 * ((x >> i) & 1)) * (1 - 2 * ((x >> j) & 1))
        da = exact.fwht(1j * chi * amp) / N
        dP = 2.0 * np.real(np.conj(a) * da)
        dc[e] = exact.fwht(dP)
    return c, dc


def model_from_spectrum(c, r) -> np.ndarray:
    """``p = FWHT^{-1}(c . w_r)``."""
    N = len(c)
    p = exact.fwht(c * product_walsh(r)) / N
    return np.maximum(p, 0.0)


def histogram(samples, n) -> np.ndarray:
    return np.bincount(np.asarray(samples, np.int64), minlength=1 << n) / len(samples)


def nll(P_emp, p) -> float:
    """Per-sample negative log-likelihood ``-sum_x P_emp(x) log p(x)`` (nats)."""
    nz = P_emp > 0
    return float(-np.sum(P_emp[nz] * np.log(np.maximum(p[nz], 1e-300))))


# ---------------------------------------------------------------------------
# Maximum likelihood over the polarisations (known kernel)
# ---------------------------------------------------------------------------
def _nll_grad_r(r, c, P_emp, N):
    w = product_walsh(r)
    p = np.maximum(exact.fwht(c * w) / N, 1e-300)
    val = nll(P_emp, p)
    g = np.where(P_emp > 0, P_emp / p, 0.0)
    G = exact.fwht(g)
    dw = product_walsh_derivatives(r)
    grad = -(dw * (c * G)[None, :]).sum(axis=1) / N
    return val, grad


def singleton_start(P_emp, c, n) -> np.ndarray:
    """Inversion start ``r_j = m_hat_j / c_j`` (clipped; zero where ``c_j`` vanishes)."""
    N = 1 << n
    mh = exact.fwht(P_emp)
    r0 = np.zeros(n)
    for j in range(n):
        cj = c[1 << j]
        if abs(cj) > 1e-9:
            r0[j] = np.clip(mh[1 << j] / cj, -0.95, 0.95)
    return r0


def ml_fit_r(P_emp, c, n, r0=None, restarts=1, rng=None, maxiter=300):
    """Maximise the likelihood of the histogram ``P_emp`` over ``r`` for a fixed kernel
    spectrum ``c``.  Starts: the singleton inversion, then ``restarts`` random points.
    Returns ``dict(r, nll, p, starts)``."""
    N = 1 << n
    bounds = [(-R_MAX, R_MAX)] * n
    starts = [singleton_start(P_emp, c, n) if r0 is None else np.asarray(r0, float)]
    rng = np.random.default_rng(0) if rng is None else rng
    for _ in range(restarts):
        starts.append(rng.uniform(-0.6, 0.6, n))
    best = None
    vals = []
    for s in starts:
        res = minimize(_nll_grad_r, np.clip(s, -R_MAX, R_MAX), args=(c, P_emp, N), jac=True,
                       method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
        vals.append(float(res.fun))
        if best is None or res.fun < best.fun:
            best = res
    return {"r": best.x, "nll": float(best.fun), "p": model_from_spectrum(c, best.x),
            "start_values": vals, "random_start_won": bool(int(np.argmin(vals)) > 0)}


# ---------------------------------------------------------------------------
# Joint maximum likelihood over edge angles and polarisations (known graph)
# ---------------------------------------------------------------------------
def _nll_grad_theta_r(x, edges, n, P_emp, phi):
    E = len(edges)
    theta, r = x[:E], x[E:]
    N = 1 << n
    c, dc = kernel_spectrum_and_grad(edges, theta, n, phi)
    w = product_walsh(r)
    p = np.maximum(exact.fwht(c * w) / N, 1e-300)
    val = nll(P_emp, p)
    g = np.where(P_emp > 0, P_emp / p, 0.0)
    G = exact.fwht(g)
    dw = product_walsh_derivatives(r)
    grad_r = -(dw * (c * G)[None, :]).sum(axis=1) / N
    grad_t = -(dc * (w * G)[None, :]).sum(axis=1) / N
    return val, np.concatenate([grad_t, grad_r])


def ml_fit_theta_r(P_emp, edges, n, theta0, r0, theta_max=np.pi / 4, phi=None, restarts=1,
                   rng=None, maxiter=400):
    """Joint fit of per-edge angles in ``[0, theta_max]`` and polarisations."""
    E = len(edges)
    bounds = [(0.0, theta_max)] * E + [(-R_MAX, R_MAX)] * n
    starts = [np.concatenate([np.asarray(theta0, float), np.asarray(r0, float)])]
    rng = np.random.default_rng(0) if rng is None else rng
    for _ in range(restarts):
        starts.append(np.concatenate([rng.uniform(0.05, theta_max - 0.05, E), rng.uniform(-0.6, 0.6, n)]))
    best = None
    for s in starts:
        lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
        res = minimize(_nll_grad_theta_r, np.clip(s, lo, hi), args=(tuple(edges), n, P_emp, phi), jac=True,
                       method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
        if best is None or res.fun < best.fun:
            best = res
    return {"theta": best.x[:E], "r": best.x[E:], "nll": float(best.fun)}


# ---------------------------------------------------------------------------
# Candidate classes and graph selection
# ---------------------------------------------------------------------------
def _edge_key(edges):
    return tuple(sorted((min(a, b), max(a, b)) for a, b in edges))


def _is_connected(edges, n):
    adj = [[] for _ in range(n)]
    for a, b in edges:
        adj[a].append(b); adj[b].append(a)
    seen = {0}; stack = [0]
    while stack:
        v = stack.pop()
        for u in adj[v]:
            if u not in seen:
                seen.add(u); stack.append(u)
    return len(seen) == n


def graph_distances(edges, n):
    D = np.full((n, n), np.inf)
    for v in range(n):
        D[v, v] = 0
    for a, b in edges:
        D[a, b] = D[b, a] = 1
    for k in range(n):
        D = np.minimum(D, D[:, [k]] + D[[k], :])
    return D


def random_tree_maxdeg(n, rng, max_degree=3):
    """Random labelled spanning tree with bounded degree (random attachment)."""
    while True:
        order = rng.permutation(n)
        deg = np.zeros(n, int)
        edges = []
        for pos in range(1, n):
            v = int(order[pos])
            cand = [int(u) for u in order[:pos] if deg[u] < max_degree]
            if not cand:
                break
            u = int(rng.choice(cand))
            edges.append((u, v)); deg[u] += 1; deg[v] += 1
        if len(edges) == n - 1:
            return _edge_key(edges)


def candidate_class(true_graph: Graph, rng=None, n_random_trees=4, max_degree=3, max_size=40,
                    shortcut_distances=(2, 3)):
    """Candidate geometries built from the true graph: the graph itself, each edge removed,
    each shortcut at graph distance 2 or 3 added, the ring closure of the longest path, a
    star on the highest-degree vertex, and random bounded-degree spanning trees.  Distinct
    graphs only; the true graph is first.  Returns a list of :class:`Graph`."""
    rng = np.random.default_rng(0) if rng is None else rng
    n = true_graph.n
    E = _edge_key(true_graph.edges)
    out = [("true", E)]
    for e in E:
        out.append((f"minus_{e[0]}{e[1]}", tuple(x for x in E if x != e)))
    D = graph_distances(E, n)
    shortcuts = [(d, (a, b)) for a in range(n) for b in range(a + 1, n) for d in shortcut_distances if D[a, b] == d]
    shortcuts.sort()
    for d, e in shortcuts:
        out.append((f"plus_d{d}_{e[0]}{e[1]}", _edge_key(list(E) + [e])))
    # ring closure: join the two ends of a longest shortest path
    finite = np.where(np.isfinite(D), D, -1)
    a, b = np.unravel_index(int(np.argmax(finite)), finite.shape)
    if D[a, b] >= 2:
        out.append(("ring", _edge_key(list(E) + [(int(a), int(b))])))
    deg = np.bincount(np.array(E).ravel(), minlength=n)
    center = int(np.argmax(deg))
    out.append(("star", _edge_key([(center, v) for v in range(n) if v != center])))
    for t in range(n_random_trees):
        out.append((f"tree_{t}", random_tree_maxdeg(n, rng, max_degree)))
    seen = set(); graphs = []
    for name, edges in out:
        if edges in seen:
            continue
        seen.add(edges)
        graphs.append(_mk(edges, n, name))
    if len(graphs) > max_size:
        keep = [graphs[0]] + list(rng.choice(graphs[1:], size=max_size - 1, replace=False))
        graphs = keep
    return graphs


def note_candidates_n5():
    """The six candidates of the NMR note for the five-site chain 0-1-2-3-4."""
    chain = [(0, 1), (1, 2), (2, 3), (3, 4)]
    return [_mk(chain, 5, "chain"),
            _mk([(0, 1), (1, 2), (2, 3)], 5, "chain_minus_edge"),
            _mk(chain + [(1, 3)], 5, "chain_plus_shortcut"),
            _mk(chain + [(0, 4)], 5, "ring"),
            _mk([(2, 0), (2, 1), (2, 3), (2, 4)], 5, "star"),
            _mk([(0, 1), (1, 2), (1, 3), (3, 4)], 5, "branched")]


def spec_uniform(graph: Graph, theta, phi=0.0) -> IQPSpec:
    return IQPSpec(n=graph.n, edges=tuple(graph.edges), theta=tuple(float(theta) for _ in graph.edges),
                   phi=tuple(float(phi) for _ in range(graph.n)), name=graph.name)


class SpectrumCache:
    """Kernel spectra ``c`` per (graph edges, theta)."""

    def __init__(self):
        self._c = {}

    def get(self, graph: Graph, theta):
        key = (_edge_key(graph.edges), graph.n, round(float(theta), 12))
        if key not in self._c:
            self._c[key] = kernel_spectrum(spec_uniform(graph, theta))
        return self._c[key]


def select_graph(P_emp, candidates, theta, M, cache: SpectrumCache = None, rng=None, restarts=1):
    """Fit every candidate (angle ``theta`` known, ``r`` free) and rank by NLL and BIC."""
    cache = SpectrumCache() if cache is None else cache
    n = candidates[0].n
    rows = []
    for g in candidates:
        c = cache.get(g, theta)
        f = ml_fit_r(P_emp, c, n, restarts=restarts, rng=rng)
        k = n + len(g.edges)
        rows.append({"name": g.name, "edges": [list(e) for e in g.edges], "nll": f["nll"],
                     "bic": 2 * M * f["nll"] + k * np.log(M), "r": f["r"].tolist(),
                     "random_start_won": f["random_start_won"]})
    nlls = np.array([r["nll"] for r in rows])
    bics = np.array([r["bic"] for r in rows])
    base = rows[0]["nll"]
    for r in rows:
        r["excess_nll"] = M * (r["nll"] - base)
    return {"rows": rows, "best_nll": int(np.argmin(nlls)), "best_bic": int(np.argmin(bics)),
            "correct_nll": bool(np.argmin(nlls) == 0), "correct_bic": bool(np.argmin(bics) == 0)}


# ---------------------------------------------------------------------------
# Ratio estimator of an edge angle
# ---------------------------------------------------------------------------
def ratio_angle(m1, m2, edge, M=None):
    """``theta_hat = 0.5 arccos(R^{-1/2})`` with ``R = m_jk / (m_j m_k)`` and a delta-method
    standard error (binomial variances, covariances neglected).  Returns
    ``(theta_hat, se)``; ``se`` is ``nan`` when ``M`` is None."""
    j, k = edge
    prod = m1[j] * m1[k]
    if abs(prod) < 1e-12:
        return np.nan, np.nan
    R = m2[j, k] / prod
    Rc = max(R, 1.0 + 1e-12)
    th = 0.5 * np.arccos(min(1.0, Rc ** -0.5))
    if M is None:
        return float(th), np.nan
    var_R = R ** 2 * ((1 - m2[j, k] ** 2) / (M * m2[j, k] ** 2) + (1 - m1[j] ** 2) / (M * m1[j] ** 2)
                      + (1 - m1[k] ** 2) / (M * m1[k] ** 2))
    dth = Rc ** -1.5 / (4.0 * np.sqrt(max(1.0 - 1.0 / Rc, 1e-12)))
    return float(th), float(dth * np.sqrt(var_R))


def empirical_m1_m2(samples, n):
    s = unpack_signs(samples, n)
    return s.mean(axis=0), (s.T @ s) / len(s)


# ---------------------------------------------------------------------------
# Two conditions
# ---------------------------------------------------------------------------
def two_condition_fit(P_A, P_B, c, n, M, B=50, rng=None):
    """Fit ``r`` under conditions A and B on a shared kernel; parametric bootstrap of the
    difference ``Delta r = r_B - r_A`` (``B`` replicas of ``M`` records per condition)."""
    rng = np.random.default_rng(0) if rng is None else rng
    fA = ml_fit_r(P_A, c, n, rng=rng); fB = ml_fit_r(P_B, c, n, rng=rng)
    d = fB["r"] - fA["r"]
    reps = np.empty((B, n))
    N = 1 << n
    for b in range(B):
        xa = rng.choice(N, size=M, p=fA["p"] / fA["p"].sum())
        xb = rng.choice(N, size=M, p=fB["p"] / fB["p"].sum())
        ra = ml_fit_r(histogram(xa, n), c, n, r0=fA["r"], restarts=0)["r"]
        rb = ml_fit_r(histogram(xb, n), c, n, r0=fB["r"], restarts=0)["r"]
        reps[b] = rb - ra
    lo, hi = np.percentile(reps, [2.5, 97.5], axis=0)
    return {"r_A": fA["r"], "r_B": fB["r"], "p_A": fA["p"], "p_B": fB["p"], "delta": d,
            "delta_lo": lo, "delta_hi": hi, "sd": reps.std(axis=0)}


def lr_classify(p_A, p_B, batches):
    """Classify integer batches (array ``[n_batches, b]``) by the sign of the summed
    log-likelihood ratio; returns the fraction assigned to B."""
    llr = np.log(np.maximum(p_B, 1e-300)) - np.log(np.maximum(p_A, 1e-300))
    s = llr[np.asarray(batches, np.int64)].sum(axis=1)
    return (s > 0).astype(float)


# ---------------------------------------------------------------------------
# Stress models
# ---------------------------------------------------------------------------
def readout_flip_distribution(p, eps, n) -> np.ndarray:
    """Independent readout flips with probability ``eps`` on every qubit."""
    return exact.xor_convolve(p, exact.bernoulli(np.full(n, float(eps))))


def dimer_latent_pmf(r, blocks, kappa, n) -> np.ndarray:
    """Product input with a covariance ``kappa`` added inside each dimer block
    (``p(00) += kappa, p(11) += kappa, p(01) -= kappa, p(10) -= kappa``)."""
    q = (1.0 - np.asarray(r, float)) / 2.0
    covered = set()
    factors = []  # (qubits, pmf over local index with bit pos <-> qubits[pos])
    for (j, k) in blocks:
        pj = np.array([1 - q[j], q[j]]); pk = np.array([1 - q[k], q[k]])
        pmf = np.outer(pk, pj).ravel()  # index = zj + 2 zk
        pmf += kappa * np.array([1, -1, -1, 1])
        if pmf.min() < 0:
            raise ValueError("kappa too large for the marginals")
        factors.append(((j, k), pmf)); covered |= {j, k}
    for j in range(n):
        if j not in covered:
            factors.append(((j,), np.array([1 - q[j], q[j]])))
    P = np.ones(1); placed = []
    for qubits, pmf in factors:
        P = np.kron(pmf, P); placed += list(qubits)
    idx = np.arange(1 << n)
    src = np.zeros(1 << n, dtype=np.int64)
    for pos, j in enumerate(placed):
        src |= ((idx >> j) & 1) << pos
    return P[src]


def _dense_ops(n):
    I = np.eye(2); X = np.array([[0, 1], [1, 0]], complex)
    Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1.0, -1.0]).astype(complex)

    def op(single, j):
        out = np.ones((1, 1), complex)
        for k in range(n - 1, -1, -1):  # qubit n-1 is the most significant bit
            out = np.kron(out, single if k == j else I)
        return out
    return op, X, Y, Z


def xy_exchange_distribution(edges, theta, eps, r, n) -> np.ndarray:
    """Output law of ``U = H^n exp(i [sum_e theta Z_jZ_k + eps sum_e (X_jX_k + Y_jY_k)]) H^n``
    acting on the product input with polarisations ``r`` (dense, ``n <= 10``)."""
    from scipy.linalg import expm
    op, X, Y, Z = _dense_ops(n)
    Hd = np.zeros((1 << n, 1 << n), complex)
    for (j, k) in edges:
        Hd += theta * op(Z, j) @ op(Z, k) + eps * (op(X, j) @ op(X, k) + op(Y, j) @ op(Y, k))
    Hn = np.ones((1, 1))
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    for _ in range(n):
        Hn = np.kron(Hn, h)
    U = Hn @ expm(1j * Hd) @ Hn
    T = np.abs(U) ** 2
    return T @ exact.bernoulli((1.0 - np.asarray(r, float)) / 2.0)


# ---------------------------------------------------------------------------
# Fisher information
# ---------------------------------------------------------------------------
def fisher_output(c, r) -> np.ndarray:
    """Fisher information matrix of the output law with respect to ``r`` (per record)."""
    r = np.asarray(r, float); n = len(r); N = 1 << n
    p = np.maximum(model_from_spectrum(c, r), 1e-300)
    dw = product_walsh_derivatives(r)
    dp = np.array([exact.fwht(c * dw[j]) / N for j in range(n)])
    return (dp / p[None, :]) @ dp.T


def fisher_input(r) -> np.ndarray:
    """Fisher information of the product input itself: ``diag(1/(1 - r_j^2))``."""
    r = np.asarray(r, float)
    return np.diag(1.0 / (1.0 - r ** 2))


def fisher_gap_min_eig(c, r) -> float:
    """Smallest eigenvalue of ``F_input - F_output`` (non-negative by the data-processing bound)."""
    G = fisher_input(r) - fisher_output(c, r)
    return float(np.linalg.eigvalsh(0.5 * (G + G.T)).min())


# ---------------------------------------------------------------------------
# Instances
# ---------------------------------------------------------------------------
def pendant_tree(n_backbone: int, pendants) -> Graph:
    """Backbone ``0..n_backbone-1`` plus one pendant on each backbone site listed in
    ``pendants`` (pendant indices continue after the backbone)."""
    edges = [(i, i + 1) for i in range(n_backbone - 1)]
    nxt = n_backbone
    for b in pendants:
        edges.append((b, nxt)); nxt += 1
    return _mk(edges, nxt, f"pendant_tree_{n_backbone}_{len(pendants)}")


STRONG_PATTERN = np.array([0.80, -0.65, 0.72, 0.61, -0.75, 0.68, -0.62, 0.70, 0.66, -0.73])


def all_triples(n):
    return [t for t in itertools.combinations(range(n), 3)]


def empirical_subset_moments(samples, n, subsets):
    s = unpack_signs(samples, n)
    return np.array([np.prod(s[:, list(S)], axis=1).mean() for S in subsets])
