"""Molecular bitstring learning.

Setting.  A molecule of ``n`` spins on a graph with scalar couplings ``g_e`` (rad/s)
starts in the product state with polarisations ``r_j`` and evolves under the spin-echo
sequence ``U(t) = exp(-i t sum_e g_e X_j X_k)``, i.e. the package's dressing with edge
angles ``theta_e = g_e t`` and no vertex phases.  Site-resolved projective readout at
several durations ``t_l`` with ``M_l`` independent shots each gives the data.  By the
commuting-flip identity the output parity averages are

    m_S(t) = c_S(t; g) prod_{j in S} r_j,      c_j(t) = prod_{k ~ j} cos(2 g_jk t),

so the populations ``P_1j = (1 - r_j)/2`` and the couplings are learned from the
singleton trajectories (plus, optionally, the edge-pair trajectories) by weighted
least squares with the polarisations profiled out in closed form.

Contents:

* :class:`Molecule`, :func:`tree_molecule` -- the test molecules (backbone + pendants);
* closed-form coefficients and predictions (:func:`singleton_coefficients`,
  :func:`edge_pair_coefficients`, :func:`predict_singletons`, :func:`predict_moments`);
* :func:`moments_from_samples`, :class:`Setting`, :func:`simulate_settings`;
* :func:`fit_multitime` (grid-initialised L-BFGS-B over ``g``, analytic gradient),
  :func:`identifiability` (weighted Jacobian, Cramer-Rao bounds),
  :func:`bootstrap` (parametric refits);
* :class:`TreeSampler` -- exact two-replica sampler, marginals and log-probabilities of
  the base IQP distribution on a tree graph (``O(n)`` per shot, any ``n``);
* :func:`sample_output`, :func:`deploy_spec` -- fresh bitstrings and the deployable
  circuit of a learned model.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from . import exact
from . import moments as _moments
from .circuit import IQPSpec
from .sampling import ExactSampler, bernoulli_flips, pack_bits, unpack_signs

R_PATTERN_12 = (0.25, 0.30, 0.20, 0.28, 0.05, 0.03, 0.22, 0.04, 0.06, 0.02, 0.05, 0.03)


# ---------------------------------------------------------------------------
# Molecules
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Molecule:
    n: int
    edges: tuple          # ((j, k), ...) with j < k
    g: np.ndarray         # coupling per edge, rad/s (angle theta_e = g_e t)
    r: np.ndarray         # polarisation per site, r_j = P_0j - P_1j
    name: str = ""

    @property
    def q(self) -> np.ndarray:
        return (1.0 - self.r) / 2.0

    @property
    def J_hz(self) -> np.ndarray:
        return self.g / np.pi

    def spec(self, t: float) -> IQPSpec:
        return deploy_spec(self.g, t, self.edges, self.n, name=self.name)


def tree_edges(n_backbone: int):
    """Backbone ``0..n_b-1`` plus one pendant spin ``n_b + i`` on backbone site ``i``."""
    e = [(i, i + 1) for i in range(n_backbone - 1)]
    e += [(i, n_backbone + i) for i in range(n_backbone)]
    return tuple(sorted((min(a, b), max(a, b)) for a, b in e))


def tree_molecule(n_backbone: int, rng, J_range_hz=(3.0, 12.0), r_pattern=R_PATTERN_12,
                  scale: float = 1.0, name: str = "") -> Molecule:
    """Tree molecule with random scalar couplings in ``J_range_hz`` and the 12-site
    polarisation pattern tiled along the backbone (first six entries) and the pendants
    (last six), multiplied by ``scale``."""
    edges = tree_edges(n_backbone)
    J = rng.uniform(J_range_hz[0], J_range_hz[1], size=len(edges))
    pat = np.asarray(r_pattern, float)
    half = len(pat) // 2
    r_b = np.resize(pat[:half], n_backbone)
    r_p = np.resize(pat[half:], n_backbone)
    r = scale * np.concatenate([r_b, r_p])
    return Molecule(2 * n_backbone, edges, np.pi * J, r, name or f"tree{2 * n_backbone}")


# ---------------------------------------------------------------------------
# Closed-form coefficients and predictions
# ---------------------------------------------------------------------------
def _incidence(edges, n):
    inc = [[] for _ in range(n)]
    for idx, (a, b) in enumerate(edges):
        inc[a].append(idx)
        inc[b].append(idx)
    return inc


def singleton_coefficients(edges, g, times, n) -> np.ndarray:
    """``c_j(t) = prod_{k ~ j} cos(2 g_jk t)`` for every time; shape ``[T, n]``."""
    times = np.atleast_1d(np.asarray(times, float))
    g = np.asarray(g, float)
    cos = np.cos(2.0 * np.outer(times, g))            # [T, E]
    C = np.ones((len(times), n))
    for idx, (a, b) in enumerate(edges):
        C[:, a] *= cos[:, idx]
        C[:, b] *= cos[:, idx]
    return C


def edge_pair_coefficients(edges, g, times, n) -> np.ndarray:
    """``c_jk(t)`` for every edge of a triangle-free graph: the cut of ``{j, k}`` is the
    set of edges at ``j`` or ``k`` other than ``jk`` and admits no non-trivial even cover,
    so ``c_jk = c_j c_k / cos^2(2 g_jk t)``.  Shape ``[T, E]``."""
    times = np.atleast_1d(np.asarray(times, float))
    g = np.asarray(g, float)
    cos = np.cos(2.0 * np.outer(times, g))
    inc = _incidence(edges, n)
    out = np.ones((len(times), len(edges)))
    for idx, (a, b) in enumerate(edges):
        for e2 in inc[a]:
            if e2 != idx:
                out[:, idx] *= cos[:, e2]
        for e2 in inc[b]:
            if e2 != idx:
                out[:, idx] *= cos[:, e2]
    return out


def predict_singletons(r, g, times, edges, n) -> np.ndarray:
    return singleton_coefficients(edges, g, times, n) * np.asarray(r, float)[None, :]


def predict_edge_pairs(r, g, times, edges, n) -> np.ndarray:
    r = np.asarray(r, float)
    rr = np.array([r[a] * r[b] for a, b in edges])
    return edge_pair_coefficients(edges, g, times, n) * rr[None, :]


def predict_moments(r, g, t, subsets, edges, n) -> np.ndarray:
    """``m_S(t)`` for arbitrary subsets via the light-cone formula (exact, local)."""
    spec = deploy_spec(g, t, edges, n)
    r = np.asarray(r, float)
    return np.array([_moments.cut_term_moment(spec, S) * np.prod(r[list(S)]) for S in subsets])


def deploy_spec(g, t, edges, n, name="") -> IQPSpec:
    """The circuit that generates the model at duration ``t``: edge angles ``g_e t``."""
    return IQPSpec(n, tuple(tuple(e) for e in edges), tuple(float(x) for x in np.asarray(g) * t),
                   tuple([0.0] * n), name=name)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@dataclass
class Setting:
    t: float
    M: int
    m1: np.ndarray                      # singleton moments [n]
    m2: np.ndarray | None = None        # edge-pair moments [E]


def moments_from_samples(samples, n, edges, chunk=1_000_000):
    """Singleton and edge-pair moments of packed samples (chunked)."""
    samples = np.asarray(samples)
    M = len(samples)
    s1 = np.zeros(n)
    s2 = np.zeros(len(edges))
    ea = np.array([a for a, _ in edges])
    eb = np.array([b for _, b in edges])
    for i in range(0, M, chunk):
        s = unpack_signs(samples[i:i + chunk], n).astype(np.int64)
        s1 += s.sum(axis=0)
        s2 += (s[:, ea] * s[:, eb]).sum(axis=0)
    return s1 / M, s2 / M


def sample_output(edges, g, r, n, t, M, rng, method="auto", batch=200_000) -> np.ndarray:
    """``M`` fresh bitstrings of the model at duration ``t`` (packed integers):
    base sample of the circuit XOR independent input flips ``Bernoulli((1-r)/2)``."""
    spec = deploy_spec(g, t, edges, n)
    q = (1.0 - np.asarray(r, float)) / 2.0
    if method == "auto":
        method = "exact" if n <= 20 else "tree"
    if method == "exact":
        return ExactSampler(spec).sample(q, M, rng)
    z = TreeSampler(spec).sample(M, rng, batch=batch)
    y = bernoulli_flips(q, M, rng)
    return z ^ y


def simulate_settings(mol: Molecule, times, shots, rng, method="auto", with_pairs=True,
                      chunk=1_000_000):
    """Simulated experiment: ``shots[l]`` independent bitstrings at duration ``times[l]``,
    reduced to singleton (and edge-pair) moments."""
    out = []
    for t, M in zip(times, shots):
        M = int(M)
        s1 = np.zeros(mol.n)
        s2 = np.zeros(len(mol.edges))
        done = 0
        while done < M:
            Mc = min(chunk, M - done)
            x = sample_output(mol.edges, mol.g, mol.r, mol.n, t, Mc, rng, method=method)
            m1, m2 = moments_from_samples(x, mol.n, mol.edges)
            s1 += Mc * m1
            s2 += Mc * m2
            done += Mc
        out.append(Setting(float(t), M, s1 / M, s2 / M if with_pairs else None))
    return out


def shot_schedule(times, total, short_fraction=None):
    """Shots per duration: equal split, or ``short_fraction`` of the total at the shortest
    duration and the rest split equally over the others."""
    T = len(times)
    if short_fraction is None:
        return [int(total // T)] * T
    i0 = int(np.argmin(times))
    rest = int(total * (1 - short_fraction) // (T - 1))
    out = [rest] * T
    out[i0] = int(total * short_fraction)
    return out


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------
@dataclass
class FitResult:
    r: np.ndarray
    g: np.ndarray
    loss: float
    n_points: int
    seconds: float = 0.0
    restart_losses: list = field(default_factory=list)

    @property
    def chi2_per_point(self) -> float:
        return self.loss / max(self.n_points, 1)

    @property
    def J_hz(self) -> np.ndarray:
        return self.g / np.pi


def _stack(settings):
    times = np.array([s.t for s in settings])
    w = np.array([s.M for s in settings], float)
    m1 = np.stack([s.m1 for s in settings])
    m2 = np.stack([s.m2 for s in settings]) if all(s.m2 is not None for s in settings) else None
    return times, w, m1, m2


def profile_r(C, m1, w) -> np.ndarray:
    """Closed-form weighted least-squares polarisations given the coefficients."""
    num = (w[:, None] * C * m1).sum(0)
    den = (w[:, None] * C ** 2).sum(0)
    r = np.where(den > 0, num / np.maximum(den, 1e-300), 0.0)
    return np.clip(r, -1.0, 1.0)


def _singles_loss_grad(g, times, w, m1, edges, n, inc, need_grad=True):
    cos = np.cos(2.0 * np.outer(times, g))
    sin = np.sin(2.0 * np.outer(times, g))
    C = np.ones((len(times), n))
    for idx, (a, b) in enumerate(edges):
        C[:, a] *= cos[:, idx]
        C[:, b] *= cos[:, idx]
    r = profile_r(C, m1, w)
    res = m1 - r[None, :] * C                           # [T, n]
    loss = float((w[:, None] * res ** 2).sum())
    if not need_grad:
        return loss, None, r, C
    # envelope theorem: dL/dg at the profiled r
    grad = np.zeros(len(edges))
    for idx, (a, b) in enumerate(edges):
        for j in (a, b):
            # product of the other cosines at j
            other = np.ones(len(times))
            for e2 in inc[j]:
                if e2 != idx:
                    other *= cos[:, e2]
            dc = -2.0 * times * sin[:, idx] * other       # dc_j/dg_e
            grad[idx] += (w * (-2.0) * res[:, j] * r[j] * dc).sum()
    return loss, grad, r, C


def _pairs_loss(g, r, times, w, m2, edges, n):
    pred = predict_edge_pairs(r, g, times, edges, n)
    return float((w[:, None] * (m2 - pred) ** 2).sum())


def init_from_pair_ratios(settings, edges, n, g_max, grid_points=801, z_min=3.0):
    """Per-edge coupling start from the ratio theorem: on a triangle-free graph
    ``m_jk / (m_j m_k) = 1 / cos^2(2 g_jk t)`` independently of the polarisations, so each
    coupling is a one-dimensional weighted grid fit of ``m_j m_k / m_jk`` to
    ``cos^2(2 g t)`` over the durations whose three moments are resolved (``z_min``
    standard errors).  Edges with no resolved duration get the middle of the range."""
    times, w, m1, m2 = _stack(settings)
    if m2 is None:
        raise ValueError("pair moments are needed for the ratio initialisation")
    grid = np.linspace(0.0, g_max, grid_points)
    cos2 = np.cos(2.0 * np.outer(times, grid)) ** 2            # [T, G]
    g0 = np.full(len(edges), 0.5 * g_max)
    se = 1.0 / np.sqrt(w)
    for idx, (a, b) in enumerate(edges):
        mj, mk, mjk = m1[:, a], m1[:, b], m2[:, idx]
        ok = (np.abs(mj) > z_min * se) & (np.abs(mk) > z_min * se) & (np.abs(mjk) > z_min * se)
        if not ok.any():
            continue
        c_obs = (mj * mk) / mjk
        rel = ((1 - mjk ** 2) / (w * mjk ** 2) + (1 - mj ** 2) / (w * mj ** 2)
               + (1 - mk ** 2) / (w * mk ** 2))
        var_c = np.maximum(c_obs ** 2 * rel, 1e-12)
        score = (((c_obs[ok][:, None] - cos2[ok]) ** 2) / var_c[ok][:, None]).sum(0)
        g0[idx] = grid[int(np.argmin(score))]
    return g0


def init_by_tree_peeling(settings, edges, n, g_max, grid_points=801, root=0):
    """Coupling start on a tree from the singleton trajectories alone.  Processing the
    vertices leaves first, every vertex has all but its parent edge already set, so
    ``m_v(t) = r_v prod_{known} cos(2 g t) cos(2 g_parent t)`` is a one-dimensional
    weighted grid fit for ``g_parent`` with ``r_v`` profiled in closed form.  Raises
    ``ValueError`` if the graph is not a tree."""
    times, w, m1, _ = _stack(settings)
    E = len(edges)
    if E != n - 1:
        raise ValueError("tree peeling needs |E| = n - 1")
    adj = [[] for _ in range(n)]
    for idx, (a, b) in enumerate(edges):
        adj[a].append((b, idx))
        adj[b].append((a, idx))
    order, pedge, seen = [root], [-1] * n, [False] * n
    seen[root] = True
    i = 0
    while i < len(order):
        v = order[i]
        i += 1
        for u, idx in adj[v]:
            if not seen[u]:
                seen[u] = True
                pedge[u] = idx
                order.append(u)
    if len(order) != n:
        raise ValueError("tree peeling needs a connected graph")
    grid = np.linspace(0.0, g_max, grid_points)
    cosg = np.cos(2.0 * np.outer(times, grid))                 # [T, G]
    g0 = np.full(E, np.nan)
    for v in reversed(order[1:]):
        known = np.ones(len(times))
        for u, idx in adj[v]:
            if idx != pedge[v]:
                known = known * np.cos(2.0 * g0[idx] * times)
        X = known[:, None] * cosg                                # [T, G]
        num = (w[:, None] * m1[:, v][:, None] * X).sum(0)
        den = (w[:, None] * X ** 2).sum(0)
        r_g = np.clip(num / np.maximum(den, 1e-300), -1, 1)
        loss = (w[:, None] * (m1[:, v][:, None] - r_g[None, :] * X) ** 2).sum(0)
        g0[pedge[v]] = grid[int(np.argmin(loss))]
    return g0


def site_coupling_sets(settings, edges, n, g_max, grid_points=49, top=3, max_combos=400_000):
    """For every site, candidate sets of its incident couplings from its own trajectory.

    ``m_j(t) = r_j prod_i cos(2 g_i t)`` over the ``d_j`` edges at ``j`` does not say which
    coupling belongs to which edge, but it fixes the set.  All sorted ``d_j``-tuples on a
    grid are scored with ``r_j`` profiled out, the best few are refined locally, and up to
    ``top`` distinct sets are returned per site as ``[(loss, sorted couplings, r_j), ...]``.
    """
    times, w, m1, _ = _stack(settings)
    inc = _incidence(edges, n)
    out = []
    for j in range(n):
        d = len(inc[j])
        if d == 0:
            out.append([(0.0, np.zeros(0), float(profile_r(np.ones((len(times), 1)), m1[:, [j]], w)[0]))])
            continue
        G = grid_points
        while math.comb(G + d - 1, d) > max_combos and G > 8:
            G -= 1
        grid = np.linspace(0.0, g_max, G)
        cosg = np.cos(2.0 * np.outer(times, grid))                       # [T, G]
        mj = m1[:, j]
        combos = np.array(list(itertools.combinations_with_replacement(range(G), d)))
        score = np.empty(len(combos))
        for lo in range(0, len(combos), 100_000):
            c = combos[lo:lo + 100_000]
            X = np.ones((len(times), len(c)))
            for i in range(d):
                X *= cosg[:, c[:, i]]
            num = (w[:, None] * mj[:, None] * X).sum(0)
            den = (w[:, None] * X ** 2).sum(0)
            score[lo:lo + len(c)] = num ** 2 / np.maximum(den, 1e-300)   # loss = const - score

        def loss(gv):
            X = np.prod(np.cos(2.0 * np.outer(times, gv)), axis=1)
            num, den = (w * mj * X).sum(), (w * X * X).sum()
            return float((w * mj * mj).sum() - num * num / max(den, 1e-300))

        cands = []
        for idx in np.argsort(-score)[:40]:
            res = minimize(loss, grid[combos[idx]], method="L-BFGS-B", bounds=[(0, g_max)] * d)
            gs = np.sort(res.x)
            if all(np.abs(gs - c[1]).max() > 0.02 * g_max for c in cands):
                X = np.prod(np.cos(2.0 * np.outer(times, gs)), axis=1)
                r = float((w * mj * X).sum() / max((w * X * X).sum(), 1e-300))
                cands.append((float(res.fun), gs, r))
        cands.sort(key=lambda c: c[0])
        out.append(cands[:top])
    return out


def init_by_site_fits(settings, edges, n, g_max, grid_points=49, top=3, rng=None, tries=30):
    """Coupling start on any graph from the singleton trajectories alone.

    Every site yields the set of its incident couplings (:func:`site_coupling_sets`).  The
    coupling of edge ``(j, k)`` appears in the sets of both ``j`` and ``k``, so the sets are
    assigned to edges by minimising the mismatch between the two ends of every edge
    (coordinate descent over sites, each trying its candidate sets and all orderings).
    Returns the start ``g0`` (mean of the two ends, weighted by the squared polarisations).
    """
    rng = np.random.default_rng() if rng is None else rng
    sets = site_coupling_sets(settings, edges, n, g_max, grid_points, top)
    inc = _incidence(edges, n)
    other = [[(edges[e][0] if edges[e][1] == j else edges[e][1]) for e in inc[j]] for j in range(n)]
    options = []                 # per site: list of (values in the order of inc[j], weight)
    for j in range(n):
        opts = []
        for _, gs, r in sets[j]:
            for perm in set(itertools.permutations(range(len(gs)))):
                opts.append((gs[list(perm)], r * r + 1e-12))
        options.append(opts)
    pos = [{e: i for i, e in enumerate(inc[j])} for j in range(n)]

    def site_cost(j, opt, state):
        vals, wj = opt
        c = 0.0
        for i, e in enumerate(inc[j]):
            k = other[j][i]
            vk, wk = options[k][state[k]]
            c += wj * wk / (wj + wk) * (vals[i] - vk[pos[k][e]]) ** 2
        return c

    best_state, best_cost = None, math.inf
    for _ in range(tries):
        state = [int(rng.integers(len(options[j]))) for j in range(n)]
        for _sweep in range(50):
            changed = False
            for j in rng.permutation(n):
                costs = [site_cost(j, o, state) for o in options[j]]
                b = int(np.argmin(costs))
                if costs[b] < costs[state[j]] - 1e-15:
                    state[j], changed = b, True
            if not changed:
                break
        total = 0.5 * sum(site_cost(j, options[j][state[j]], state) for j in range(n))
        if total < best_cost:
            best_cost, best_state = total, list(state)
    g0 = np.zeros(len(edges))
    for e, (a, b) in enumerate(edges):
        va, wa = options[a][best_state[a]]
        vb, wb = options[b][best_state[b]]
        g0[e] = (wa * va[pos[a][e]] + wb * vb[pos[b][e]]) / (wa + wb)
    return g0


def fit_multitime(settings, edges, n, g_max, use_pairs=False, restarts=4, grid_points=241,
                  sweeps=3, rng=None, g0=None, maxiter=500, init="auto", chi2_target=2.0,
                  max_restarts=12) -> FitResult:
    """Joint fit of polarisations and couplings to the singleton (and optionally the
    edge-pair) trajectories: weighted least squares with weights ``M_l``, polarisations
    profiled out in closed form.  Starts (``init="auto"``): the tree-peeling
    initialisation (singletons only, tree graphs), the ratio-theorem initialisation (when
    pair moments are present) and random starts, each refined by
    coordinate-wise grid sweeps of every coupling on ``[0, g_max]`` and L-BFGS-B (analytic
    gradient for the singles term).  If the best fit has ``chi2`` per point above
    ``chi2_target``, further random starts are added up to ``max_restarts``."""
    rng = np.random.default_rng() if rng is None else rng
    times, w, m1, m2 = _stack(settings)
    inc = _incidence(edges, n)
    E = len(edges)
    grid = np.linspace(0.0, g_max, grid_points)

    def singles_only(gv):
        return _singles_loss_grad(gv, times, w, m1, edges, n, inc, need_grad=False)[0]

    def objective(gv):
        loss, grad, r, _ = _singles_loss_grad(gv, times, w, m1, edges, n, inc, need_grad=True)
        return loss, grad

    def objective_pairs(gv):
        loss, _, r, _ = _singles_loss_grad(gv, times, w, m1, edges, n, inc, need_grad=False)
        return loss + _pairs_loss(gv, r, times, w, m2, edges, n)

    use_pairs = bool(use_pairs and m2 is not None)
    n_points = m1.size + (m2.size if use_pairs else 0)
    t0 = time.time()

    def local(gv):
        if use_pairs:
            return minimize(objective_pairs, gv, method="L-BFGS-B", bounds=[(0, g_max)] * E,
                            options=dict(maxiter=maxiter))
        return minimize(objective, gv, jac=True, method="L-BFGS-B", bounds=[(0, g_max)] * E,
                        options=dict(maxiter=maxiter))

    def refine(gstart):
        """Local optimisation from the start as given and from its grid-swept version
        (the sweeps can leave a good basin, since the grid need not contain the start);
        the better of the two is kept."""
        gv = np.asarray(gstart, float).copy()
        res = local(gv)
        if grid_points and sweeps:
            for _ in range(sweeps):
                for e in range(E):
                    vals = np.empty(len(grid))
                    for k, gg in enumerate(grid):
                        gv[e] = gg
                        vals[k] = singles_only(gv)
                    gv[e] = grid[int(np.argmin(vals))]
            res2 = local(gv)
            if res2.fun < res.fun:
                res = res2
        return res

    starts = [np.asarray(g0, float)] if g0 is not None else []
    if g0 is None and init in ("auto", "peel") and len(edges) == n - 1:
        try:
            starts.append(init_by_tree_peeling(settings, edges, n, g_max))
        except ValueError:
            pass
    if g0 is None and (init == "site" or (init == "auto" and len(edges) != n - 1)):
        starts.append(init_by_site_fits(settings, edges, n, g_max, rng=rng))   # graphs with loops
    if g0 is None and init in ("auto", "ratio") and m2 is not None:
        starts.append(init_from_pair_ratios(settings, edges, n, g_max))
    while len(starts) < restarts:
        starts.append(rng.uniform(0.2 * g_max, 0.8 * g_max, size=E))
    best = None
    losses = []
    k = 0
    while k < len(starts):
        res = refine(starts[k])
        losses.append(float(res.fun))
        if best is None or res.fun < best.fun:
            best = res
        k += 1
        if k == len(starts) and best.fun / n_points > chi2_target and len(starts) < max_restarts:
            starts.append(rng.uniform(0.2 * g_max, 0.8 * g_max, size=E))
    g_hat = np.asarray(best.x, float)
    _, _, r_hat, _ = _singles_loss_grad(g_hat, times, w, m1, edges, n, inc, need_grad=False)
    return FitResult(r_hat, g_hat, float(best.fun), n_points, time.time() - t0, losses)


# ---------------------------------------------------------------------------
# Identifiability and uncertainty
# ---------------------------------------------------------------------------
def identifiability(r, g, times, shots, edges, n):
    """Weighted Jacobian of the singleton predictions with respect to ``(r, g)``
    (rows scaled by ``sqrt(M_l)``), its rank and condition number, and the Cramer-Rao
    standard errors from the pseudo-inverse of ``J^T J`` (Gaussian moments, variance
    ``1/M_l``).  Also the marginal (diagonal) Fisher information of every coupling."""
    r = np.asarray(r, float)
    g = np.asarray(g, float)
    times = np.atleast_1d(np.asarray(times, float))
    shots = np.atleast_1d(np.asarray(shots, float))
    inc = _incidence(edges, n)
    E = len(edges)
    T = len(times)
    cos = np.cos(2.0 * np.outer(times, g))
    sin = np.sin(2.0 * np.outer(times, g))
    C = singleton_coefficients(edges, g, times, n)
    Jm = np.zeros((T * n, n + E))
    for l in range(T):
        sw = np.sqrt(shots[l])
        for j in range(n):
            row = l * n + j
            Jm[row, j] = sw * C[l, j]
            for idx in inc[j]:
                other = 1.0
                for e2 in inc[j]:
                    if e2 != idx:
                        other *= cos[l, e2]
                Jm[row, n + idx] = sw * r[j] * (-2.0 * times[l] * sin[l, idx] * other)
    sv = np.linalg.svd(Jm, compute_uv=False)
    rank = int((sv > 1e-10 * sv[0]).sum())
    cov = np.linalg.pinv(Jm.T @ Jm)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    fisher_g = (Jm[:, n:] ** 2).sum(0)
    return dict(rank=rank, full_rank=(rank == n + E), cond=float(sv[0] / max(sv[-1], 1e-300)),
                singular_values=sv, se_r=se[:n], se_g=se[n:], fisher_g=fisher_g,
                se_g_marginal=1.0 / np.sqrt(np.maximum(fisher_g, 1e-300)))


def bootstrap(fitres: FitResult, settings, edges, n, g_max, B=20, rng=None, use_pairs=False,
              maxiter=200):
    """Parametric bootstrap: resample the moment vectors from the fitted model with the
    binomial variance ``(1 - m^2)/M_l`` and refit from the fitted couplings (no grid).
    Returns the bootstrap samples ``r_samples [B, n]``, ``g_samples [B, E]``."""
    rng = np.random.default_rng() if rng is None else rng
    times = np.array([s.t for s in settings])
    p1 = predict_singletons(fitres.r, fitres.g, times, edges, n)
    p2 = predict_edge_pairs(fitres.r, fitres.g, times, edges, n)
    rs, gs = [], []
    for _ in range(B):
        boot = []
        for l, s in enumerate(settings):
            sd1 = np.sqrt(np.clip(1 - p1[l] ** 2, 0, None) / s.M)
            m1 = p1[l] + rng.normal(size=n) * sd1
            m2 = None
            if s.m2 is not None:
                sd2 = np.sqrt(np.clip(1 - p2[l] ** 2, 0, None) / s.M)
                m2 = p2[l] + rng.normal(size=len(edges)) * sd2
            boot.append(Setting(s.t, s.M, m1, m2))
        fr = fit_multitime(boot, edges, n, g_max, use_pairs=use_pairs, restarts=1, grid_points=0,
                           sweeps=0, rng=rng, g0=fitres.g, maxiter=maxiter)
        rs.append(fr.r)
        gs.append(fr.g)
    return np.array(rs), np.array(gs)


def interval(samples, level=0.95):
    lo = np.quantile(samples, (1 - level) / 2, axis=0)
    hi = np.quantile(samples, 1 - (1 - level) / 2, axis=0)
    return lo, hi


def predicted_interval(r_samples, g_samples, t, subsets, edges, n, level=0.95):
    """Bootstrap interval of the predicted parity averages ``m_S(t)`` at a (withheld)
    duration: singletons and edges by closed form, other subsets by the light cone."""
    preds = []
    singles = [S for S in subsets if len(S) == 1]
    eset = {tuple(e): i for i, e in enumerate(edges)}
    for rb, gb in zip(r_samples, g_samples):
        row = []
        p1 = predict_singletons(rb, gb, [t], edges, n)[0]
        p2 = predict_edge_pairs(rb, gb, [t], edges, n)[0]
        other = [S for S in subsets if not (len(S) == 1 or tuple(sorted(S)) in eset)]
        po = predict_moments(rb, gb, t, other, edges, n) if other else []
        k = 0
        for S in subsets:
            Ss = tuple(sorted(S))
            if len(S) == 1:
                row.append(p1[Ss[0]])
            elif Ss in eset:
                row.append(p2[eset[Ss]])
            else:
                row.append(po[k])
                k += 1
        preds.append(row)
    preds = np.array(preds)
    lo, hi = interval(preds, level)
    return preds.mean(0), lo, hi


# ---------------------------------------------------------------------------
# Exact two-replica tree sampler
# ---------------------------------------------------------------------------
_Z = np.array([1, -1, 1, -1], float)     # replica 1 sign, state s = z + 2 z'
_ZP = np.array([1, 1, -1, -1], float)    # replica 2 sign


class TreeSampler:
    """Exact sampler, marginals and probabilities of the base distribution
    ``k(b) = |<b|U|0>|^2`` of an IQP dressing whose graph is a tree.

    ``|<b|U|0>|^2 = 4^{-n} sum_{z, z'} prod_e e^{i theta_e (z_j z_k - z'_j z'_k)}
    prod_j e^{i phi_j (z_j - z'_j)} (z_j z'_j)^{b_j}``: a two-replica tree model with four
    states per site.  Summing a site's bit gives the factor ``2 [z_j = z'_j]``.  Upward
    messages with every bit summed are computed once; shots are drawn top-down
    (forward-filter backward-sample along the tree), ``O(16 n)`` per shot, vectorised
    over shots.  Validated against :func:`iqpgibbs.exact.p0` in the tests."""

    def __init__(self, spec: IQPSpec, root: int = 0):
        self.spec = spec
        n = spec.n
        self.n = n
        if len(spec.edges) != n - 1:
            raise ValueError("TreeSampler needs a tree (|E| = n - 1)")
        adj = [[] for _ in range(n)]
        for idx, (a, b) in enumerate(spec.edges):
            adj[a].append((b, idx))
            adj[b].append((a, idx))
        order, parent, pedge, seen = [root], [-1] * n, [-1] * n, [False] * n
        seen[root] = True
        i = 0
        while i < len(order):
            v = order[i]
            i += 1
            for u, idx in adj[v]:
                if not seen[u]:
                    seen[u] = True
                    parent[u] = v
                    pedge[u] = idx
                    order.append(u)
        if len(order) != n:
            raise ValueError("TreeSampler needs a connected graph")
        self.order, self.parent, self.pedge = order, parent, pedge
        self.children = [[] for _ in range(n)]
        for v in order[1:]:
            self.children[parent[v]].append(v)
        zz = np.outer(_Z, _Z) - np.outer(_ZP, _ZP)
        self.W = [np.exp(1j * th * zz) for th in spec.theta]       # [4, 4], symmetric
        self.f_sum = 2.0 * (_Z == _ZP).astype(complex)
        self.f_obs = [[np.exp(1j * ph * (_Z - _ZP)) * (_Z * _ZP) ** b for b in (0, 1)]
                      for ph in spec.phi]
        self.mu = self._upward({})[1]

    def _upward(self, obs):
        """Messages to parents with the bits in ``obs`` fixed and the others summed.
        Returns ``(total, messages)``; ``total / 4^n`` is the joint probability of ``obs``."""
        msg = [None] * self.n
        total = None
        for v in reversed(self.order):
            f = self.f_obs[v][obs[v]] if v in obs else self.f_sum
            vec = f.copy()
            for c in self.children[v]:
                vec = vec * msg[c]
            if self.parent[v] < 0:
                total = vec.sum()
            else:
                msg[v] = self.W[self.pedge[v]] @ vec
        return total, msg

    def prob(self, obs: dict) -> float:
        """Joint probability of the fixed bits ``obs = {site: bit}`` (others marginalised)."""
        total, _ = self._upward(obs)
        return float(np.real(total) / 4.0 ** self.n)

    def block_distribution(self, sites) -> np.ndarray:
        """Exact marginal over ``2**len(sites)`` assignments (bit ``i`` of the index is the
        bit of ``sites[i]``)."""
        sites = list(sites)
        out = np.empty(1 << len(sites))
        for idx in range(len(out)):
            obs = {s: (idx >> i) & 1 for i, s in enumerate(sites)}
            out[idx] = self.prob(obs)
        return out

    def logp(self, x: int) -> float:
        return float(np.log(self.prob({j: (int(x) >> j) & 1 for j in range(self.n)})))

    def sample(self, M, rng, batch=200_000) -> np.ndarray:
        out = []
        done = 0
        while done < M:
            m = min(batch, M - done)
            out.append(self._sample_batch(m, rng))
            done += m
        return np.concatenate(out)

    @staticmethod
    def _norm_rows(d):
        scale = np.abs(d).max(axis=1, keepdims=True)
        return d / np.where(scale > 0, scale, 1.0)

    def _sample_batch(self, m, rng):
        """Depth-first forward-filter backward-sample.  Visiting ``v`` with the downward
        message ``delta_v`` (ancestor bits fixed, everything else summed) draws ``b_v``,
        then visits each child in turn; a finished subtree returns its *conditioned*
        upward message (its sampled bits fixed), which the later siblings use."""
        n = self.n
        bits = np.zeros((m, n), dtype=np.uint8)
        stack = []  # explicit DFS: frames (v, delta_v, fv, child index, cond msgs)

        def draw(v, dv):
            pc = np.ones(4, complex)
            for c in self.children[v]:
                pc = pc * self.mu[c]
            base = dv * pc[None, :]
            p0 = (base * self.f_obs[v][0][None, :]).sum(1).real
            p1 = (base * self.f_obs[v][1][None, :]).sum(1).real
            tot = p0 + p1
            pr1 = np.clip(np.where(tot > 0, p1 / np.where(tot > 0, tot, 1.0), 0.5), 0.0, 1.0)
            bv = rng.random(m) < pr1
            bits[:, v] = bv
            return np.where(bv[:, None], self.f_obs[v][1][None, :], self.f_obs[v][0][None, :])

        root = self.order[0]
        d0 = np.ones((m, 4), complex)
        stack.append([root, d0, draw(root, d0), 0, {}])
        while stack:
            v, dv, fv, k, cond = stack[-1]
            ch = self.children[v]
            if k < len(ch):
                c = ch[k]
                stack[-1][3] = k + 1
                others = np.ones((m, 4), complex)
                for c2 in ch:
                    if c2 == c:
                        continue
                    others = others * (cond[c2] if c2 in cond else self.mu[c2][None, :])
                dc = self._norm_rows((dv * fv * others) @ self.W[self.pedge[c]])
                stack.append([c, dc, draw(c, dc), 0, {}])
            else:
                stack.pop()
                if stack:
                    vec = fv
                    for c2 in ch:
                        vec = vec * cond[c2]
                    stack[-1][4][v] = self._norm_rows(vec @ self.W[self.pedge[v]])
        return pack_bits(bits)


def block_output_distribution(sampler: TreeSampler, sites, r) -> np.ndarray:
    """Exact marginal of the *output* ``x = b XOR y`` on ``sites``: the base block marginal
    XOR-convolved with the independent flips of those sites."""
    sites = list(sites)
    q = (1.0 - np.asarray(r, float)[sites]) / 2.0
    return exact.xor_convolve(sampler.block_distribution(sites), exact.bernoulli(q))
