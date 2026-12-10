"""Exact-TV oracle fits, classical baselines, the deconvolution test and the reverse
map.

Model: ``p = k_{theta,phi} * p_latent`` (XOR convolution of the base kernel with a
latent from :mod:`iqpgibbs.latent`).  Circuit parametrisations
(:class:`CircuitFamily`):

* ``fixed``     -- angles given (no circuit parameters; the ``F_pi/8(G, A)`` family
  with a mask is handled by :func:`fit_pi8_masks`);
* ``anchored``  -- ``|theta_e - pi/8| <= delta``, ``phi_j in [0, pi/8 + delta]`` (the
  mask becomes a continuous local angle: near 0 unmarked, near pi/8 marked);
* ``two_angle`` -- one common edge angle and one common local angle on every vertex;
* ``free``      -- every ``theta_e`` and ``phi_j`` in ``[0, pi/4)``.

All fits minimise the exact total variation to the target (or the KL divergence when
``objective="kl"``) with L-BFGS-B and finite-difference gradients, from several random
starts; they are upper bounds on the true best fit.  Everything is brute force at
``n <= 16``.
"""

from __future__ import annotations

import itertools
import time

import numpy as np

from . import exact
from . import latent as _latent
from . import moments as _moments
from .circuit import IQPSpec
from .conventions import T_ANGLE, _popcount64
from .graphs import Graph

ANGLE_MAX = np.pi / 4 - 1e-3


# ---------------------------------------------------------------------------
# Circuit parametrisations
# ---------------------------------------------------------------------------
class CircuitFamily:
    def __init__(self, graph: Graph, kind: str, delta: float = None, theta=None, phi=None):
        self.graph = graph
        self.n = graph.n
        self.edges = tuple(graph.edges)
        self.kind = kind
        self.delta = delta
        E = len(self.edges)
        if kind == "fixed":
            self._theta = np.broadcast_to(np.asarray(theta, float), E).copy()
            self._phi = np.broadcast_to(np.asarray(phi, float), self.n).copy()
            self._bounds = []
        elif kind == "anchored":
            if delta is None:
                raise ValueError("anchored needs delta")
            lo, hi = T_ANGLE - delta, min(T_ANGLE + delta, ANGLE_MAX)
            self._bounds = [(lo, hi)] * E + [(0.0, hi)] * self.n
        elif kind == "two_angle":
            self._bounds = [(0.0, ANGLE_MAX), (0.0, ANGLE_MAX)]
        elif kind == "free":
            self._bounds = [(0.0, ANGLE_MAX)] * (E + self.n)
        else:
            raise ValueError(kind)

    @property
    def n_params(self):
        return len(self._bounds)

    @property
    def bounds(self):
        return list(self._bounds)

    def x0(self, rng=None):
        E = len(self.edges)
        if self.kind == "fixed":
            return np.zeros(0)
        if self.kind == "anchored":
            if rng is None:
                return np.concatenate([np.full(E, T_ANGLE), np.full(self.n, T_ANGLE / 2)])
            lo = np.array([b[0] for b in self._bounds])
            hi = np.array([b[1] for b in self._bounds])
            return rng.uniform(lo, hi)
        if self.kind == "two_angle":
            return np.array([T_ANGLE, T_ANGLE]) if rng is None else rng.uniform(0.05, ANGLE_MAX, 2)
        if rng is None:
            return np.full(E + self.n, T_ANGLE)
        return rng.uniform(0.02, ANGLE_MAX, E + self.n)

    def unpack(self, x):
        E = len(self.edges)
        x = np.asarray(x, float)
        if self.kind == "fixed":
            return self._theta, self._phi
        if self.kind == "anchored" or self.kind == "free":
            return x[:E], x[E:E + self.n]
        if self.kind == "two_angle":
            return np.full(E, x[0]), np.full(self.n, x[1])
        raise ValueError(self.kind)

    def spec(self, x, name="fit") -> IQPSpec:
        th, ph = self.unpack(x)
        return IQPSpec(n=self.n, edges=self.edges, theta=tuple(float(t) for t in th),
                       phi=tuple(float(f) for f in ph), name=name)

    def kernel(self, x) -> np.ndarray:
        if self.kind == "fixed":
            if not hasattr(self, "_P0"):
                self._P0 = exact.p0(self.edges, self._theta, self._phi, n=self.n)
            return self._P0
        th, ph = self.unpack(x)
        return exact.p0(self.edges, th, ph, n=self.n)


def pi8_mask_family(graph: Graph, mask) -> CircuitFamily:
    mask = set(int(j) for j in mask)
    phi = [T_ANGLE if j in mask else 0.0 for j in range(graph.n)]
    return CircuitFamily(graph, "fixed", theta=T_ANGLE, phi=phi)


# ---------------------------------------------------------------------------
# Objectives and the oracle fit
# ---------------------------------------------------------------------------
def tv(p, q):
    return exact.tv(p, q)


def kl(target, model):
    t = np.asarray(target, float)
    m = np.maximum(np.asarray(model, float), 1e-300)
    nz = t > 0
    return float(np.sum(t[nz] * np.log(t[nz] / m[nz])))


def model_distribution(family: CircuitFamily, lat, x):
    nc = family.n_params
    P0 = family.kernel(x[:nc])
    return _latent.output_distribution(P0, lat.pmf(x[nc:]))


def circuit_summary(spec: IQPSpec):
    c1 = np.array([_moments.singleton_closed_form(spec, j) for j in range(spec.n)])
    th = np.asarray(spec.theta, float)
    ph = np.asarray(spec.phi, float)
    return {"theta": th.tolist(), "phi": ph.tolist(),
            "min_theta": float(th.min()) if len(th) else None,
            "max_theta": float(th.max()) if len(th) else None,
            "mean_theta": float(th.mean()) if len(th) else None,
            "max_phi": float(ph.max()), "c_min": float(np.min(np.abs(c1))),
            "c_singletons": c1.tolist()}


def fit_tv(P_target, family: CircuitFamily, lat, rng, restarts=3, maxiter=300,
           objective="tv", x0_list=None, fixed_latent=None):
    """Minimise the exact TV (or KL) of the model to ``P_target`` over circuit and
    latent parameters.  Returns a dict with the best fit and its summary."""
    P_target = np.asarray(P_target, float)
    nc = family.n_params
    nl = 0 if fixed_latent is not None else lat.n_params
    bounds = family.bounds + ([] if fixed_latent is not None else lat.bounds)
    t0 = time.time()
    nfev = 0

    def full_x(x):
        return x if fixed_latent is None else np.concatenate([x, fixed_latent])

    def obj(x):
        nonlocal nfev
        nfev += 1
        p = model_distribution(family, lat, full_x(x))
        return tv(P_target, p) if objective == "tv" else kl(P_target, p)

    starts = []
    if x0_list is not None:
        starts.extend([np.asarray(x, float) for x in x0_list])
    if not starts:
        starts.append(np.concatenate([family.x0(None), lat.x0(None)[:nl]]))
    while len(starts) < max(1, restarts):
        starts.append(np.concatenate([family.x0(rng), lat.x0(rng)[:nl]]))
    best = None
    if len(bounds) == 0:
        x = np.zeros(0)
        f = obj(x)
        best = (f, x)
    else:
        from scipy.optimize import minimize
        for x0 in starts:
            x0 = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
            res = minimize(obj, x0, method="L-BFGS-B", bounds=bounds,
                           options={"maxiter": maxiter, "maxfun": 60000})
            if best is None or res.fun < best[0]:
                best = (float(res.fun), res.x)
    f, x = best
    x = full_x(x)
    p = model_distribution(family, lat, x)
    spec = family.spec(x[:nc])
    out = {"objective": objective, "value": float(f), "tv": tv(P_target, p), "kl": kl(P_target, p),
           "circuit_kind": family.kind, "delta": family.delta, "latent_kind": lat.kind,
           "n_params_circuit": nc, "n_params_latent": lat.n_params, "n_params": nc + lat.n_params,
           "x": x.tolist(), "latent": lat.describe(x[nc:]), "seconds": time.time() - t0,
           "nfev": nfev, "restarts": len(starts)}
    out.update(circuit_summary(spec))
    out["latent_pmf_min"] = float(np.min(lat.pmf(x[nc:])))
    out["model"] = p
    return out


def fit_pi8_masks(P_target, graph: Graph, lat, rng, method="auto", max_exhaustive=8,
                  restarts=1, maxiter=200, masks=None):
    """Best ``F_pi/8(G, A)`` fit over vertex masks with the latent fitted per mask.
    ``method``: ``exhaustive`` (all ``2**n`` masks), ``greedy`` (single-vertex flips
    from the empty and the full mask until no improvement), or ``auto``."""
    n = graph.n
    if method == "auto":
        method = "exhaustive" if n <= max_exhaustive else "greedy"
    cache = {}

    def score(mask):
        key = tuple(sorted(mask))
        if key not in cache:
            fam = pi8_mask_family(graph, key)
            cache[key] = fit_tv(P_target, fam, lat, rng, restarts=restarts, maxiter=maxiter)
        return cache[key]["tv"]

    t0 = time.time()
    if masks is not None:
        for m in masks:
            score(m)
    elif method == "exhaustive":
        for bits in itertools.product([0, 1], repeat=n):
            score([j for j in range(n) if bits[j]])
    else:
        for start in [set(), set(range(n))]:
            cur = set(start)
            cur_tv = score(cur)
            improved = True
            while improved:
                improved = False
                for j in range(n):
                    cand = cur ^ {j}
                    t = score(cand)
                    if t < cur_tv - 1e-9:
                        cur, cur_tv, improved = cand, t, True
    best_key = min(cache, key=lambda k: cache[k]["tv"])
    out = dict(cache[best_key])
    out.update({"mask": list(best_key), "method": method, "n_masks_tried": len(cache),
                "all_masks": {str(list(k)): v["tv"] for k, v in cache.items()},
                "seconds": time.time() - t0})
    return out


# ---------------------------------------------------------------------------
# D1: deconvolution test (unrestricted latent)
# ---------------------------------------------------------------------------
def deconvolution_test(P_target, P0, tol=1e-12, lp_max_zero=4096):
    """Divide the target spectrum by the kernel spectrum.

    Where the kernel spectrum vanishes the latent coefficient is unobservable; the
    target is in the image iff (i) its own coefficients vanish there and (ii) some
    completion of the latent spectrum on that zero set is a probability vector.
    With an empty zero set the latent is unique.  Otherwise (ii) is a linear
    programme (maximise the smallest latent probability over the free
    coefficients), solved when the zero set has at most ``lp_max_zero`` elements
    and the necessary conditions (support and warmth) hold.  Returns the latent
    (zero-filled, or the LP completion), its minimum, the largest target
    coefficient on the kernel's zero set, the warmth excess, and ``feasible``."""
    m = exact.fwht(np.asarray(P_target, float))
    c = exact.fwht(np.asarray(P0, float))
    N = len(m)
    zero = np.abs(c) <= tol
    support_violation = float(np.max(np.abs(m[zero]))) if np.any(zero) else 0.0
    m0 = np.where(zero, 0.0, m / np.where(zero, 1.0, c))
    p0 = exact.fwht(m0) / N
    warmth = float(np.max(np.abs(m[~zero]) - np.abs(c[~zero])))
    latent_min = float(p0.min())
    n_zero = int(zero.sum())
    lp_used = False
    if n_zero and latent_min < -1e-9 and support_violation <= 1e-9 and warmth <= 1e-9 and n_zero <= lp_max_zero:
        from scipy.optimize import linprog
        Z = np.flatnonzero(zero)
        x = np.arange(N, dtype=np.int64)
        chi = np.stack([1.0 - 2.0 * (_popcount64(x & int(S)) & 1) for S in Z], axis=1) / N  # N x |Z|
        # variables (m_Z, t): maximise t  s.t.  p0 + chi m_Z >= t,  |m_Z| <= 1
        A = np.hstack([-chi, np.ones((N, 1))])
        cvec = np.zeros(n_zero + 1)
        cvec[-1] = -1.0
        res = linprog(cvec, A_ub=A, b_ub=p0, bounds=[(-1.0, 1.0)] * n_zero + [(-1.0, 1.0)], method="highs",
                      options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
        if res.status == 0:
            lp_used = True
            m0 = m0.copy()
            m0[Z] = res.x[:-1]
            p0 = exact.fwht(m0) / N
            latent_min = float(p0.min())
    return {"latent_min": latent_min, "support_violation": support_violation,
            "max_excess_over_warmth": warmth, "n_kernel_zeros": n_zero, "lp_completion": lp_used,
            "feasible": bool(latent_min >= -(1e-3 / N if lp_used else 1e-9) and support_violation <= 1e-9),
            "latent": p0}


# ---------------------------------------------------------------------------
# Classical baselines (exact, at 2**n)
# ---------------------------------------------------------------------------
def feature_matrix(subsets, n):
    x = np.arange(1 << n, dtype=np.int64)
    cols = []
    for S in subsets:
        mask = 0
        for j in S:
            mask |= 1 << int(j)
        cols.append(1.0 - 2.0 * (_popcount64(x & mask) & 1))
    return np.stack(cols, axis=1) if cols else np.zeros((1 << n, 0))


def maxent_fit(P_target, subsets, n, maxiter=1000, theta0=None, tol=1e-9):
    """Maximum-entropy distribution matching the Walsh moments of ``P_target`` on
    ``subsets`` (any orders).  Returns ``(pmf, theta)``."""
    from scipy.optimize import minimize
    P_target = np.asarray(P_target, float)
    subsets = [tuple(S) for S in subsets]
    if not subsets:
        return np.full(1 << n, 2.0 ** -n), np.zeros(0)
    Phi = feature_matrix(subsets, n)
    target = P_target @ Phi

    def negdual(th):
        e = Phi @ th
        shift = e.max()
        w = np.exp(e - shift)
        Z = w.sum()
        p = w / Z
        return (np.log(Z) + shift - th @ target), (Phi.T @ p) - target

    th0 = np.zeros(len(subsets)) if theta0 is None else np.asarray(theta0, float)
    res = minimize(negdual, th0, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "gtol": tol, "ftol": 1e-15})
    e = Phi @ res.x
    e -= e.max()
    w = np.exp(e)
    return w / w.sum(), res.x


def independent_fit(P, n):
    m = exact.fwht(np.asarray(P, float))
    m1 = m[[1 << j for j in range(n)]]
    return exact.bernoulli((1.0 - m1) / 2.0)


def walsh_truncation(P, n, ell):
    """Keep the target's own Walsh coefficients up to order ``ell``, zero the rest,
    clip and renormalise."""
    m = exact.fwht(np.asarray(P, float))
    x = np.arange(1 << n, dtype=np.int64)
    keep = _popcount64(x) <= ell
    p = exact.fwht(np.where(keep, m, 0.0)) / (1 << n)
    p = np.maximum(p, 0.0)
    return p / p.sum()


def all_subsets(n, orders):
    out = []
    for k in orders:
        out.extend(itertools.combinations(range(n), k))
    return out


def baselines_table(P_target, graph: Graph, n, order3_max_n=12):
    """TV of the standard classical fits to the target."""
    P_target = np.asarray(P_target, float)
    t0 = time.time()
    out = {}
    out["uniform"] = tv(P_target, np.full(1 << n, 2.0 ** -n))
    out["independent"] = tv(P_target, independent_fit(P_target, n))
    singles = [(j,) for j in range(n)]
    out["maxent_graph_pairs"] = tv(P_target, maxent_fit(P_target, singles + list(graph.edges), n)[0])
    out["maxent_all_pairs"] = tv(P_target, maxent_fit(P_target, all_subsets(n, (1, 2)), n)[0])
    out["walsh_trunc_2"] = tv(P_target, walsh_truncation(P_target, n, 2))
    out["walsh_trunc_3"] = tv(P_target, walsh_truncation(P_target, n, 3))
    if n <= order3_max_n:
        out["maxent_all_order3"] = tv(P_target, maxent_fit(P_target, all_subsets(n, (1, 2, 3)), n)[0])
    out["seconds"] = time.time() - t0
    return out


def best_cheap_baseline(bl):
    keys = [k for k in bl if k not in ("seconds",)]
    k = min(keys, key=lambda kk: bl[kk])
    return k, bl[k]


# ---------------------------------------------------------------------------
# Reverse map (D7): the smallest classical dictionary that reproduces a distribution
# ---------------------------------------------------------------------------
def minimal_dictionary(P, n, eps_list=(0.05, 0.02), batch=None, max_terms=None, refit=True):
    """Greedy by exact coupling magnitude: rank all supports by ``|beta J_S|``, add
    them in batches, refit the max-ent model on the selected supports, and record
    the first size at which TV drops below each ``eps``.  Returns per-``eps`` the
    number of terms, the order histogram of the selected supports, and the TV
    achieved; ``None`` where ``max_terms`` was reached first."""
    from .targets import couplings_from_distribution
    P = np.asarray(P, float)
    J = couplings_from_distribution(P)
    order = np.argsort(-np.abs(J[1:])) + 1
    batch = batch or n
    max_terms = max_terms or (len(order) if n <= 8 else min(len(order), 40 * n))
    eps_list = sorted(eps_list, reverse=True)
    results = {eps: None for eps in eps_list}
    trace = []
    theta = None
    k = 0
    pending = list(eps_list)
    while pending and k < max_terms:
        k = min(k + batch, max_terms)
        masks = order[:k]
        subsets = [tuple(j for j in range(n) if (m >> j) & 1) for m in masks]
        if refit:
            th0 = None if theta is None else np.concatenate([theta, np.zeros(k - len(theta))])
            p, theta = maxent_fit(P, subsets, n, theta0=th0)
        else:
            Jk = np.zeros_like(J)
            Jk[masks] = J[masks]
            from .targets import distribution_from_couplings
            p = distribution_from_couplings(Jk)
        t = tv(P, p)
        hist = {}
        for S in subsets:
            hist[len(S)] = hist.get(len(S), 0) + 1
        trace.append({"n_terms": k, "tv": t, "orders": hist})
        for eps in list(pending):
            if t <= eps:
                results[eps] = {"n_terms": k, "tv": t, "orders": hist,
                                "max_order": max(hist), "mean_order": float(np.mean([len(S) for S in subsets]))}
                pending.remove(eps)
    return {"by_eps": {str(e): r for e, r in results.items()}, "trace": trace,
            "n_supports_total": len(order), "max_terms": max_terms,
            "coupling_abs_by_order": {k_: float(np.sqrt(np.mean(np.square(
                [J[m] for m in range(1, 1 << n) if bin(m).count("1") == k_]))))
                for k_ in range(1, n + 1)}}


# ---------------------------------------------------------------------------
# D6 verdict
# ---------------------------------------------------------------------------
def nontrivial_verdict(fit, baselines, theta_min=np.pi / 16, margin=0.02, tv_good=0.05):
    """A fit is 'non-trivial' when it is good, its smallest edge angle is at least
    ``theta_min`` (not a near-identity circuit), and it beats the best cheap
    baseline by ``margin``."""
    bk, bv = best_cheap_baseline(baselines)
    good = fit["tv"] <= tv_good
    angles_ok = fit["min_theta"] is not None and fit["min_theta"] >= theta_min
    beats = fit["tv"] <= bv - margin
    return {"good_fit": bool(good), "angles_nontrivial": bool(angles_ok), "beats_baselines": bool(beats),
            "nontrivial": bool(good and angles_ok and beats), "best_baseline": bk,
            "best_baseline_tv": float(bv)}


# ---------------------------------------------------------------------------
# Sample-based fitting (E15)
# ---------------------------------------------------------------------------
def mean_log_likelihood(P_model, P_emp):
    """Mean log-likelihood per sample of an empirical histogram under a model."""
    P_emp = np.asarray(P_emp, float)
    m = np.maximum(np.asarray(P_model, float), 1e-300)
    nz = P_emp > 0
    return float(np.sum(P_emp[nz] * np.log(m[nz])))


def sample_fit(P_emp, family: CircuitFamily, lat, rng, restarts=2, maxiter=300, x0_list=None):
    """Maximum-likelihood fit on an empirical histogram: minimises
    ``KL(P_emp || model)`` (= negative mean log-likelihood up to a constant)."""
    return fit_tv(P_emp, family, lat, rng, restarts=restarts, maxiter=maxiter, objective="kl",
                  x0_list=x0_list)


def prune_graph(graph: Graph, theta, thresh, name=None) -> Graph:
    """Drop the edges whose fitted angle is below ``thresh``."""
    keep = [e for e, t in zip(graph.edges, theta) if t >= thresh]
    from .graphs import _mk
    return _mk(keep, graph.n, name or (graph.name + "_pruned"))


def restrict_x(x, family_from: CircuitFamily, family_to: CircuitFamily, lat_n):
    """Carry a free-class fit over to a sub-graph family (dropped edges removed)."""
    E0 = len(family_from.edges)
    th = dict(zip(family_from.edges, x[:E0]))
    th_new = [th[e] for e in family_to.edges]
    return np.concatenate([th_new, x[E0:E0 + family_from.n], x[E0 + family_from.n:E0 + family_from.n + lat_n]])


def proposal_x0(family: CircuitFamily, theta_init: dict, lat_n, phi_init=0.1, q_init=0.1):
    """Initial point from a geometry proposal: ``theta`` per edge from the proposal
    (default ``pi/16`` where absent), common ``phi`` and latent bias."""
    th = [theta_init.get(e, T_ANGLE / 2) for e in family.edges]
    return np.concatenate([th, np.full(family.n, phi_init), np.full(lat_n, q_init)])


def geometry_fit(P_train, P_holdout, n, skeleton_edges, rng, theta_init=None, restarts=2,
                 maxiter=300, prune_theta=np.pi / 64):
    """Stage 3: free-angle maximum-likelihood fit on the skeleton graph, pruning of
    the edges with ``theta < prune_theta``, refit, and held-out selection between
    the two.  Returns both fits and the chosen one."""
    from .graphs import _mk
    lat = _latent.ProductLatent(n)
    g_sk = _mk(skeleton_edges, n, "skeleton")
    fam = CircuitFamily(g_sk, "free")
    x0 = [proposal_x0(fam, theta_init or {}, lat.n_params)]
    f1 = sample_fit(P_train, fam, lat, rng, restarts=restarts, maxiter=maxiter, x0_list=x0)
    f1["ll_holdout"] = mean_log_likelihood(f1["model"], P_holdout)
    f1["edges"] = list(g_sk.edges)
    out = {"skeleton": f1, "pruned": None}
    g_pr = prune_graph(g_sk, f1["theta"], prune_theta)
    if len(g_pr.edges) < len(g_sk.edges):
        fam2 = CircuitFamily(g_pr, "free")
        x02 = [restrict_x(np.asarray(f1["x"]), fam, fam2, lat.n_params)]
        f2 = sample_fit(P_train, fam2, lat, rng, restarts=1, maxiter=maxiter, x0_list=x02)
        f2["ll_holdout"] = mean_log_likelihood(f2["model"], P_holdout)
        f2["edges"] = list(g_pr.edges)
        out["pruned"] = f2
    chosen = "skeleton"
    if out["pruned"] is not None and out["pruned"]["ll_holdout"] >= out["skeleton"]["ll_holdout"]:
        chosen = "pruned"
    out["chosen"] = chosen
    return out
