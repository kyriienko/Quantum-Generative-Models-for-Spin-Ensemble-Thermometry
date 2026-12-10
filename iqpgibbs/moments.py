"""Base Walsh moments by the cut-term (light-cone) formula.

The base moment of a subset ``S`` is

    p_hat_0(S) = E_{z ~ Unif}[ prod_{t : |t & S| odd} exp(-2 i theta_t chi_t(z)) ],

with ``chi_t(z) = prod_{i in t}(1 - 2 z_i)``.  Only the terms *cut* by ``S``
appear, so the average runs over ``S u ∂S`` at cost ``O(2^{|S u ∂S|})``.

Also here: the even-cut support predicate (Clifford entanglers), the
singleton / pair / plaquette tables, and the conditioning (incidence rank and
condition number) of a chosen family of subsets.
"""

from __future__ import annotations

import itertools

import numpy as np

from .circuit import IQPSpec


# ---------------------------------------------------------------------------
# Cut-term moment
# ---------------------------------------------------------------------------
def _component_average(terms):
    """Average of ``prod_t exp(-2 i ang_t chi_t(z))`` over a single connected
    group of cut terms (complex scalar)."""
    supp = sorted({q for t, _ in terms for q in t})
    idxmap = {q: b for b, q in enumerate(supp)}
    m = len(supp)
    z = np.arange(1 << m)
    phase = np.zeros(1 << m)
    for term, ang in terms:
        chi = np.ones(1 << m)
        for q in term:
            chi = chi * (1 - 2 * ((z >> idxmap[q]) & 1))
        phase += (-2.0 * ang) * chi
    return np.mean(np.exp(1j * phase))


def cut_term_moment(spec: IQPSpec, S, imag_tol: float = 1e-9):
    """Exact base Walsh moment ``p_hat_0(S)`` by the light-cone formula.

    The average factorises over connected components of the cut-term support
    (terms that share no qubit are statistically independent under the uniform
    ``z``), so each factor is a *local* light cone -- this keeps the cost
    ``O(2^{component size})`` rather than ``O(2^{|S u ∂S|})``.  Returns a real
    float; raises if the imaginary part exceeds ``imag_tol``."""
    cut = spec.cut_terms(S)
    if not cut:
        return 1.0
    # union-find over qubits appearing in cut terms -> component of each term
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for term, _ in cut:
        qs = list(term)
        for q in qs[1:]:
            union(qs[0], q)
    groups = {}
    for term, ang in cut:
        groups.setdefault(find(term[0]), []).append((term, ang))

    val = 1.0 + 0.0j
    for terms in groups.values():
        val = val * _component_average(terms)
    if abs(val.imag) > imag_tol:
        raise ValueError(
            f"cut-term moment for S={tuple(S)} has nonzero imaginary part "
            f"{val.imag:.3e} (>{imag_tol})"
        )
    return float(val.real)


def singleton_closed_form(spec: IQPSpec, j: int) -> float:
    """``c_j = cos(2 phi_j) prod_{k~j} cos(2 theta_jk)``."""
    c = np.cos(2.0 * spec.phi[j])
    for (a, b), t in zip(spec.edges, spec.theta):
        if a == j or b == j:
            c *= np.cos(2.0 * t)
    return float(c)


# ---------------------------------------------------------------------------
# Even-cut lemma
# ---------------------------------------------------------------------------
def is_clifford_edge(theta: float, tol: float = 1e-12) -> bool:
    """True iff ``theta = pi/4 mod pi/2`` (equivalently ``cos(2 theta) = 0``)."""
    return abs(np.cos(2.0 * float(theta))) < tol


def even_cut_allows(spec: IQPSpec, S, tol: float = 1e-12) -> bool:
    """Even-cut predicate: for Clifford entanglers, ``p_hat_0(S)`` may be nonzero
    only if every vertex *outside* ``S`` has an even number of ``S``-neighbours
    through Clifford edges.  Local phases are irrelevant.  Non-Clifford edges are
    ignored by the predicate (it only constrains the Clifford structure)."""
    Sset = frozenset(int(s) for s in S)
    cliff_nbr_count = {}
    for (i, j), t in zip(spec.edges, spec.theta):
        if not is_clifford_edge(t, tol):
            continue
        if (i in Sset) and (j not in Sset):
            cliff_nbr_count[j] = cliff_nbr_count.get(j, 0) + 1
        elif (j in Sset) and (i not in Sset):
            cliff_nbr_count[i] = cliff_nbr_count.get(i, 0) + 1
    return all(cnt % 2 == 0 for cnt in cliff_nbr_count.values())


def all_clifford(spec: IQPSpec, tol: float = 1e-12) -> bool:
    return len(spec.edges) > 0 and all(
        is_clifford_edge(t, tol) for t in spec.theta
    )


def even_cut_support_check(spec: IQPSpec, max_order: int = 4, tol: float = 1e-10):
    """Compare predicted (even-cut) vs observed (cut-term) nonzero support over
    all subsets ``1 <= |S| <= max_order``.

    Returns a dict with counts and the list of exceptions (subsets where the
    predicate and the observed nonzeroness disagree)."""
    exceptions = []
    n_pred_nonzero = 0
    n_obs_nonzero = 0
    n_total = 0
    for k in range(1, max_order + 1):
        for S in itertools.combinations(range(spec.n), k):
            n_total += 1
            pred = even_cut_allows(spec, S, tol=1e-12)
            obs = abs(cut_term_moment(spec, S)) > tol
            n_pred_nonzero += int(pred)
            n_obs_nonzero += int(obs)
            # Predicate is a necessary condition: observed nonzero but predicate
            # forbids it is a true violation; predicate allows but observed zero
            # is an "accidental" zero (recorded separately, not a lemma failure).
            if obs and not pred:
                exceptions.append((tuple(S), "obs_nonzero_pred_forbids"))
    return {
        "max_order": max_order,
        "n_subsets": n_total,
        "n_predicted_allowed": n_pred_nonzero,
        "n_observed_nonzero": n_obs_nonzero,
        "exceptions": exceptions,
    }


# ---------------------------------------------------------------------------
# Moment tables
# ---------------------------------------------------------------------------
def singleton_table(spec: IQPSpec):
    """List of per-qubit singleton moments with the closed-form check."""
    rows = []
    for j in range(spec.n):
        m = cut_term_moment(spec, (j,))
        cf = singleton_closed_form(spec, j)
        rows.append(
            {
                "S": (j,),
                "degree": len(spec.neighbors(j)),
                "moment": m,
                "closed_form": cf,
                "abs_err": abs(m - cf),
            }
        )
    return rows


def nonzero_moment_table(spec: IQPSpec, max_order: int = 4, tol: float = 1e-10):
    """All subsets ``1 <= |S| <= max_order`` with ``|p_hat_0(S)| > tol``."""
    rows = []
    for k in range(1, max_order + 1):
        for S in itertools.combinations(range(spec.n), k):
            m = cut_term_moment(spec, S)
            if abs(m) > tol:
                rows.append({"S": tuple(S), "order": k, "moment": m})
    return rows


def _four_cycles(spec: IQPSpec):
    """Chordless 4-cycles (plaquettes) of the graph."""
    adj = {v: set() for v in range(spec.n)}
    for i, j in spec.edges:
        adj[i].add(j)
        adj[j].add(i)
    cycles = set()
    for a in range(spec.n):
        for b in adj[a]:
            for d in adj[a]:
                if d <= b:
                    continue
                common = (adj[b] & adj[d]) - {a}
                for c in common:
                    quad = tuple(sorted((a, b, c, d)))
                    cycles.add(quad)
    return sorted(cycles)


def plaquette_table(spec: IQPSpec, tol: float = 1e-12):
    """Moments of the graph's 4-cycle plaquettes."""
    rows = []
    for quad in _four_cycles(spec):
        m = cut_term_moment(spec, quad)
        rows.append({"S": quad, "moment": m, "nonzero": abs(m) > tol})
    return rows


# ---------------------------------------------------------------------------
# Conditioning of an inversion family
# ---------------------------------------------------------------------------
def incidence_matrix(spec: IQPSpec, subsets):
    """0/1 incidence matrix ``A[a, i] = [i in S_a]`` for the chosen subsets."""
    A = np.zeros((len(subsets), spec.n))
    for a, S in enumerate(subsets):
        for i in S:
            A[a, int(i)] = 1.0
    return A


def conditioning(spec: IQPSpec, subsets=None):
    """Conditioning of a subset family used for moment inversion.

    With ``subsets=None`` the singleton family ``{{j}}`` is used: its incidence
    matrix is the identity (rank ``n``), and the *diagonal* inversion system
    ``m_j = c_j rho_j`` has condition number ``max|c|/min|c|`` before scaling and
    ``1`` after per-row scaling.
    """
    if subsets is None:
        subsets = [(j,) for j in range(spec.n)]
        c = np.array([singleton_closed_form(spec, j) for j in range(spec.n)])
        cabs = np.abs(c)
        cmin = float(cabs.min())
        cmax = float(cabs.max())
        A = incidence_matrix(spec, subsets)
        rank = int(np.linalg.matrix_rank(A))
        return {
            "family": "singletons",
            "n_subsets": len(subsets),
            "incidence_rank": rank,
            "c_min": cmin,
            "c_max": cmax,
            "cond_diagonal_unscaled": float(cmax / cmin) if cmin > 0 else np.inf,
            "cond_diagonal_scaled": 1.0,
        }
    A = incidence_matrix(spec, subsets)
    rank = int(np.linalg.matrix_rank(A))
    sv = np.linalg.svd(A, compute_uv=False)
    sv_nz = sv[sv > 1e-12]
    cond = float(sv_nz.max() / sv_nz.min()) if len(sv_nz) else np.inf
    return {
        "family": "custom",
        "n_subsets": len(subsets),
        "incidence_rank": rank,
        "cond_incidence": cond,
        "singular_values": sv.tolist(),
    }


# ---------------------------------------------------------------------------
# Ratio theorem
# ---------------------------------------------------------------------------
def even_subgraph_sum(spec: IQPSpec, S):
    """``N_S = sum_{T subset cut_A(S), T even} (-1)^{|T|/2} prod_{t in T} tan(2 ang_t)``,
    the signed sum over sub-collections of cut terms whose Pauli product is the
    identity (every qubit covered an even number of times).  Brute force over
    subsets of the cut, so only for small cuts (tests and small graphs)."""
    cut = spec.cut_terms(S)
    tot = 0.0
    for r in range(0, len(cut) + 1):
        for T in itertools.combinations(cut, r):
            cov = {}
            for term, _ in T:
                for q in term:
                    cov[q] = cov.get(q, 0) + 1
            if all(v % 2 == 0 for v in cov.values()):
                if len(T) % 2 == 1:
                    raise AssertionError("odd even-subgraph: cannot happen")
                tot += (-1) ** (len(T) // 2) * float(np.prod([np.tan(2.0 * a) for _, a in T]))
    return float(tot)


def ratio_theorem(spec: IQPSpec, S):
    """``R_S = c_S / prod_{j in S} c_j = N_S / prod_{e in int(S)} cos^2(2 theta_e)`` by
    the brute-force even-subgraph sum (D2).  Compare with
    ``cut_term_moment(spec, S) / prod_j cut_term_moment(spec, (j,))``."""
    Sset = set(int(s) for s in S)
    internal = [t for (i, j), t in zip(spec.edges, spec.theta) if i in Sset and j in Sset]
    denom = float(np.prod([np.cos(2.0 * t) ** 2 for t in internal])) if internal else 1.0
    return even_subgraph_sum(spec, S) / denom


def pair_ratio_pi8(spec: IQPSpec, j: int, k: int, tol: float = 1e-12) -> float:
    """Closed-form pair ratio of the ``F_pi/8(G, A)`` family (D2, eq. 4):
    ``R_jk = 2^{[jk in E]} (E_t + a_j a_k O_t)`` with ``t`` the number of common
    neighbours and ``E_t`` / ``O_t`` the numbers of even / odd subsets of a
    ``t``-set (``E_0 = 1``, ``O_0 = 0``).  Requires every edge angle ``pi/8`` and
    every vertex angle in ``{0, pi/8}``."""
    if any(abs(abs(t) - np.pi / 8) > tol for t in spec.theta):
        raise ValueError("pair_ratio_pi8 needs theta_e = pi/8 on every edge")
    for f in spec.phi:
        if not (abs(f) < tol or abs(abs(f) - np.pi / 8) < tol):
            raise ValueError("pair_ratio_pi8 needs phi_j in {0, pi/8}")
    is_edge = (min(j, k), max(j, k)) in set(spec.edges)
    t = len(set(spec.neighbors(j)) & set(spec.neighbors(k)))
    a = float(abs(spec.phi[j]) > tol) * float(abs(spec.phi[k]) > tol)
    E_t = 2.0 ** (t - 1) if t >= 1 else 1.0
    O_t = 2.0 ** (t - 1) if t >= 1 else 0.0
    return float(2.0 ** int(is_edge) * (E_t + a * O_t))


def pair_ratio_matrix(spec: IQPSpec) -> np.ndarray:
    """``R_jk = c_jk / (c_j c_k)`` for every pair by the cut-term formula (diagonal
    set to 1).  Finite for every pair with ``c_j c_k != 0``."""
    n = spec.n
    c1 = np.array([cut_term_moment(spec, (j,)) for j in range(n)])
    R = np.ones((n, n))
    for j in range(n):
        for k in range(j + 1, n):
            R[j, k] = R[k, j] = cut_term_moment(spec, (j, k)) / (c1[j] * c1[k])
    return R
