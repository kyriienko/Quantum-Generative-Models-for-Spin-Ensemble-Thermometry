"""Classical Gibbs targets from a term dictionary.

A target is ``p(sigma) = Z^{-1} exp(sum_S K_S sigma_S)`` with ``sigma_j = (-1)^{x_j}``,
given as a dictionary ``{S: K_S}`` of subsets (tuples of qubit indices) and real
coefficients.  Builders produce the families: pairwise Ising
with fields on a graph, the same with plaquette triples / quads, sparse long-range
pairs, the sign-pattern controls, and the parity-code family (fields plus plaquette
parity terms, no pairs).  Exact distributions are brute-force Walsh transforms, so
``n <= 26`` (guarded in :mod:`iqpgibbs.exact`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import exact
from .conventions import subset_to_index
from .graphs import Graph


@dataclass(frozen=True)
class GibbsTarget:
    n: int
    terms: tuple  # ((S_tuple, K_S), ...) with S sorted, no repeats
    name: str = ""
    meta: dict = field(default_factory=dict, compare=False)

    # -- construction helpers ---------------------------------------------------
    def with_terms(self, extra, name=None, **meta) -> "GibbsTarget":
        """Return a target with ``extra`` terms added (coefficients on equal supports
        are summed)."""
        d = dict(self.terms)
        for S, K in extra:
            S = tuple(sorted(int(j) for j in S))
            d[S] = d.get(S, 0.0) + float(K)
        terms = tuple(sorted(((S, K) for S, K in d.items() if abs(K) > 0),
                             key=lambda t: (len(t[0]), t[0])))
        return GibbsTarget(self.n, terms, name or self.name, {**self.meta, **meta})

    # -- views -------------------------------------------------------------------
    def coefficient_vector(self) -> np.ndarray:
        """``K`` indexed by subset mask (length ``2**n``), entry 0 = 0."""
        K = np.zeros(1 << self.n)
        for S, k in self.terms:
            K[subset_to_index(S)] += k
        return K

    def energy_signed(self) -> np.ndarray:
        """``E(x) = sum_S K_S sigma_S(x)`` for every string (so ``p`` is proportional
        to ``exp(E)``)."""
        return exact.fwht(self.coefficient_vector())

    def distribution(self) -> np.ndarray:
        E = self.energy_signed()
        p = np.exp(E - E.max())
        return p / p.sum()

    def fields(self) -> np.ndarray:
        h = np.zeros(self.n)
        for S, k in self.terms:
            if len(S) == 1:
                h[S[0]] += k
        return h

    def pairs(self) -> dict:
        return {S: k for S, k in self.terms if len(S) == 2}

    def max_order(self) -> int:
        return max((len(S) for S, _ in self.terms), default=0)

    def order_counts(self) -> dict:
        out = {}
        for S, _ in self.terms:
            out[len(S)] = out.get(len(S), 0) + 1
        return out

    def is_ferro_aligned(self) -> bool:
        """Sign-rule check at the term level: in the gauge
        ``sigma_j -> sgn(h_j) sigma_j`` every pair coupling is non-negative.  A site
        with zero field violates if it carries a pair coupling."""
        h = self.fields()
        s = np.sign(h)
        for (j, k), K in self.pairs().items():
            if s[j] == 0 or s[k] == 0:
                return False
            if K * s[j] * s[k] < 0:
                return False
        return True


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def square_plaquettes(w: int, L: int):
    """Unit plaquettes of :func:`iqpgibbs.graphs.square` (vertex ``r*w + c``), as
    sorted 4-tuples ``(v, v+1, v+w, v+w+1)``."""
    out = []
    for r in range(L - 1):
        for c in range(w - 1):
            v = r * w + c
            out.append((v, v + 1, v + w, v + w + 1))
    return out


def plaquette_triples(plaquettes):
    """The four triples of every plaquette (one vertex omitted), deduplicated."""
    seen = set()
    for P in plaquettes:
        for omit in P:
            seen.add(tuple(sorted(j for j in P if j != omit)))
    return sorted(seen)


def graph_distances(graph: Graph) -> np.ndarray:
    """All-pairs graph distance (``inf`` between components)."""
    n = graph.n
    adj = {v: set() for v in range(n)}
    for i, j in graph.edges:
        adj[i].add(j)
        adj[j].add(i)
    D = np.full((n, n), np.inf)
    for s in range(n):
        D[s, s] = 0
        frontier = [s]
        while frontier:
            nxt = []
            for v in frontier:
                for u in adj[v]:
                    if D[s, u] == np.inf:
                        D[s, u] = D[s, v] + 1
                        nxt.append(u)
            frontier = nxt
    return D


def non_edges_at_distance(graph: Graph, min_dist: int = 3):
    """Pairs at graph distance ``>= min_dist`` (candidates for long-range terms)."""
    D = graph_distances(graph)
    return [(s, t) for s in range(graph.n) for t in range(s + 1, graph.n) if D[s, t] >= min_dist]


# ---------------------------------------------------------------------------
# Family builders
# ---------------------------------------------------------------------------
def pairwise(graph: Graph, h, K, name=None, family="pairwise") -> GibbsTarget:
    """Pairwise Ising with fields on ``graph``: ``h`` scalar or per-vertex, ``K``
    scalar or per-edge (aligned with ``graph.edges``)."""
    n = graph.n
    h = np.broadcast_to(np.asarray(h, float), n)
    K = np.broadcast_to(np.asarray(K, float), len(graph.edges))
    terms = [((j,), float(h[j])) for j in range(n)] + \
            [(tuple(e), float(k)) for e, k in zip(graph.edges, K)]
    t = GibbsTarget(n, (), name or f"pairwise_{graph.name}", {"graph": graph.name})
    return t.with_terms(terms, family=family)


def ferro_aligned(graph: Graph, h: float, K: float) -> GibbsTarget:
    return pairwise(graph, abs(h), abs(K), name=f"ferro_{graph.name}_h{h}_K{K}", family="ferro")


def antiferro_aligned_field(graph: Graph, h: float, K: float) -> GibbsTarget:
    return pairwise(graph, abs(h), -abs(K), name=f"antiferro_{graph.name}_h{h}_K{K}",
                    family="antiferro")


def random_sign_fields(graph: Graph, h: float, K: float, rng) -> GibbsTarget:
    s = rng.choice([-1.0, 1.0], graph.n)
    if np.all(s == s[0]):
        s[0] = -s[0]
    t = pairwise(graph, abs(h) * s, abs(K), name=f"randsign_{graph.name}_h{h}_K{K}",
                 family="random_sign")
    return t.with_terms([], signs=s.tolist())


def zero_field(graph: Graph, K: float) -> GibbsTarget:
    return pairwise(graph, 0.0, K, name=f"zerofield_{graph.name}_K{K}", family="zero_field")


def with_plaquette_triples(target: GibbsTarget, plaquettes, J3: float) -> GibbsTarget:
    return target.with_terms([(T, J3) for T in plaquette_triples(plaquettes)],
                             name=target.name + f"_J3{J3}",
                             family=target.meta.get("family", "") + "+triples", J3=J3)


def with_plaquette_quads(target: GibbsTarget, plaquettes, J4: float) -> GibbsTarget:
    return target.with_terms([(tuple(P), J4) for P in plaquettes],
                             name=target.name + f"_J4{J4}",
                             family=target.meta.get("family", "") + "+quads", J4=J4)


def with_long_range(target: GibbsTarget, pairs, J: float) -> GibbsTarget:
    return target.with_terms([(tuple(p), J) for p in pairs],
                             name=target.name + f"_LR{len(pairs)}x{J}",
                             family=target.meta.get("family", "") + "+longrange",
                             long_range_pairs=[list(p) for p in pairs], J_lr=J)


def parity_code(graph: Graph, checks, lam: float, h: float) -> GibbsTarget:
    """Parity-code family: fields ``h`` plus parity terms ``lam`` on the given
    checks (plaquettes), no pair terms.  ``lam -> inf`` gives the uniform
    distribution on the code defined by the checks (even parity on every check),
    tilted by the fields."""
    n = graph.n
    terms = [((j,), float(h)) for j in range(n)] + [(tuple(sorted(c)), float(lam)) for c in checks]
    t = GibbsTarget(n, (), f"code_{graph.name}_lam{lam}_h{h}", {"graph": graph.name})
    return t.with_terms(terms, family="parity_code", lam=lam)


# ---------------------------------------------------------------------------
# Energy expansion of an arbitrary positive distribution
# ---------------------------------------------------------------------------
def couplings_from_distribution(P) -> np.ndarray:
    """``beta J_S = 2^{-n} sum_sigma sigma_S log p(sigma)`` indexed by subset mask;
    entry 0 is ``-beta C`` (normalisation)."""
    P = np.asarray(P, float)
    return exact.fwht(np.log(np.maximum(P, 1e-300))) / len(P)


def distribution_from_couplings(J) -> np.ndarray:
    E = exact.fwht(np.asarray(J, float))
    p = np.exp(E - E.max())
    return p / p.sum()


def target_from_distribution(P, n, name="from_P", tol=0.0) -> GibbsTarget:
    """Exact term dictionary of a positive distribution (all supports with
    ``|beta J_S| > tol``)."""
    J = couplings_from_distribution(P)
    terms = []
    for m in range(1, 1 << n):
        if abs(J[m]) > tol:
            S = tuple(j for j in range(n) if (m >> j) & 1)
            terms.append((S, float(J[m])))
    return GibbsTarget(n, tuple(terms), name)
