"""Immutable IQP circuit specification.

``IQPSpec`` carries the graph, per-edge angles ``theta`` and per-vertex angles
``phi`` for the dressing

    D = prod_e exp(i theta_e Z_j Z_k) prod_j exp(i phi_j Z_j),   U = H^n D H^n.

It is frozen and hashable; ``spec_hash`` gives a stable short id for result
files.  Family factories build the three families: ``F_pi/8``, the RW-type CZ+T circuits, and the random ``F_gen`` fallback.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from . import conventions as conv
from .graphs import Graph


@dataclass(frozen=True)
class IQPSpec:
    n: int
    edges: tuple  # ((i, j), ...), i < j
    theta: tuple  # one angle per edge, aligned with `edges`
    phi: tuple  # one angle per vertex, length n
    name: str = ""
    flags: tuple = field(default=())  # reserved for flag encoding (not M0)

    def __post_init__(self):
        if len(self.theta) != len(self.edges):
            raise ValueError("theta must align with edges")
        if len(self.phi) != self.n:
            raise ValueError("phi must have length n")

    # -- derived views ------------------------------------------------------
    @property
    def spec_hash(self) -> str:
        payload = repr(
            (
                self.n,
                tuple(self.edges),
                tuple(round(float(t), 12) for t in self.theta),
                tuple(round(float(f), 12) for f in self.phi),
            )
        )
        return hashlib.sha1(payload.encode()).hexdigest()[:12]

    def degree(self):
        d = [0] * self.n
        for i, j in self.edges:
            d[i] += 1
            d[j] += 1
        return d

    def neighbors(self, j):
        out = []
        for (a, b), _ in zip(self.edges, self.theta):
            if a == j:
                out.append(b)
            elif b == j:
                out.append(a)
        return sorted(out)

    def edge_angle(self, i, j):
        key = (min(i, j), max(i, j))
        for e, t in zip(self.edges, self.theta):
            if e == key:
                return t
        return None

    # -- light cone ---------------------------------------------------------
    def cut_terms(self, S):
        """Return the terms (edges and vertices) cut by ``S``: list of
        ``(qubits_tuple, angle)`` with ``|t & S|`` odd."""
        Sset = frozenset(int(s) for s in S)
        cut = []
        for (i, j), t in zip(self.edges, self.theta):
            if (i in Sset) ^ (j in Sset):
                cut.append(((i, j), float(t)))
        for j, f in enumerate(self.phi):
            if j in Sset and f != 0:
                cut.append(((j,), float(f)))
        return cut

    def light_cone(self, S):
        """``S`` together with its boundary ``∂S`` (support of the cut terms)."""
        Sset = set(int(s) for s in S)
        supp = set(Sset)
        for term, _ in self.cut_terms(S):
            supp.update(term)
        return sorted(supp)

    # -- interop (not needed for M0) ---------------------------------------
    def to_qiskit(self):  # pragma: no cover - qiskit not installed this phase
        raise NotImplementedError(
            "to_qiskit() is a later-milestone (backends) feature; qiskit is not "
            "installed in the M0/E0 phase."
        )


# ---------------------------------------------------------------------------
# Family factories
# ---------------------------------------------------------------------------
def from_graph(graph: Graph, theta, phi, name=None) -> IQPSpec:
    theta = tuple(float(t) for t in np.broadcast_to(np.asarray(theta, float), len(graph.edges)))
    phi = tuple(float(f) for f in np.broadcast_to(np.asarray(phi, float), graph.n))
    return IQPSpec(
        n=graph.n,
        edges=tuple(graph.edges),
        theta=theta,
        phi=phi,
        name=name or graph.name,
    )


def f_pi8(graph: Graph) -> IQPSpec:
    """Headline family: ``theta_e = pi/8`` on every edge, ``phi_j = pi/8`` on
    every vertex.  Singleton ``c_j = 2^{-(d_j+1)/2}``."""
    return from_graph(graph, conv.T_ANGLE, conv.T_ANGLE, name=f"Fpi8_{graph.name}")


def f_gen(graph: Graph, seed: int = 0, lo: float = 0.2, hi: float = 0.6) -> IQPSpec:
    """Fallback family: i.i.d. random angles in ``[lo, hi]`` (away from Clifford
    points), both edges and vertices."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(lo, hi, len(graph.edges))
    phi = rng.uniform(lo, hi, graph.n)
    return from_graph(graph, theta, phi, name=f"Fgen_{graph.name}_s{seed}")


def rw_cz_t(graph: Graph, seed: int = 0, t_angle=None) -> IQPSpec:
    """RW-type circuit: Clifford (CZ) entanglers ``theta_e = pi/4`` on every edge
    plus a layer of T-type local phases.  With ``t_angle`` a number, all vertices
    use it; by default each vertex gets an i.i.d. random sign times ``pi/8``
    ('random T phases')."""
    rng = np.random.default_rng(seed)
    theta = np.full(len(graph.edges), conv.CZ_ANGLE)
    if t_angle is None:
        phi = rng.choice([-1.0, 1.0], graph.n) * conv.T_ANGLE
    else:
        phi = np.full(graph.n, float(t_angle))
    return from_graph(graph, theta, phi, name=f"RWczT_{graph.name}_s{seed}")
