"""Graph constructors.

Every constructor returns a :class:`Graph`: ``n`` qubits ``0..n-1`` and a sorted
list of undirected edges ``(i, j)`` with ``i < j``.  Coordinates are kept when
natural (used only for plotting / light-cone reasoning, never for numerics).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Graph:
    n: int
    edges: tuple  # tuple of (i, j), i < j, sorted
    name: str = ""
    coords: tuple = field(default=())  # optional per-qubit coordinate tuples

    def degree(self):
        d = [0] * self.n
        for i, j in self.edges:
            d[i] += 1
            d[j] += 1
        return d

    def neighbors(self, j):
        return sorted(
            [b for a, b in self.edges if a == j] + [a for a, b in self.edges if b == j]
        )


def _mk(edges, n, name, coords=()):
    e = sorted((min(a, b), max(a, b)) for a, b in edges)
    return Graph(n=n, edges=tuple(e), name=name, coords=tuple(coords))


# ---------------------------------------------------------------------------
# 2D square lattice / strip
# ---------------------------------------------------------------------------
def square(w: int, L: int) -> Graph:
    """``w`` x ``L`` open square lattice, ``n = w*L``; index ``r*w + c``."""
    edges = []
    coords = []
    for r in range(L):
        for c in range(w):
            v = r * w + c
            coords.append((c, r))
            if c + 1 < w:
                edges.append((v, r * w + c + 1))
            if r + 1 < L:
                edges.append((v, (r + 1) * w + c))
    return _mk(edges, w * L, f"square_{w}x{L}", coords)


def strip(w: int, L: int) -> Graph:
    """A strip is a narrow square lattice (same construction, ``w`` small)."""
    g = square(w, L)
    return _mk(g.edges, g.n, f"strip_{w}x{L}", g.coords)


# ---------------------------------------------------------------------------
# 3D cubic and RHG patches
# ---------------------------------------------------------------------------
def cubic3d(a: int, b: int, c: int) -> Graph:
    """Open simple-cubic lattice ``a x b x c`` (nearest-neighbour).

    Degree is up to 6 in the bulk; provided for completeness.  Index
    ``x + a*(y + b*z)``.
    """
    idx = {}
    coords = []
    k = 0
    for z in range(c):
        for y in range(b):
            for x in range(a):
                idx[(x, y, z)] = k
                coords.append((x, y, z))
                k += 1
    edges = []
    for (x, y, z), v in idx.items():
        for dp in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            q = (x + dp[0], y + dp[1], z + dp[2])
            if q in idx:
                edges.append((v, idx[q]))
    return _mk(edges, a * b * c, f"cubic_{a}x{b}x{c}", coords)


def rhg3d_patch(L: int = 2) -> Graph:
    """Raussendorf-Harrington-Goyal (3D cluster) lattice patch.

    Qubits sit on the edges and faces of a cubic complex of linear extent ``L``:
    integer points of ``[0, L]^3`` with one or two odd coordinates.  Two qubits
    are joined when they differ by 1 in exactly two coordinates (an edge-qubit
    and the face-qubit it borders).  For ``L = 2`` this is the canonical RHG unit
    cell: 18 qubits, **every vertex degree 4**.  Index follows sorted lexicographic
    coordinate order.
    """
    pts = [
        p
        for p in itertools.product(range(L + 1), repeat=3)
        if sum(ci % 2 for ci in p) in (1, 2)
    ]
    pts.sort()
    idx = {p: i for i, p in enumerate(pts)}
    edges = set()
    for p in pts:
        for d in itertools.product((-1, 0, 1), repeat=3):
            if abs(d[0]) + abs(d[1]) + abs(d[2]) != 2:
                continue
            q = (p[0] + d[0], p[1] + d[1], p[2] + d[2])
            if q in idx:
                a, b = idx[p], idx[q]
                if a < b:
                    edges.add((a, b))
    return _mk(edges, len(pts), f"rhg3d_L{L}", pts)


# ---------------------------------------------------------------------------
# Heavy-hex (IBM 27-qubit Falcon coupling map)
# ---------------------------------------------------------------------------
_HEAVY_HEX_27 = [
    (0, 1), (1, 2), (1, 4), (2, 3), (3, 5), (4, 7), (5, 8), (6, 7),
    (7, 10), (8, 9), (8, 11), (10, 12), (11, 14), (12, 13), (12, 15),
    (13, 14), (14, 16), (15, 18), (16, 19), (17, 18), (18, 21), (19, 20),
    (19, 22), (21, 23), (22, 25), (23, 24), (24, 25), (25, 26),
]


def induced_subgraph(g: "Graph", keep) -> "Graph":
    """Induced subgraph on the qubits in ``keep`` (relabelled 0..k-1, order kept)."""
    keep = list(keep)
    remap = {v: i for i, v in enumerate(keep)}
    edges = [(remap[a], remap[b]) for a, b in g.edges if a in remap and b in remap]
    coords = tuple(g.coords[v] for v in keep) if g.coords else ()
    return _mk(edges, len(keep), f"{g.name}_sub{len(keep)}", coords)


def heavy_hex_sub(n: int) -> Graph:
    """Connected ``n``-qubit induced patch of the 27-qubit heavy-hex map (first
    ``n`` qubits, which form a connected sub-patch for n up to 27)."""
    return induced_subgraph(heavy_hex(), range(n))


def heavy_hex(coupling_map=None, n: int = 27) -> Graph:
    """Heavy-hex patch.  With no argument, the standard IBM 27-qubit Falcon
    coupling map (max degree 3).  A custom ``coupling_map`` (list of pairs) may be
    supplied for other devices; ``n`` is inferred if not given."""
    if coupling_map is None:
        edges = _HEAVY_HEX_27
        n = 27
    else:
        edges = [tuple(e) for e in coupling_map]
        n = (max(max(e) for e in edges) + 1) if edges else n
    return _mk(edges, n, f"heavy_hex_{n}")


# ---------------------------------------------------------------------------
# Petersen graph (legacy regression)
# ---------------------------------------------------------------------------
def petersen() -> Graph:
    """Petersen graph on 10 vertices, built exactly as the legacy
    ``experiments.py`` (outer 5-cycle, spokes, inner pentagram).  Vertices 8, 9
    are used as ancillas in the regression; here we expose the full graph."""
    edges = (
        [((i + 1) % 5, i) if i > (i + 1) % 5 else (i, (i + 1) % 5) for i in range(5)]
        + [(i, i + 5) for i in range(5)]
        + [(5, 7), (7, 9), (6, 9), (6, 8), (5, 8)]
    )
    return _mk(edges, 10, "petersen")


# ---------------------------------------------------------------------------
# Random sparse graph (fallback / property tests)
# ---------------------------------------------------------------------------
def random_sparse(n: int, m: int, seed: int = 0) -> Graph:
    """``m`` distinct random edges on ``n`` vertices (deterministic for a seed)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    m = min(m, len(all_pairs))
    chosen = rng.choice(len(all_pairs), size=m, replace=False)
    edges = [all_pairs[k] for k in chosen]
    return _mk(edges, n, f"random_sparse_n{n}_m{m}_s{seed}")
