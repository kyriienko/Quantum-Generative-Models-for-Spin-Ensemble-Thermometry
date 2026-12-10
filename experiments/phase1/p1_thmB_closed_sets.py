"""Thm B lemma check: smallest non-empty closed set s_min(G) on LxL square lattices,
open and periodic.  S closed <=> every vertex outside S has an even number of neighbours in S.
Also checks that the diagonal is closed and that its CZ+T moment is +-cos(pi/4)^L."""
import sys, itertools, math
import numpy as np
sys.path.insert(0, sys.argv[1])
from iqpgibbs import graphs, circuit, moments


def torus(L):
    edges = set()
    for r in range(L):
        for c in range(L):
            v = r * L + c
            edges.add(tuple(sorted((v, r * L + (c + 1) % L))))
            edges.add(tuple(sorted((v, ((r + 1) % L) * L + c))))
    return graphs.Graph(n=L * L, edges=tuple(sorted(edges)), name=f"torus_{L}x{L}")


def adjacency_masks(g):
    n = g.n
    A = [0] * n
    for a, b in g.edges:
        A[a] |= 1 << b
        A[b] |= 1 << a
    return A


def is_closed(S, A, n):
    full = (1 << n) - 1
    outside = full & ~S
    k = outside
    while k:
        v = (k & -k).bit_length() - 1
        if bin(A[v] & S).count("1") % 2:
            return False
        k &= k - 1
    return True


def s_min(g, max_size):
    """Smallest closed set size <= max_size (None if none found up to max_size)."""
    A = adjacency_masks(g)
    n = g.n
    for s in range(1, max_size + 1):
        for comb in itertools.combinations(range(n), s):
            S = 0
            for v in comb:
                S |= 1 << v
            if is_closed(S, A, n):
                return s, comb
    return None, None


print("== s_min on LxL lattices (search up to size cap) ==")
for L in [3, 4, 5, 6]:
    for kind, g in [("open", graphs.square(L, L)), ("torus", torus(L))]:
        cap = L if L <= 5 else 5  # 6x6: C(36,5)=377k sets, full search up to 5
        s, comb = s_min(g, cap)
        A = adjacency_masks(g)
        diag = 0
        for i in range(L):
            diag |= 1 << (i * L + i)
        print(f"L={L} {kind:5s} n={g.n:2d}: s_min={s if s else f'>{cap}'}  example={comb}  "
              f"diag closed={is_closed(diag, A, g.n)}  L/2={L/2}")

print("\n== CZ+T moment of the diagonal on the open 6x6 patch ==")
g = graphs.square(6, 6)
spec = circuit.rw_cz_t(g, t_angle=math.pi / 8)
S = [i * 6 + i for i in range(6)]
val = moments.cut_term_moment(spec, S)
print(f"c_diag = {val:.6f}   expected +-cos(pi/4)^6 = {math.cos(math.pi/4)**6:.6f}")
