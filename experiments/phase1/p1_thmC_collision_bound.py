"""Thm C numerical check: Z_0 = sum_S c_S^2 = 2^n sum_x p_0(x)^2  >=  prod_{j in I} (1 + c_j^2)
for I an independent set of G^3 (pairwise graph distance >= 3)."""
import sys, math
import numpy as np
sys.path.insert(0, sys.argv[1])
from iqpgibbs import graphs, circuit, exact, moments


def dist3_independent_set(spec, weights):
    n = spec.n
    nbr = [set(spec.neighbors(j)) for j in range(n)]
    # closed 2-neighbourhood N2[j] = vertices within distance <= 2
    n2 = []
    for j in range(n):
        s = {j} | nbr[j]
        for k in list(nbr[j]):
            s |= nbr[k]
        n2.append(s)
    order = sorted(range(n), key=lambda j: -weights[j])
    blocked = set()
    I = []
    for j in order:
        if j in blocked:
            continue
        I.append(j)
        blocked |= n2[j]  # anything within distance 2 of j cannot join (dist>=3 needed)
    return I


def report(name, spec):
    n = spec.n
    P = exact.p0(spec.edges, spec.theta, spec.phi, n=n)
    Z0 = (2 ** n) * float(np.sum(P ** 2))
    prof = exact.fourier_profile(P, n)
    assert abs(prof.sum() - Z0) < 1e-8 * max(1, Z0)
    c = np.array([moments.singleton_closed_form(spec, j) for j in range(n)])
    I = dist3_independent_set(spec, c ** 2)
    bound = float(np.prod(1 + c[I] ** 2))
    d = max(spec.degree())
    cmin = float(np.min(np.abs(c)))
    trivial = (1 + cmin ** 2) ** (n / (d ** 3 + 1))
    print(f"{name:28s} n={n:2d} dmax={d} c_min={cmin:.4f} |I|={len(I):2d} "
          f"Z0={Z0:9.3f}  prod(1+c_j^2)={bound:.4f}  (1+cmin^2)^(n/(d^3+1))={trivial:.4f}  "
          f"holds={Z0 >= bound - 1e-12}")
    return Z0


print("== Thm C: collision ratio lower bound ==")
for w, L in [(3, 4), (4, 4), (4, 5), (3, 6), (2, 8), (2, 10)]:
    g = graphs.square(w, L)
    report(f"Fpi8 square {w}x{L}", circuit.f_pi8(g))
report("Fpi8 heavy-hex 20", circuit.f_pi8(graphs.heavy_hex_sub(20)))
report("Fgen square 4x5 s0", circuit.f_gen(graphs.square(4, 5), seed=0))
report("RWczT square 4x4 (Clifford)", circuit.rw_cz_t(graphs.square(4, 4), seed=0))
print("\n== Z0 growth for Fpi8 square 4xL ==")
for L in range(2, 6):
    report(f"Fpi8 square 4x{L}", circuit.f_pi8(graphs.square(4, L)))
