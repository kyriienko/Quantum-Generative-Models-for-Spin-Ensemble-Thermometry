"""Gate G3: spectral visibility of the BMS 2017 sparse IQP ensemble, and of an all-pi/8 sparse
ensemble (F_sparse).  BMS: each pair gets diag(1,1,1,i^k), k~U{0..3}, w.p. p = gamma ln n / n;
each qubit gets diag(1, zeta^k), k~U{0..7}.  In our convention theta_e = k_e pi/8 and
phi_j = -(pi/8)(k_j + sum_{e at j} k_e)  (signs irrelevant for |c|)."""
import sys, math
import numpy as np
sys.path.insert(0, sys.argv[1])
from iqpgibbs import graphs, circuit, exact, moments
from iqpgibbs.conventions import _popcount64


def bms_spec(n, gamma, rng):
    p = gamma * math.log(n) / n
    edges, theta = [], []
    kloc = rng.integers(0, 8, n).astype(float)
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < p:
                k = rng.integers(0, 4)
                if k == 0:
                    continue
                edges.append((i, j)); theta.append(k * math.pi / 8)
                kloc[i] += k; kloc[j] += k
    phi = -(math.pi / 8) * kloc
    g = graphs.Graph(n=n, edges=tuple(sorted(edges)), name="bms")
    return circuit.from_graph(g, theta if theta else [], phi, name="bms"), p


def fsparse_spec(n, gamma, rng, random_phi=False):
    p = gamma * math.log(n) / n
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]
    g = graphs.Graph(n=n, edges=tuple(sorted(edges)), name="fsparse")
    if random_phi:
        phi = rng.choice([1, 3, 5, 7], n) * math.pi / 8   # cos(2 phi) = +-1/sqrt2, never 0
    else:
        phi = np.full(n, math.pi / 8)
    return circuit.from_graph(g, math.pi / 8, phi, name="fsparse"), p


def analyse(spec):
    n = spec.n
    P = exact.p0(spec.edges, spec.theta, spec.phi, n=n)
    Z0 = (2 ** n) * float(np.sum(P ** 2))
    ph = exact.fwht(P)
    w = _popcount64(np.arange(1 << n))
    nz = {k: int(np.sum((np.abs(ph) > 1e-10) & (w == k))) for k in (1, 2, 3)}
    tot = {k: int(np.sum(w == k)) for k in (1, 2, 3)}
    c = np.array([moments.singleton_closed_form(spec, j) for j in range(n)])
    deg = spec.degree()
    n_cliff = sum(1 for t in spec.theta if moments.is_clifford_edge(t))
    return dict(Z0=Z0, nz=nz, tot=tot, cmin=float(np.min(np.abs(c))),
                frac_vis=float(np.mean(np.abs(c) > 1e-12)), dmax=max(deg) if deg else 0,
                dmean=float(np.mean(deg)), m=len(spec.edges), n_cliff=n_cliff)


rng = np.random.default_rng(20261018)
print("== BMS sparse ensemble (as defined) ==")
for gamma in (2.0, 4.0):
    for n in (14, 16, 18, 20):
        rows = [analyse(bms_spec(n, gamma, rng)[0]) for _ in range(4)]
        Z0 = np.mean([r["Z0"] for r in rows]); fv = np.mean([r["frac_vis"] for r in rows])
        nz1 = np.mean([r["nz"][1] for r in rows]); nz2 = np.mean([r["nz"][2] for r in rows]); nz3 = np.mean([r["nz"][3] for r in rows])
        print(f"gamma={gamma} n={n}: edges={np.mean([r['m'] for r in rows]):.1f} (Clifford {np.mean([r['n_cliff'] for r in rows]):.1f}) "
              f"dmean={np.mean([r['dmean'] for r in rows]):.2f}  Z0={Z0:7.2f}  visible-singleton frac={fv:.2f}  "
              f"nonzero moments |S|=1,2,3: {nz1:.1f}/{rows[0]['tot'][1]}, {nz2:.1f}/{rows[0]['tot'][2]}, {nz3:.1f}/{rows[0]['tot'][3]}")

print("\n== F_sparse: ER(n, gamma ln n / n), theta=pi/8 everywhere, phi=pi/8 ==")
for gamma in (1.0, 2.0, 3.0):
    for n in (12, 14, 16, 18, 20):
        rows = [analyse(fsparse_spec(n, gamma, rng)[0]) for _ in range(4)]
        print(f"gamma={gamma} n={n}: dmean={np.mean([r['dmean'] for r in rows]):.2f} dmax={np.mean([r['dmax'] for r in rows]):.1f} "
              f"c_min={np.mean([r['cmin'] for r in rows]):.4f}  Z0={np.mean([r['Z0'] for r in rows]):8.2f} (min {min(r['Z0'] for r in rows):.2f}, max {max(r['Z0'] for r in rows):.2f})")

print("\n== F_sparse with random non-Clifford local phases phi in {1,3,5,7} pi/8 ==")
for gamma in (2.0, 3.0):
    for n in (12, 14, 16, 18, 20):
        rows = [analyse(fsparse_spec(n, gamma, rng, random_phi=True)[0]) for _ in range(4)]
        print(f"gamma={gamma} n={n}: dmean={np.mean([r['dmean'] for r in rows]):.2f} c_min={np.mean([r['cmin'] for r in rows]):.4f}  "
              f"Z0={np.mean([r['Z0'] for r in rows]):8.2f} (min {min(r['Z0'] for r in rows):.2f}, max {max(r['Z0'] for r in rows):.2f})")
