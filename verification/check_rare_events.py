"""Checks behind Appendix A 11 (relative guarantee, flip model).

Self-contained: numpy only, exact state vectors on a 4x4 square lattice with
theta = phi = pi/8. Run:  python check_rare_events.py
"""
import itertools
import numpy as np

rng = np.random.default_rng(20261209)


def wht(a):
    """Unnormalized Walsh-Hadamard transform over the bits of the index."""
    a = a.copy()
    n = a.size.bit_length() - 1
    a = a.reshape([2] * n)
    for ax in range(n):
        lo, hi = np.take(a, 0, axis=ax), np.take(a, 1, axis=ax)
        a = np.stack([lo + hi, lo - hi], axis=ax)
    return a.reshape(-1)


def lattice(Lx, Ly):
    idx = lambda x, y: x * Ly + y
    E = []
    for x in range(Lx):
        for y in range(Ly):
            if x + 1 < Lx:
                E.append((idx(x, y), idx(x + 1, y)))
            if y + 1 < Ly:
                E.append((idx(x, y), idx(x, y + 1)))
    return Lx * Ly, E


def bits(n):
    x = np.arange(2 ** n)
    return ((x[:, None] >> np.arange(n)[None, :]) & 1).astype(np.int8)  # bit j of index


def circuit_p0(n, E, theta, phi):
    """p0(z) = |<z| H D H |0>|^2 with D = prod exp(i th ZZ) prod exp(i ph Z)."""
    b = bits(n)
    s = 1 - 2 * b.astype(float)
    phase = np.zeros(2 ** n)
    for (j, k), th in zip(E, theta):
        phase += th * s[:, j] * s[:, k]
    phase += s @ phi
    psi = wht(np.exp(1j * phase) / np.sqrt(2 ** n)) / np.sqrt(2 ** n)
    return np.abs(psi) ** 2


def model(p0, q):
    """p_q = p0 XOR-convolved with independent flips: multiply parities by r."""
    n = len(q)
    b = bits(n)
    c = wht(p0)                                   # c_S for every S
    r = np.prod(np.where(b == 1, 1 - 2 * q, 1.0), axis=1)
    return wht(c * r) / 2 ** n


def flip_model_p0(n, E, theta, phi):
    """Classical counterpart: every term flips its qubits with prob sin^2(angle)."""
    b = bits(n)
    cS = np.ones(2 ** n)
    for (j, k), th in zip(E, theta):
        cut = b[:, j] ^ b[:, k]
        cS *= np.where(cut == 1, np.cos(2 * th), 1.0)
    for j in range(n):
        cS *= np.where(b[:, j] == 1, np.cos(2 * phi[j]), 1.0)
    return wht(cS) / 2 ** n


def kappa_terms(q, qs):
    return np.maximum(np.abs(np.log(q / qs)), np.abs(np.log((1 - q) / (1 - qs))))


def tv(p, q):
    return 0.5 * np.abs(p - q).sum()


# --------------------------------------------------------------------------
n, E = lattice(4, 4)
theta = np.full(len(E), np.pi / 8)
phi = np.full(n, np.pi / 8)
p0 = circuit_p0(n, E, theta, phi)
B = bits(n)
deg = np.zeros(n, int)
for j, k in E:
    deg[j] += 1
    deg[k] += 1
c = np.cos(2 * phi) * np.cos(np.pi / 4) ** deg
c_num = wht(p0)[2 ** np.arange(n)]
print("visibility formula vs exact, max dev:", np.abs(c - c_num).max())
print("normalization p0:", p0.sum())

# ---- 1. pointwise ratio bound, local version, chi^2 version ----------------
print("\n[1] bounds for random pairs (q*, q)")
worst = dict(point=0, local=0, chi=0, chiev=0)
for trial in range(20):
    qs = rng.uniform(0.02, 0.2, n)
    q = np.clip(qs + rng.normal(0, 0.01, n), 1e-3, 0.5)
    ps, pq = model(p0, qs), model(p0, q)
    kt = kappa_terms(q, qs)
    lr = np.abs(np.log(pq / ps)).max()
    worst["point"] = max(worst["point"], lr / kt.sum())
    # events on a subset S of bits: marginal ratio against kappa_S
    for _ in range(20):
        S = rng.choice(n, size=rng.integers(1, 6), replace=False)
        key = (B[:, S] * (2 ** np.arange(len(S)))).sum(1)
        ms = np.bincount(key, weights=ps)
        mq = np.bincount(key, weights=pq)
        worst["local"] = max(worst["local"], np.abs(np.log(mq / ms)).max() / kt[S].sum())
    chi_x = ((pq - ps) ** 2 / ps).sum()
    chi_B = np.prod(1 + (q - qs) ** 2 / (qs * (1 - qs))) - 1
    worst["chi"] = max(worst["chi"], chi_x / chi_B)
    for _ in range(50):
        A = rng.random(2 ** n) < rng.choice([1e-3, 1e-2, 0.1, 0.5])
        pA = ps[A].sum()
        worst["chiev"] = max(worst["chiev"],
                             abs(pq[A].sum() - pA) / np.sqrt(chi_B * pA * (1 - pA)))
print("  max |ln p_q/p_q*| / kappa        :", worst["point"], "(must be <= 1)")
print("  max local |ln ratio| / kappa_S   :", worst["local"], "(must be <= 1)")
print("  chi2(p_q||p_q*) / chi2(B_q||B_q*):", worst["chi"], "(must be <= 1)")
print("  |dp(A)| / sqrt(chi2 p(1-p))      :", worst["chiev"], "(must be <= 1)")

# ---- 2. rare collective events: learned model against counting -------------
print("\n[2] rare events, model prediction vs counting in the data")
qs = rng.uniform(0.02, 0.15, n)
ps = model(p0, qs)
weight = B.sum(1)
# largest connected cluster of ones on the 4x4 lattice
def largest_cluster():
    out = np.zeros(2 ** n, int)
    nb = [[] for _ in range(n)]
    for j, k in E:
        nb[j].append(k)
        nb[k].append(j)
    for x in range(2 ** n):
        on = B[x]
        seen = np.zeros(n, bool)
        best = 0
        for s in range(n):
            if on[s] and not seen[s]:
                stack, size = [s], 0
                seen[s] = True
                while stack:
                    u = stack.pop()
                    size += 1
                    for v in nb[u]:
                        if on[v] and not seen[v]:
                            seen[v] = True
                            stack.append(v)
                best = max(best, size)
        out[x] = best
    return out
clus = largest_cluster()
events = {
    "weight >= 12": weight >= 12,
    "weight >= 13": weight >= 13,
    "weight <= 3": weight <= 3,
    "cluster >= 9": clus >= 9,
    "cluster >= 11": clus >= 11,
    "row 1 all ones": B[:, :4].sum(1) == 4,
}
cdf = np.cumsum(ps)
for M in (10 ** 3, 10 ** 4, 10 ** 5):
    print(f"  M = {M}")
    reps = 200
    res = {k: [] for k in events}
    kap, chi, tvs, tvub = [], [], [], []
    for _ in range(reps):
        x = np.searchsorted(cdf, rng.random(M))
        x = np.minimum(x, 2 ** n - 1)
        mt = 1 - 2 * B[x].mean(0)
        qt = np.clip((1 - mt / c) / 2, 1e-4, 1 - 1e-4)
        pq = model(p0, qt)
        emp = np.bincount(x, minlength=2 ** n) / M
        kap.append(kappa_terms(qt, qs).sum())
        chi.append(np.prod(1 + (qt - qs) ** 2 / (qs * (1 - qs))) - 1)
        tvs.append(tv(pq, ps))
        tvub.append(np.abs(qt - qs).sum())
        for k, A in events.items():
            res[k].append((pq[A].sum(), emp[A].sum()))
    print(f"    median kappa {np.median(kap):.3f}  median chi2 {np.median(chi):.2e}"
          f"  median TV {np.median(tvs):.4f}  median sum|dq| {np.median(tvub):.4f}")
    for k, A in events.items():
        pA = ps[A].sum()
        r = np.array(res[k])
        rel_model = np.sqrt(np.mean((r[:, 0] / pA - 1) ** 2))
        rel_count = np.sqrt(np.mean((r[:, 1] / pA - 1) ** 2))
        zero = np.mean(r[:, 1] == 0)
        print(f"    {k:16s} p={pA:.2e}  rel.err model {rel_model:.3f}  counting {rel_count:.3f}"
              f"  (theory {np.sqrt((1 - pA) / (M * pA)):.3f}, never seen in {zero:.0%} of data sets)")

# ---- 3. classical flip model ----------------------------------------------
print("\n[3] classical flip model (same single-qubit and edge-pair parities)")
pcl = flip_model_p0(n, E, theta, phi)
print("  min prob of flip model:", pcl.min())
cq, ccl = wht(p0), wht(pcl)
order = B.sum(1)
print("  singles: max |c_j - c_j^cl| =", np.abs(cq - ccl)[order == 1].max())
edge_idx = [(1 << j) | (1 << k) for j, k in E]
print("  edge pairs: max dev =", np.abs(cq - ccl)[edge_idx].max())
print("  all pairs:  max dev =", np.abs(cq - ccl)[order == 2].max())
for k in (2, 3, 4):
    print(f"  order {k}: rms c_S {np.sqrt(np.mean(cq[order == k] ** 2)):.4f}"
          f"  rms dev {np.sqrt(np.mean((cq - ccl)[order == k] ** 2)):.4f}")
for qv in (0.0, 0.01, 0.05, 0.1, 0.2):
    qq = np.full(n, qv)
    print(f"  q = {qv:4.2f}: TV(model, flip model) = {tv(model(p0, qq), model(pcl, qq)):.4f}")
for ang in (np.pi / 16, np.pi / 12):
    th2, ph2 = np.full(len(E), ang), np.full(n, ang)
    print(f"  theta=phi=pi/{round(np.pi / ang)}: TV at q=0: "
          f"{tv(circuit_p0(n, E, th2, ph2), flip_model_p0(n, E, th2, ph2)):.4f}")

# tree: the two coincide when there are no vertex phases
nt = 8
Et = [(i, i + 1) for i in range(nt - 1)]
tht = rng.uniform(0.1, 0.7, len(Et))
print("  chain without vertex phases, TV:",
      tv(circuit_p0(nt, Et, tht, np.zeros(nt)), flip_model_p0(nt, Et, tht, np.zeros(nt))))
Ec = Et + [(nt - 1, 0)]
thc = rng.uniform(0.1, 0.7, len(Ec))
print("  ring without vertex phases,  TV:",
      tv(circuit_p0(nt, Ec, thc, np.zeros(nt)), flip_model_p0(nt, Ec, thc, np.zeros(nt))))
print("  chain with vertex phases pi/8, TV:",
      tv(circuit_p0(nt, Et, tht, np.full(nt, np.pi / 8)),
         flip_model_p0(nt, Et, tht, np.full(nt, np.pi / 8))))

# ---- 4. first-order sensitivity of an event probability --------------------
print("\n[4] first-order prediction of the relative error of p(A), M = 1e4")
M = 10 ** 4
r = 1 - 2 * qs
cS = wht(p0)
mS = cS * np.prod(np.where(B == 1, r, 1.0), axis=1)
m1 = mS[2 ** np.arange(n)]
cov_m = np.array([[mS[(1 << j) ^ (1 << k)] if j != k else 1.0 for k in range(n)]
                  for j in range(n)]) - np.outer(m1, m1)
cov_q = cov_m / (4 * np.outer(c, c) * M)
idx = np.arange(2 ** n)
for k, A in events.items():
    pA = ps[A].sum()
    g = np.array([(ps[idx[A] ^ (1 << j)].sum() / pA - 1) / r[j] for j in range(n)])
    full = np.sqrt(g @ cov_q @ g)
    diag = np.sqrt((g ** 2 * np.diag(cov_q)).sum())
    print(f"    {k:16s} first order {full:.4f} (independent errors {diag:.4f}),"
          f" counting {np.sqrt((1 - pA) / (M * pA)):.4f}, max|g| {np.abs(g).max():.2f}")

# ---- 5. flip model at small angles (high visibility) -----------------------
print("\n[5] flip model against the circuit at small angles, q = 0")
for ang in (0.05, 0.1, 0.15, 0.2):
    th2, ph2 = np.full(len(E), ang), np.full(n, ang)
    cmin = np.cos(2 * ang) ** 5
    print(f"  angle {ang:.2f}: c_min {cmin:.3f}, largest P(x_j=1) at q=0 {(1 - cmin) / 2:.3f},"
          f" TV {tv(circuit_p0(n, E, th2, ph2), flip_model_p0(n, E, th2, ph2)):.4f}")
