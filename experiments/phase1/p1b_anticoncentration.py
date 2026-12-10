"""Anticoncentration of the F_sparse ensemble.

Ensemble F_sparse(n, p): edges of G(n, p) (each pair independently with prob. p), edge angle
theta_e = s_e * pi/8 with s_e ~ U{+1,-1}, local phase phi_j ~ U{pi/8, 3pi/8, 5pi/8, 7pi/8}.

Claim (exact):  alpha(n,p) := 2^{2n} E_C |<0|C|0>|^4  =  E_C[Z_0]
                 = sum_m C(n,m) 2^{-n} g_p(m),   g_p(m) = sum_k C(m,k) (1-p)^{k(m-k)}.
Checks: (A) exhaustive ensemble average at n=3,4;  (B) Monte Carlo E_C[Z_0] at n=12..24;
        (C) alpha(n, gamma ln n / n) for n up to 1e4 and several gamma;
        (D) c_min = 2^{-(d_max+1)/2} scaling of the ensemble;
        (E) regime-L learning on one n=24 instance.
"""
import sys, math, itertools, time
import numpy as np
from scipy.special import gammaln
sys.path.insert(0, sys.argv[1])
from iqpgibbs import graphs, circuit, exact, learn, moments

ODD = np.array([1, 3, 5, 7]) * math.pi / 8


def alpha_formula(n, p):
    """alpha(n,p) = sum_m C(n,m) 2^{-n} sum_k C(m,k) (1-p)^{k(m-k)}, in log space."""
    log1mp = math.log1p(-p)
    total = 0.0
    for m in range(n + 1):
        k = np.arange(m + 1)
        logterms = (gammaln(m + 1) - gammaln(k + 1) - gammaln(m - k + 1)) + k * (m - k) * log1mp
        gm = np.exp(logterms).sum()
        logw = gammaln(n + 1) - gammaln(m + 1) - gammaln(n - m + 1) - n * math.log(2)
        total += math.exp(logw) * gm
    return total


def fsparse(n, p, rng):
    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if rng.random() < p]
    g = graphs.Graph(n=n, edges=tuple(sorted(edges)), name="fsparse")
    theta = rng.choice([-1.0, 1.0], len(edges)) * math.pi / 8
    phi = rng.choice(ODD, n)
    return circuit.from_graph(g, theta if len(edges) else [], phi, name="fsparse")


def Z0_of(spec):
    P = exact.p0(spec.edges, spec.theta, spec.phi, n=spec.n)
    return (2 ** spec.n) * float(np.sum(P ** 2)), P


# ---------------------------------------------------------------- (A) exhaustive
print("== (A) exhaustive ensemble average of Z_0 vs formula ==")
for n, p in [(3, 0.5), (4, 0.5), (4, 0.3)]:
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    tot = 0.0
    for mask in range(1 << len(pairs)):
        edges = [pairs[t] for t in range(len(pairs)) if (mask >> t) & 1]
        wgraph = p ** len(edges) * (1 - p) ** (len(pairs) - len(edges))
        acc = 0.0
        cnt = 0
        for signs in itertools.product([-1.0, 1.0], repeat=len(edges)):
            theta = [s * math.pi / 8 for s in signs]
            for ph in itertools.product(ODD, repeat=n):
                P = exact.p0(tuple(edges), tuple(theta), tuple(ph), n=n)
                acc += (2 ** n) * float(np.sum(P ** 2)); cnt += 1
        tot += wgraph * acc / cnt
    print(f"n={n} p={p}: exhaustive E[Z0] = {tot:.10f}   formula alpha = {alpha_formula(n, p):.10f}")

# ---------------------------------------------------------------- (B) Monte Carlo
print("\n== (B) Monte Carlo E_C[Z_0] vs formula, p = gamma ln n / n ==")
rng = np.random.default_rng(20261018)
for gamma in (2.5, 3.0):
    for n, seeds in [(12, 40), (16, 30), (20, 16), (24, 6)]:
        p = gamma * math.log(n) / n
        t0 = time.time()
        zs = np.array([Z0_of(fsparse(n, p, rng))[0] for _ in range(seeds)])
        print(f"gamma={gamma} n={n}: MC mean Z0 = {zs.mean():.3f} +/- {zs.std(ddof=1)/math.sqrt(seeds):.3f} "
              f"(min {zs.min():.2f}, max {zs.max():.2f}, {seeds} seeds, {time.time()-t0:.0f}s)   formula = {alpha_formula(n, p):.3f}")

# ---------------------------------------------------------------- (C) formula to large n
print("\n== (C) alpha(n, gamma ln n / n) from the exact formula ==")
ns = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
print("gamma \\ n: " + " ".join(f"{n:>9d}" for n in ns))
for gamma in (1.5, 2.0, 2.2, 2.5, 3.0, 4.0):
    vals = [alpha_formula(n, min(0.999, gamma * math.log(n) / n)) for n in ns]
    print(f"gamma={gamma:3.1f}: " + " ".join(f"{v:9.3f}" for v in vals))

# ---------------------------------------------------------------- (D) visibility scaling
print("\n== (D) c_min = 2^{-(d_max+1)/2} of G(n, gamma ln n / n), 50 samples ==")
for gamma in (2.5, 3.0):
    rows = []
    for n in (100, 1000, 10000, 100000):
        p = gamma * math.log(n) / n
        dmax = [np.max(rng.binomial(n - 1, p, n)) for _ in range(50)]
        dm = float(np.mean(dmax))
        rows.append((n, dm, 2 ** (-(dm + 1) / 2)))
    exps = [-(math.log(rows[i + 1][2]) - math.log(rows[i][2])) / (math.log(rows[i + 1][0]) - math.log(rows[i][0])) for i in range(len(rows) - 1)]
    print(f"gamma={gamma}: " + "; ".join(f"n={n}: d_max={dm:.1f}, c_min={c:.2e}" for n, dm, c in rows)
          + f"   local exponents c_min ~ n^-x: {', '.join(f'{e:.2f}' for e in exps)}")

# ---------------------------------------------------------------- (E) regime-L learning at n=24
print("\n== (E) regime L on one F_sparse instance, n=24, gamma=3: sum_i q_i = 0.5 ==")
n, gamma = 24, 3.0
p = gamma * math.log(n) / n
spec = fsparse(n, p, np.random.default_rng(7))
c = np.array([moments.singleton_closed_form(spec, j) for j in range(n)])
rng2 = np.random.default_rng(11)
delta = rng2.uniform(0, 1, n); q_star = 0.5 * delta / delta.sum()
Z0, P0 = Z0_of(spec)
Pq = exact.xor_convolve(P0, exact.bernoulli(q_star))
tv_q_p0 = exact.tv(Pq, P0)
print(f"instance: edges={len(spec.edges)}, d_max={max(spec.degree())}, c_min={np.min(np.abs(c)):.4f}, Z0={Z0:.3f}, "
      f"TV(p_q, p_0) = {tv_q_p0:.4f} <= sum q = {q_star.sum():.3f}")
cdf = np.cumsum(Pq)
for M in (10 ** 5, 10 ** 6, 4 * 10 ** 6):
    u = rng2.random(M)
    xs = np.searchsorted(cdf, u)
    bits = ((xs[:, None] >> np.arange(n)) & 1).astype(np.int8)
    mhat = 1 - 2 * bits.mean(axis=0)
    q_hat = np.asarray(learn.invert_diagonal(mhat, c, rho_min=-1.0)[0], float)
    Pqh = exact.xor_convolve(P0, exact.bernoulli(q_hat))
    print(f"M={M:>8d}: max|q_hat-q*| = {np.max(np.abs(q_hat-q_star)):.4f}, L1 = {np.sum(np.abs(q_hat-q_star)):.4f}, "
          f"exact TV(p_qhat, p_q*) = {exact.tv(Pqh, Pq):.4f}")
