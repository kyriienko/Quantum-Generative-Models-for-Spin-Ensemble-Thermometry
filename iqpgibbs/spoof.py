"""Moment-matching classical samplers ("spoofers") for the thermal IQP model.

Implements the opponents of E41, after Crognaletti
et al., arXiv:2612.00529 (CF below).  Each is built only from parity averages
``m_S`` of bounded order, which are classically computable for our model:

* :class:`ProductMixture` -- uniform mixture of product distributions fitted
  to parities by gradient descent (CF Eqs. 7-8);
* :class:`BayesNet` -- every variable conditioned on at most ``k`` earlier
  ones, with the conditionals taken from subset marginals (CF App. E);
* :func:`herding` -- the greedy list of strings behind CF Theorem 1.

For ``n <= 24`` each returns its exact distribution, so that the distance to
the model is exact.  Conventions follow :mod:`iqpgibbs.hardness`: bit ``j`` of
an index is qubit ``j`` and the transform index is the subset mask.
"""

from __future__ import annotations

from math import comb

import numpy as np

from .hardness import LOG2, fwht_inplace, popcount, tv


# ---------------------------------------------------------------------------
# Subsets
# ---------------------------------------------------------------------------
def gaussian_a(sigma2):
    """Parameter ``a`` of the Gaussian-kernel weights ``a^|S| (1-a)^(n-|S|)``."""
    return 0.5 * (1.0 - np.exp(-1.0 / (2.0 * sigma2)))


def order_weights(n, a, kmax=None, kmin=1):
    """Probability of each subset order under the Gaussian-kernel weights,
    restricted to ``kmin <= |S| <= kmax`` and normalised."""
    kmax = n if kmax is None else min(kmax, n)
    w = np.zeros(n + 1)
    for k in range(kmin, kmax + 1):
        w[k] = comb(n, k) * a ** k * (1.0 - a) ** (n - k)
    return w / w.sum()


def sample_subsets(n, pk, B, rng):
    """``B`` subsets: order drawn from ``pk``, then uniform among that order.
    Returns the membership matrix (B, n) of 0/1 and the integer masks."""
    k = rng.choice(n + 1, size=B, p=pk)
    r = rng.random((B, n))
    thr = np.sort(r, axis=1)[np.arange(B), np.maximum(k, 1) - 1]
    A = (r <= thr[:, None]) & (k[:, None] > 0)
    masks = (A.astype(np.int64) << np.arange(n, dtype=np.int64)).sum(axis=1)
    return A, masks


def mmd2_from_delta(d2_by_order, n, sigma2):
    """Squared Gaussian MMD from the summed squared parity differences per order."""
    a = gaussian_a(sigma2)
    k = np.arange(n + 1)
    return float((a ** k * (1.0 - a) ** (n - k) * d2_by_order).sum())


# ---------------------------------------------------------------------------
# Mixture of product distributions
# ---------------------------------------------------------------------------
class ProductMixture:
    """``q(x) = (1/R) sum_r prod_j Bernoulli(x_j; p_jr)``.

    Stored through ``u[j, r] = 1 - 2 p_jr``, so that the parity of a set is
    ``(1/R) sum_r prod_{j in S} u[j, r]`` exactly.
    """

    def __init__(self, u):
        self.u = np.asarray(u, dtype=float)
        self.n, self.R = self.u.shape

    def parities(self, A):
        """Exact parities for a membership matrix ``A`` (B, n)."""
        A = np.asarray(A, dtype=bool)
        out = np.empty(A.shape[0])
        for b in range(A.shape[0]):
            out[b] = np.prod(self.u[A[b]], axis=0).mean()
        return out

    def sample(self, M, rng):
        """``M`` strings as a (M, n) array of 0/1."""
        r = rng.integers(self.R, size=M)
        p1 = 0.5 * (1.0 - self.u[:, r].T)
        return (rng.random((M, self.n)) < p1).astype(np.uint8)

    def distribution(self, chunk_elems=1 << 25):
        """Exact distribution, length ``2**n`` (sum of Kronecker products)."""
        import torch

        n, R = self.n, self.R
        N = 1 << n
        p1 = torch.from_numpy(0.5 * (1.0 - self.u))  # (n, R)
        out = torch.zeros(N, dtype=torch.float64)
        step = max(1, chunk_elems // N)
        for s in range(0, R, step):
            pc = p1[:, s:s + step]  # (n, c)
            P = torch.ones((pc.shape[1], 1), dtype=torch.float64)
            for j in range(n):
                pj = pc[j][:, None]
                P = torch.cat([P * (1.0 - pj), P * pj], dim=1)
            out += P.sum(0)
        return (out / R).numpy()


def fit_mixture(n, target, K_fit, R, m1=None, steps=3000, batch=4096, lr=0.05,
                stages=(0.15, 0.4, 1.0), init_noise=0.3, seed=0, extra=None,
                extra_frac=0.25, log=None):
    """Fit a :class:`ProductMixture` to parities of order ``<= K_fit``.

    ``target(masks)`` returns the exact parities for an int64 array of masks.
    Subsets are drawn as in CF: the order from the Gaussian-kernel weights
    restricted to ``1..K_fit``, then uniformly; the kernel parameter is raised
    in stages so that low orders are fitted first.  ``stages`` gives the mean
    order of each stage as a fraction of ``K_fit / 2`` (before restriction).
    ``extra`` is an optional array of masks of any order (heavy parities) that
    fill a fraction ``extra_frac`` of every batch.  Returns the mixture and
    the loss trace (mean squared parity error per logged step).
    """
    import torch

    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(int(seed))
    if m1 is None:
        m1 = target(np.int64(1) << np.arange(n, dtype=np.int64))
    m1 = np.clip(np.asarray(m1, float), -0.999, 0.999)
    lam0 = torch.from_numpy(np.arctanh(m1))[:, None]
    lam = (lam0 + init_noise * torch.randn((n, R), generator=gen, dtype=torch.float64)).float()
    lam.requires_grad_(True)
    opt = torch.optim.Adam([lam], lr=lr)
    per = steps // len(stages)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.02)
    n_extra = 0
    if extra is not None and len(extra):
        extra = np.asarray(extra, dtype=np.int64)
        n_extra = int(round(extra_frac * batch))
        extra_A = ((extra[:, None] >> np.arange(n, dtype=np.int64)) & 1).astype(bool)
        extra_t = np.asarray(target(extra), float)
    trace = []
    for it in range(steps):
        frac = stages[min(it // per, len(stages) - 1)]
        a = min(max(frac * K_fit / (2.0 * n), 0.5 / n), 0.5)
        pk = order_weights(n, a, kmax=K_fit)
        A, masks = sample_subsets(n, pk, batch - n_extra, rng)
        t = np.asarray(target(masks), float)
        if n_extra:
            pick = rng.integers(len(extra), size=n_extra)
            A = np.concatenate([A, extra_A[pick]])
            t = np.concatenate([t, extra_t[pick]])
        At = torch.from_numpy(A.astype(np.float32))
        tt = torch.from_numpy(t.astype(np.float32))
        u = torch.tanh(lam)
        logabs = torch.log(u.abs() + 1e-12)
        neg = (u < 0).float()
        with torch.no_grad():  # integer parity; torch.remainder is slow here
            sign = 1.0 - 2.0 * ((At @ neg).to(torch.int32) & 1).float()
        mu = (sign * torch.exp(At @ logabs)).mean(1)
        loss = ((mu - tt) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if it % 50 == 0 or it == steps - 1:
            trace.append((it, loss.item()))
            if log is not None:
                log(it, loss.item())
    return ProductMixture(torch.tanh(lam).detach().double().numpy()), np.array(trace)


# ---------------------------------------------------------------------------
# Marginals from the spectrum
# ---------------------------------------------------------------------------
def submasks(A):
    """Masks of all subsets of the qubit list ``A``; bit ``t`` of the position
    in the returned array says whether ``A[t]`` is in the subset."""
    idx = np.zeros(1, dtype=np.int64)
    for j in A:
        idx = np.concatenate([idx, idx | (np.int64(1) << np.int64(j))])
    return idx


def marginal(target, A):
    """Marginal distribution on the qubit list ``A`` (length ``2**len(A)``,
    bit ``t`` of the index is qubit ``A[t]``), from parities on subsets of A."""
    v = np.array(target(submasks(A)), dtype=float)
    fwht_inplace(v)
    v /= v.shape[0]
    return v


def entropy(p):
    """Shannon entropy in nats of a (possibly slightly negative) table."""
    p = p[p > 1e-300]
    return float(-(p * np.log(p)).sum())


# ---------------------------------------------------------------------------
# Bounded-parent Bayesian network
# ---------------------------------------------------------------------------
class BayesNet:
    """``q(x) = prod_i q(x_{o_i} | parents of o_i)`` along the order ``o``.

    ``parents[i]`` lists the parents of variable ``order[i]`` (all earlier in
    the order); ``tables[i]`` has shape ``(2**len(parents[i]), 2)`` and holds
    the conditional distribution, with bit ``t`` of the row index the value
    of ``parents[i][t]``.
    """

    def __init__(self, n, order, parents, tables, cross_entropy=None):
        self.n = n
        self.order = list(order)
        self.parents = [list(p) for p in parents]
        self.tables = tables
        self.cross_entropy = cross_entropy  # sum_i H(x_i | parents), nats

    def distribution(self):
        """Exact distribution, length ``2**n``."""
        N = 1 << self.n
        x = np.arange(N, dtype=np.uint32)
        logp = np.zeros(N)
        for v, pa, T in zip(self.order, self.parents, self.tables):
            loc = np.zeros(N, dtype=np.uint32)
            for t, j in enumerate(pa):
                loc |= ((x >> np.uint32(j)) & np.uint32(1)) << np.uint32(t)
            xv = (x >> np.uint32(v)) & np.uint32(1)
            logp += np.log(np.maximum(T, 1e-300))[loc, xv]
        return np.exp(logp)

    def sample(self, M, rng):
        """``M`` strings as a (M, n) array of 0/1 (sequential, exact)."""
        x = np.zeros((M, self.n), dtype=np.uint8)
        for v, pa, T in zip(self.order, self.parents, self.tables):
            loc = np.zeros(M, dtype=np.int64)
            for t, j in enumerate(pa):
                loc |= x[:, j].astype(np.int64) << t
            x[:, v] = rng.random(M) < T[loc, 1]
        return x


def _conditional_table(target, v, pa):
    """Conditional of ``v`` given the list ``pa``, clipped to a distribution."""
    joint = np.maximum(marginal(target, list(pa) + [v]), 0.0)  # top bit is v
    half = joint.shape[0] // 2
    T = np.stack([joint[:half], joint[half:]], axis=1)
    s = T.sum(1, keepdims=True)
    return np.where(s > 0, T / np.where(s > 0, s, 1.0), 0.5)


def fit_bayesnet(n, target, order, ks, cand_limit=None):
    """Greedy bounded-parent networks along ``order`` for every ``k`` in ``ks``.

    For each variable the parents are added one at a time among the earlier
    variables, each time the one that lowers the conditional entropy
    ``H(x_v | parents)`` most.  The parent sets for different ``k`` are nested,
    so one greedy pass serves all of them.  ``sum_v H(x_v | parents)`` is the
    cross-entropy of the network on the target; it needs only marginals on
    ``k + 1`` variables, so a spoofer can use it to choose among orders.
    ``cand_limit`` restricts the candidates to the nearest earlier variables
    in the order (None: all).  Returns ``{k: BayesNet}``.
    """
    ks = sorted(ks)
    kmax = ks[-1]
    chosen = []  # parent list at full depth, in the order they were added
    hcond = []   # hcond[i][d] = H(x_v | first d parents)
    for i, v in enumerate(order):
        prev = list(order[:i]) if cand_limit is None else list(order[max(0, i - cand_limit):i])
        pa = []
        h = [entropy(np.maximum(marginal(target, [v]), 0.0))]
        h_pa = 0.0
        while len(pa) < min(kmax, len(prev)):
            best = None
            for c in prev:
                if c in pa:
                    continue
                trial = pa + [c]
                h_tr = entropy(np.maximum(marginal(target, trial), 0.0))
                h_joint = entropy(np.maximum(marginal(target, trial + [v]), 0.0))
                val = h_joint - h_tr
                if best is None or val < best[0]:
                    best = (val, c, h_tr)
            pa.append(best[1])
            h.append(best[0])
            h_pa = best[2]
        chosen.append(pa)
        hcond.append(h)
    nets = {}
    for k in ks:
        parents = [pa[:k] for pa in chosen]
        tables = [_conditional_table(target, v, pa) for v, pa in zip(order, parents)]
        ce = sum(h[min(k, len(h) - 1)] for h in hcond)
        nets[k] = BayesNet(n, order, parents, tables, cross_entropy=ce)
    return nets


def pair_mutual_information(n, target):
    """Matrix of pair mutual informations (nats) from parities of order <= 2."""
    h1 = [entropy(np.maximum(marginal(target, [j]), 0.0)) for j in range(n)]
    I = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            I[i, j] = I[j, i] = h1[i] + h1[j] - entropy(np.maximum(marginal(target, [i, j]), 0.0))
    return I


def chow_liu_order(n, target):
    """Breadth-first order of the maximum spanning tree of the pair mutual
    information, rooted at the variable with the largest total information."""
    import networkx as nx

    I = pair_mutual_information(n, target)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            G.add_edge(i, j, weight=I[i, j])
    T = nx.maximum_spanning_tree(G)
    root = int(np.argmax(I.sum(1)))
    return [root] + [v for _, v in nx.bfs_edges(T, root)]


def graph_bfs_order(n, edges, root=None):
    """Breadth-first order of the interaction graph (all components)."""
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    order = []
    seen = set()
    starts = ([root] if root is not None else []) + sorted(G.nodes, key=lambda v: -G.degree[v])
    for s in starts:
        if s in seen:
            continue
        comp = [s] + [v for _, v in nx.bfs_edges(G, s)]
        order += comp
        seen.update(comp)
    return order


# ---------------------------------------------------------------------------
# Greedy herding (CF Theorem 1), exhaustive maximiser, small n
# ---------------------------------------------------------------------------
def herding(m, n, sigma2, k, steps, start=0):
    """List of strings whose uniform law approaches the spectrum ``m`` in the
    Gaussian MMD truncated at order ``k``.

    At step ``t`` the string that maximises
    ``G(x) = sum_{|S|<=k} w(S) [m_S - mu_t(S)] chi_S(x)`` is appended and the
    list measure is updated with weight ``1/(t+1)``.  The maximiser is found by
    exhaustive search through one Walsh transform, so ``n <= ~22``.  Returns
    the list and, per step, the truncated and the full squared MMD.
    """
    N = 1 << n
    w = popcount(n)
    a = gaussian_a(sigma2)
    kk = np.arange(n + 1)
    wk = a ** kk * (1.0 - a) ** (n - kk)
    wS = wk[w]
    wS_trunc = np.where(w <= k, wS, 0.0)

    def chi(x):  # (-1)^{S.x} for every S
        v = np.zeros(N)
        v[x] = 1.0
        return fwht_inplace(v)

    xs = [int(start)]
    mu = chi(xs[0])
    hist = []
    for t in range(1, steps + 1):
        d = m - mu
        hist.append((float((wS_trunc * d * d).sum()), float((wS * d * d).sum())))
        if t == steps:
            break
        G = wS_trunc * d
        fwht_inplace(G)
        x = int(np.argmax(G))
        xs.append(x)
        g = 1.0 / (t + 1)
        mu = (1.0 - g) * mu + g * chi(x)
    return xs, np.array(hist)


def list_distribution(xs, n):
    p = np.bincount(np.asarray(xs, dtype=np.int64), minlength=1 << n).astype(float)
    return p / p.sum()


# ---------------------------------------------------------------------------
# Scoring a spoofer against the model
# ---------------------------------------------------------------------------
def score(p, s, n, w=None, m=None):
    """Exact distances between the model ``p`` and a spoofer ``s``.

    Returns total variation, relative entropy ``KL(p || s)`` in bits per
    qubit, the Bhattacharyya coefficient, collision ratios, and per order the
    summed squared and the largest parity difference.
    """
    w = popcount(n) if w is None else w
    if m is None:
        m = np.array(p, dtype=float)
        fwht_inplace(m)
    ms = np.array(s, dtype=float)
    fwht_inplace(ms)
    d = m - ms
    N = 1 << n
    sc = np.maximum(s, 1e-300)
    mask = p > 0
    kl = float((p[mask] * (np.log(p[mask]) - np.log(sc[mask]))).sum())
    d2 = np.bincount(w, weights=d * d, minlength=n + 1)
    dmax = np.zeros(n + 1)
    np.maximum.at(dmax, w, np.abs(d))
    return dict(
        tv=tv(p, s),
        kl_bits_per_qubit=kl / LOG2 / n,
        bhatt=float(np.sqrt(np.maximum(p, 0) * np.maximum(s, 0)).sum()),
        Z_p=float(N * (p * p).sum()),
        Z_s=float(N * (s * s).sum()),
        d2_by_order=d2,
        dmax_by_order=dmax,
    )
