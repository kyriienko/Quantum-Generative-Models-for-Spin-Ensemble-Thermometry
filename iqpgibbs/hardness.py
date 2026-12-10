"""Cost drivers of known classical samplers for one IQP layer with thermal input.

Implements the observables of E26, all from the
exact base distribution ``p_0`` and its Walsh spectrum ``c_S`` (``n <= 24``):

* spectrum statistics (non-zero coefficients, degeneracy, weight by order);
* low-degree Fourier truncation and sparse (largest-coefficient) truncation,
  with the exact total variation after projection onto distributions;
* entanglement of the pre-measurement state ``D|+>`` across cuts;
* graph cost (treewidth bound, balanced cut), usable without a state;
* the number of samples a cross-entropy test needs to reject an opponent;
* learning cost from the single-qubit visibilities.

Conventions follow :mod:`iqpgibbs.conventions`: bit ``j`` of an index is qubit
``j`` and the transform index is the subset mask.
"""

from __future__ import annotations

import numpy as np

from . import exact
from .circuit import IQPSpec, from_graph
from .graphs import Graph, _mk, square

LOG2 = np.log(2.0)


# ---------------------------------------------------------------------------
# Transforms and small helpers
# ---------------------------------------------------------------------------
def fwht_inplace(a):
    """Unnormalised Walsh-Hadamard transform of a contiguous 1D array, in place
    and without temporaries (real or complex).  Returns ``a``."""
    N = a.shape[0]
    h = 1
    while h < N:
        b = a.reshape(-1, 2, h)
        l = b[:, 0, :]
        r = b[:, 1, :]
        l += r          # l' = l + r
        r *= -2.0
        r += l          # r' = l' - 2r = l - r
        h *= 2
    return a


def popcount(n):
    """Hamming weight of every index in ``[0, 2**n)`` (uint8)."""
    w = np.zeros(1 << n, dtype=np.uint8)
    for j in range(n):
        w[1 << j: 1 << (j + 1)] = w[: 1 << j] + 1
    return w


def h2(p):
    """Binary entropy in bits (0 at the end points)."""
    p = np.clip(np.asarray(p, float), 1e-300, 1 - 1e-16)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def project(p):
    """Clip to non-negative and renormalise (in place)."""
    np.maximum(p, 0.0, out=p)
    s = p.sum()
    if s > 0:
        p /= s
    return p


def tv(p, s):
    return 0.5 * float(np.abs(p - s).sum())


def base_distribution(spec: IQPSpec):
    """Exact ``p_0`` (float64, length ``2**n``)."""
    n = spec.n
    phase = exact.base_phase(spec.edges, spec.theta, spec.phi, n)
    a = np.exp(1j * phase)
    fwht_inplace(a)
    p = (a.real ** 2 + a.imag ** 2) / float(1 << n) ** 2
    return p


def spectrum(p):
    """All Walsh coefficients ``c_S = sum_x p(x) (-1)^{S.x}`` (index = mask)."""
    c = np.array(p, dtype=float, copy=True)
    return fwht_inplace(c)


def from_spectrum(m):
    """Inverse of :func:`spectrum` (a new array)."""
    p = np.array(m, dtype=float, copy=True)
    fwht_inplace(p)
    p /= p.shape[0]
    return p


def thermal_factor(q, n, w=None):
    """``prod_{j in S} (1 - 2 q_j)`` for every subset ``S``."""
    q = np.broadcast_to(np.asarray(q, float), (n,))
    f = np.ones(1 << n)
    for j in range(n):
        f[1 << j: 1 << (j + 1)] = f[: 1 << j] * (1.0 - 2.0 * q[j])
    return f


# ---------------------------------------------------------------------------
# Spectrum statistics
# ---------------------------------------------------------------------------
def spectrum_stats(m, w, n, tol=1e-10):
    """Statistics of a spectrum ``m`` (``m[0] = 1`` excluded where noted)."""
    a = np.abs(m[1:])
    sq = a ** 2
    nz = a > tol
    tot = float(sq.sum())
    Wk = np.bincount(w[1:], weights=sq, minlength=n + 1)
    Nk = np.bincount(w[1:], weights=nz.astype(float), minlength=n + 1)
    srt = np.sort(sq)[::-1]
    cum = np.cumsum(srt)
    out = dict(
        n_nonzero=int(nz.sum()),
        n_distinct=int(np.unique(np.round(a[nz], 9)).size),
        Z=1.0 + tot,
        Wk=Wk,
        Nk=Nk,
        participation=float(tot ** 2 / (sq ** 2).sum()) if tot > 0 else 0.0,
        K_l2_90=int(np.searchsorted(cum, 0.90 * tot) + 1) if tot > 0 else 0,
        K_l2_99=int(np.searchsorted(cum, 0.99 * tot) + 1) if tot > 0 else 0,
        mean_order=float((Wk * np.arange(n + 1)).sum() / tot) if tot > 0 else 0.0,
    )
    # histogram of log10 |m_S| over non-zero coefficients, 0.25-decade bins
    edges = np.arange(-10.0, 0.25, 0.25)
    out["hist_edges"] = edges
    out["hist"] = np.histogram(np.log10(a[nz]), bins=edges)[0] if nz.any() else np.zeros(len(edges) - 1, int)
    return out


# ---------------------------------------------------------------------------
# Truncation opponents
# ---------------------------------------------------------------------------
def lowdegree_curve(m, w, n, p):
    """Exact TV between ``p`` and the projected degree-``l`` truncation, l = 0..n."""
    out = np.zeros(n + 1)
    for ell in range(n + 1):
        s = project(from_spectrum(np.where(w <= ell, m, 0.0)))
        out[ell] = tv(p, s)
    return out


class SparseTruncation:
    """Keep the ``K`` largest ``|m_S|`` (the empty set always among them)."""

    def __init__(self, m, p):
        self.m = m
        self.p = p
        self.N = m.shape[0]
        self.order = np.argsort(-np.abs(m), kind="stable")

    def dist(self, K):
        K = int(min(max(K, 1), self.N))
        mh = np.zeros(self.N)
        idx = self.order[:K]
        mh[idx] = self.m[idx]
        fwht_inplace(mh)
        mh /= self.N
        return project(mh)

    def tv(self, K):
        return tv(self.p, self.dist(K))

    def curve(self):
        """TV at K = 1, 2, 4, ..., 2**n."""
        n = self.N.bit_length() - 1
        return np.array([self.tv(1 << j) for j in range(n + 1)])

    def kstar(self, curve, thr, steps=6):
        """Smallest K with TV <= thr, bracketed on the power-of-two grid and
        refined by ``steps`` bisections (TV is taken as monotone in K)."""
        ok = np.nonzero(curve <= thr)[0]
        j = int(ok[0])
        if j == 0:
            return 1
        lo, hi = 1 << (j - 1), 1 << j
        for _ in range(steps):
            if hi - lo <= 1:
                break
            mid = int(round(np.sqrt(lo * hi)))
            mid = min(max(mid, lo + 1), hi - 1)
            if self.tv(mid) <= thr:
                hi = mid
            else:
                lo = mid
        return hi


def first_below(curve, thr):
    ok = np.nonzero(curve <= thr)[0]
    return int(ok[0]) if ok.size else -1


def rejection_samples(p, s, n, z=3.0):
    """Samples the cross-entropy test (mean of ``log p`` over the samples) needs
    to tell opponent ``s`` from the model ``p`` at ``z`` standard errors on each
    side.  Returns ``inf`` if the two means coincide."""
    lp = np.log(np.maximum(p, 2.0 ** (-n) * 1e-9))
    mu_p = float(p @ lp)
    mu_s = float(s @ lp)
    var_p = max(float(p @ lp ** 2) - mu_p ** 2, 0.0)
    var_s = max(float(s @ lp ** 2) - mu_s ** 2, 0.0)
    gap = abs(mu_p - mu_s)
    if gap < 1e-14:
        return np.inf
    return float(z ** 2 * (np.sqrt(var_p) + np.sqrt(var_s)) ** 2 / gap ** 2)


# ---------------------------------------------------------------------------
# Entanglement of D|+> across cuts
# ---------------------------------------------------------------------------
def edge_entropy(spec: IQPSpec):
    """Per-edge entropy ``h2(cos^2 theta_e)`` in bits."""
    return h2(np.cos(np.asarray(spec.theta)) ** 2)


def cut_edge_bound(spec: IQPSpec, A):
    """Sum of edge entropies over the edges cut by the qubit set ``A`` (exact
    when the cut edges share no qubit, an upper bound otherwise) and the rank
    bound ``min(#qubits of A on the cut, #qubits of the rest on the cut)``."""
    A = set(int(a) for a in A)
    he = edge_entropy(spec)
    s, ta, tb = 0.0, set(), set()
    for (i, j), e in zip(spec.edges, he):
        if (i in A) != (j in A):
            s += e
            (ta if i in A else tb).add(i)
            (ta if j in A else tb).add(j)
    return float(s), min(len(ta), len(tb))


def plus_state_tensor(spec: IQPSpec):
    """``D|+>`` as a tensor with one axis per qubit (axis ``n-1-j`` is qubit ``j``)."""
    n = spec.n
    phase = exact.base_phase(spec.edges, spec.theta, spec.phi, n)
    return (np.exp(1j * phase) / np.sqrt(float(1 << n))).reshape([2] * n)


def schmidt_values(psi_t, n, A):
    """Squared Schmidt coefficients of the state across the qubit set ``A``."""
    A = [int(a) for a in A]
    B = [j for j in range(n) if j not in set(A)]
    axes = [n - 1 - j for j in A] + [n - 1 - j for j in B]
    mat = np.transpose(psi_t, axes).reshape(1 << len(A), 1 << len(B))
    sv = np.linalg.svd(mat, compute_uv=False)
    return sv ** 2


def entropy_stats(lam, keep=1e-3, tol=1e-12):
    lam = lam[lam > tol]
    lam = lam / lam.sum()
    S = float(-(lam * np.log2(lam)).sum())
    srt = np.sort(lam)[::-1]
    chi = int(np.searchsorted(np.cumsum(srt), 1.0 - keep) + 1)
    return S, int(lam.size), min(chi, int(lam.size))


def _nx(spec_or_graph, weights=None):
    import networkx as nx

    G = nx.Graph()
    G.add_nodes_from(range(spec_or_graph.n))
    for k, (i, j) in enumerate(spec_or_graph.edges):
        G.add_edge(i, j, w=float(weights[k]) if weights is not None else 1.0)
    return G


def best_bisection(spec: IQPSpec, tries=20, seed=0):
    """Balanced bipartition with the smallest sum of edge entropies found by
    Kernighan-Lin from ``tries`` starts.  Returns the qubit list of one half."""
    from networkx.algorithms.community import kernighan_lin_bisection

    G = _nx(spec, edge_entropy(spec))
    best, bestw = None, np.inf
    for t in range(tries):
        a, _ = kernighan_lin_bisection(G, weight="w", seed=seed + t)
        wcut, _ = cut_edge_bound(spec, a)
        if wcut < bestw:
            best, bestw = sorted(a), wcut
    return best


def _profile(spec, order):
    """Largest prefix-cut edge bound along a linear ordering."""
    worst = 0.0
    for k in range(1, spec.n):
        worst = max(worst, cut_edge_bound(spec, order[:k])[0])
    return worst


def best_ordering(spec: IQPSpec):
    """Linear ordering with the smallest worst prefix cut (edge bound) among the
    natural, reverse Cuthill-McKee and Fiedler orderings."""
    import networkx as nx
    from networkx.utils import reverse_cuthill_mckee_ordering

    n = spec.n
    G = _nx(spec)
    cands = [list(range(n)), list(reverse_cuthill_mckee_ordering(G))]
    L = nx.laplacian_matrix(G, nodelist=range(n)).toarray().astype(float)
    vals, vecs = np.linalg.eigh(L)
    k = int(np.argmax(vals > 1e-9))  # first non-zero mode
    cands.append(list(np.argsort(vecs[:, k], kind="stable")))
    scores = [_profile(spec, o) for o in cands]
    return [int(v) for v in cands[int(np.argmin(scores))]]


def entanglement(spec: IQPSpec, seed=0):
    """Entropy, rank and effective bond dimension across the best balanced
    bisection and along the best linear ordering (what an MPS pays)."""
    n = spec.n
    psi = plus_state_tensor(spec)
    A = best_bisection(spec, seed=seed)
    S, rk, chi = entropy_stats(schmidt_values(psi, n, A))
    bound, rkb = cut_edge_bound(spec, A)
    order = best_ordering(spec)
    prof = np.zeros((n - 1, 3))
    for k in range(1, n):
        prof[k - 1] = entropy_stats(schmidt_values(psi, n, order[:k]))
    return dict(
        S_bis=S, rank_bis=rk, chi_bis=chi, S_bis_edge_bound=bound, rank_bis_bound=rkb,
        S_mps=float(prof[:, 0].max()), rank_mps=int(prof[:, 1].max()),
        chi_mps=int(prof[:, 2].max()), mps_profile=prof[:, 0],
    )


def graph_cost(spec: IQPSpec, tries=20, seed=0):
    """Quantities that need the graph and angles only (any ``n``)."""
    from networkx.algorithms.approximation import treewidth_min_fill_in

    G = _nx(spec)
    tw, _ = treewidth_min_fill_in(G)
    A = best_bisection(spec, tries=tries, seed=seed)
    bound, rkb = cut_edge_bound(spec, A)
    A = set(A)
    ncut = sum(1 for i, j in spec.edges if (i in A) != (j in A))
    deg = np.array(spec.degree())
    return dict(treewidth_ub=int(tw), bis_edges=int(ncut), bis_entropy_bound=bound,
                bis_rank_bound=int(rkb), n_edges=len(spec.edges),
                deg_mean=float(deg.mean()), deg_max=int(deg.max()))


# ---------------------------------------------------------------------------
# Exact cut spectra from the cut edges alone (any n) -- E28
# ---------------------------------------------------------------------------
# For one layer, gates inside either side of a cut are local unitaries and the
# vertex phases are local too, so the Schmidt spectrum across the cut is that of
# prod_{cut edges} exp(i theta Z_a Z_b) |+>.  It factorises over the connected
# components of the bipartite graph of cut edges.  For one component with ``s``
# qubits on its smaller side, the reduced state on that side is
#   G[z, z'] = 2^-s prod_b cos(f_b(z) - f_b(z')),  f_b(z) = sum_a theta_ab z_a,
# a real symmetric 2^s x 2^s matrix.

def _component_spectrum(small, large, th):
    """Eigenvalues of the reduced state of one cut component.  ``th[(a, b)]`` is
    the angle between ``a`` in ``small`` and ``b`` in ``large``."""
    s = len(small)
    if s == 1 and len(large) == 1:
        c = np.cos(th[(small[0], large[0])]) ** 2
        return np.array([c, 1.0 - c])
    z = 1.0 - 2.0 * ((np.arange(1 << s)[:, None] >> np.arange(s)) & 1)  # [2^s, s]
    G = np.full((1 << s, 1 << s), 1.0 / (1 << s))
    for b in large:
        f = z @ np.array([th.get((a, b), 0.0) for a in small])
        G *= np.cos(f[:, None] - f[None, :])
    lam = np.linalg.eigvalsh(G)
    return np.clip(lam, 0.0, None)


def cut_components(spec: IQPSpec, A):
    """Connected components of the bipartite cut graph: list of
    ``(small_side, large_side, angles)``."""
    import networkx as nx

    A = set(int(a) for a in A)
    G = nx.Graph()
    ang = {}
    for (i, j), t in zip(spec.edges, spec.theta):
        if (i in A) != (j in A):
            a, b = (i, j) if i in A else (j, i)
            G.add_edge(("a", a), ("b", b))
            ang[(a, b)] = float(t)
    comps = []
    for comp in nx.connected_components(G):
        la = sorted(v for s, v in comp if s == "a")
        lb = sorted(v for s, v in comp if s == "b")
        if len(la) <= len(lb):
            comps.append((la, lb, {(a, b): t for (a, b), t in ang.items() if a in la and b in lb}))
        else:
            comps.append((lb, la, {(b, a): t for (a, b), t in ang.items() if a in la and b in lb}))
    return comps


_BIN = 0.02      # bits
_XMAX = 120.0    # eigenvalues below 2^-120 are dropped from the bond count


def cut_spectrum_stats(spec: IQPSpec, A, max_side=12, keeps=(1e-2, 1e-3)):
    """Exact entropy (bits), log2 rank and log2 of the bond dimension that keeps
    all but ``keep`` of the weight, across the cut ``A``.  Returns ``None`` for
    the exact fields if a component has more than ``max_side`` qubits on its
    smaller side; ``largest_side`` reports that size in any case."""
    comps = cut_components(spec, A)
    largest = max((len(c[0]) for c in comps), default=0)
    out = dict(n_components=len(comps), largest_side=largest, exact=largest <= max_side)
    if not out["exact"]:
        return out
    nb = int(_XMAX / _BIN) + 1
    cnt = np.zeros(nb)
    cnt[0] = 1.0  # one product eigenvalue equal to 1
    S, logrank = 0.0, 0.0
    for small, large, th in comps:
        lam = _component_spectrum(small, large, th)
        lam = lam[lam > 1e-15]
        lam = lam / lam.sum()
        S += float(-(lam * np.log2(lam)).sum())
        logrank += float(np.log2((lam > 1e-12).sum()))
        h = np.bincount(np.minimum((-np.log2(lam) / _BIN).round().astype(int), nb - 1), minlength=nb)
        last = int(np.nonzero(h)[0][-1]) + 1
        cnt = np.convolve(cnt, h[:last])[:nb]
    x = np.arange(nb) * _BIN
    mass = cnt * 2.0 ** (-x)
    mass /= mass.sum()
    cm, cc = np.cumsum(mass), np.cumsum(cnt)
    out.update(S=S, log2_rank=logrank)
    for k in keeps:
        i = int(np.searchsorted(cm, 1.0 - k))
        out[f"log2_chi_{k:g}"] = float(np.log2(max(cc[min(i, nb - 1)], 1.0)))
    return out


def _prefix_bounds(spec, order):
    """Edge-entropy bound of every prefix cut of an ordering (incremental)."""
    pos = {v: k for k, v in enumerate(order)}
    he = edge_entropy(spec)
    diff = np.zeros(spec.n + 1)
    for (i, j), e in zip(spec.edges, he):
        a, b = sorted((pos[i], pos[j]))
        diff[a + 1] += e   # edge is cut by prefixes of length a+1 .. b
        diff[b + 1] -= e
    return np.cumsum(diff)[1: spec.n]  # prefix lengths 1 .. n-1


def _recursive_order(spec, nodes, seed, depth=0):
    """Ordering by recursive Kernighan-Lin bisection (weights = edge entropies)."""
    from networkx.algorithms.community import kernighan_lin_bisection

    if len(nodes) <= 2:
        return list(nodes)
    G = _nx(spec, edge_entropy(spec)).subgraph(nodes)
    best, bw = None, np.inf
    for t in range(4):
        a, b = kernighan_lin_bisection(G, weight="w", seed=seed + 17 * depth + t)
        wcut = sum(d["w"] for u, v, d in G.edges(data=True) if (u in a) != (v in a))
        if wcut < bw:
            best, bw = (sorted(a), sorted(b)), wcut
    return (_recursive_order(spec, best[0], seed, depth + 1)
            + _recursive_order(spec, best[1], seed, depth + 1))


def _improve_order(spec, order, rng, sweeps=3):
    """Greedy adjacent transpositions that lower (max, sum) of the prefix bounds."""
    order = list(order)
    score = lambda o: (lambda b: (b.max(), b.sum()))(_prefix_bounds(spec, o))
    best = score(order)
    for _ in range(sweeps):
        changed = False
        for k in rng.permutation(spec.n - 1):
            order[k], order[k + 1] = order[k + 1], order[k]
            sc = score(order)
            if sc < best:
                best, changed = sc, True
            else:
                order[k], order[k + 1] = order[k + 1], order[k]
        if not changed:
            break
    return order


def search_ordering(spec: IQPSpec, seed=0, restarts=4):
    """Best linear ordering found for a matrix-product simulator: smallest worst
    prefix cut (edge-entropy bound) among natural, Cuthill-McKee, Fiedler and
    recursive-bisection orderings, each refined by adjacent transpositions."""
    import networkx as nx
    from networkx.utils import reverse_cuthill_mckee_ordering

    n = spec.n
    rng = np.random.default_rng(seed)
    G = _nx(spec)
    cands = [list(range(n)), list(reverse_cuthill_mckee_ordering(G))]
    L = nx.laplacian_matrix(G, nodelist=range(n)).toarray().astype(float)
    vals, vecs = np.linalg.eigh(L)
    cands.append(list(np.argsort(vecs[:, int(np.argmax(vals > 1e-9))], kind="stable")))
    for r in range(restarts):
        cands.append(_recursive_order(spec, list(range(n)), seed + 101 * r))
    cands = [_improve_order(spec, [int(v) for v in o], rng) for o in cands]
    scores = [_prefix_bounds(spec, o).max() for o in cands]
    return cands[int(np.argmin(scores))]


def mps_cost(spec: IQPSpec, seed=0, max_side=12, top=6):
    """What a matrix-product simulator pays along the best ordering found: exact
    entropy and bond dimension at the ``top`` prefix cuts with the largest edge
    bound (the maximum over those is reported), plus the bound itself."""
    order = search_ordering(spec, seed=seed)
    bounds = _prefix_bounds(spec, order)
    ks = np.argsort(-bounds)[:top]
    rows = [cut_spectrum_stats(spec, order[: int(k) + 1], max_side=max_side) for k in ks]
    out = dict(order=np.array(order), bound_max=float(bounds.max()),
               bound_mean=float(bounds.mean()), exact=all(r["exact"] for r in rows),
               largest_side=max(r["largest_side"] for r in rows))
    ex = [r for r in rows if r["exact"]]
    out["n_exact"] = len(ex)
    for key in ("S", "log2_rank", "log2_chi_0.01", "log2_chi_0.001"):
        out[key] = max((r[key] for r in ex), default=np.nan)
    return out


def tt_truncate(psi, n, order, chi):
    """Matrix-product truncation of a state vector along ``order`` with bond
    dimension ``chi`` (successive SVDs, left to right).  Returns the truncated
    state vector (same index convention, normalised) and the total discarded
    weight."""
    axes = [n - 1 - j for j in order]
    t = np.transpose(psi.reshape([2] * n), axes)
    cores, disc, r = [], 0.0, 1
    rest = t.reshape(1, -1)
    for k in range(n - 1):
        mat = rest.reshape(r * 2, -1)
        try:
            u, s, vh = np.linalg.svd(mat, full_matrices=False)
        except np.linalg.LinAlgError:  # divide-and-conquer driver can fail
            from scipy.linalg import svd as _svd

            u, s, vh = _svd(mat, full_matrices=False, lapack_driver="gesvd")
        keep = min(chi, int((s > 1e-14).sum()))
        disc += float((s[keep:] ** 2).sum())
        cores.append(u[:, :keep].reshape(r, 2, keep))
        rest = s[:keep, None] * vh[:keep]
        r = keep
    cores.append(rest.reshape(r, 2, 1))
    out = cores[0]
    for c in cores[1:]:
        out = np.tensordot(out, c, axes=(-1, 0))
    out = out.reshape([2] * n)
    out = np.transpose(out, np.argsort(axes)).reshape(-1)
    return out / np.linalg.norm(out), disc


# ---------------------------------------------------------------------------
# Boundary sweep with measurement on a square lattice -- E27
# ---------------------------------------------------------------------------
# Sampling a w x L lattice column by column: keep the state of one column
# (2^w amplitudes), couple the next column, measure the old one in the X basis
# with Born probabilities.  The entanglement of the column state along the
# column is what a sweep simulator with a matrix-product boundary state pays
# (Napp et al.).  Qubit (c, k) is column c, row k.

def lattice_spec(w, L, theta_h, theta_v, phi):
    """IQPSpec of the w x L lattice with qubit index ``c*w + k``.
    ``theta_h[c-1, k]`` couples (c-1, k)-(c, k); ``theta_v[c, k]`` couples
    (c, k)-(c, k+1); ``phi[c, k]`` is the vertex phase."""
    edges, th = [], []
    for c in range(L):
        for k in range(w - 1):
            edges.append((c * w + k, c * w + k + 1))
            th.append(theta_v[c, k])
        if c > 0:
            for k in range(w):
                edges.append(((c - 1) * w + k, c * w + k))
                th.append(theta_h[c - 1, k])
    order = np.argsort([e[0] * w * L + e[1] for e in edges])
    g = _mk([edges[i] for i in order], w * L, f"lattice_{w}x{L}")
    return from_graph(g, [th[i] for i in order], np.asarray(phi).reshape(-1))


def _column_phase(w, theta_v_c, phi_c):
    """exp(i sum phi z + i sum theta_v z z) as a tensor with axis k = row k."""
    z = [1.0 - 2.0 * np.arange(2).reshape([2 if a == k else 1 for a in range(w)]) for k in range(w)]
    ph = np.zeros([2] * w)
    for k in range(w):
        ph = ph + phi_c[k] * z[k]
        if k + 1 < w:
            ph = ph + theta_v_c[k] * z[k] * z[k + 1]
    return np.exp(1j * ph)


def _column_entropies(psi, w):
    """Entanglement entropy (bits) across every cut of the column state, and the
    squared Schmidt values at the middle cut."""
    S = np.zeros(w - 1)
    mid = None
    for k in range(1, w):
        sv = np.linalg.svd(psi.reshape(1 << k, -1), compute_uv=False) ** 2
        sv = sv[sv > 1e-15]
        sv = sv / sv.sum()
        S[k - 1] = -(sv * np.log2(sv)).sum()
        if k == w // 2:
            mid = sv
    return S, mid


def boundary_sweep(w, L, theta_h, theta_v, phi, rng=None, outcomes=None, entropy_from=0):
    """Sweep sampler for the w x L lattice.

    Returns a dict with the sampled bits ``x[c, k]``, the log-probability of the
    sample, and for every column ``c >= entropy_from`` (taken after column
    ``c+1`` is coupled and column ``c`` measured) the entropies across the cuts
    of the surviving column.  With ``outcomes`` the measurement results are
    forced (used to test against exact probabilities)."""
    psi = _column_phase(w, theta_v[0], phi[0]) / np.sqrt(float(1 << w))
    x = np.zeros((L, w), dtype=np.int8)
    logp = 0.0
    zp = np.array([1.0, -1.0])
    ent, mids = [], []
    for c in range(1, L + 1):
        last = c == L
        for k in range(w):
            t = np.moveaxis(psi, k, 0)
            if last:   # plain X measurement of the final column
                a0 = (t[0] + t[1]) / np.sqrt(2.0)
                a1 = (t[0] - t[1]) / np.sqrt(2.0)
            else:      # couple the new qubit, measure the old one; axis 0 becomes z'
                e = np.exp(1j * theta_h[c - 1, k] * zp).reshape([2] + [1] * (w - 1))
                a0 = 0.5 * (e * t[0][None] + np.conj(e) * t[1][None])
                a1 = 0.5 * (e * t[0][None] - np.conj(e) * t[1][None])
            p0 = float(np.vdot(a0, a0).real)
            p1 = float(np.vdot(a1, a1).real)
            if outcomes is not None:
                b = int(outcomes[c - 1, k])
            else:
                b = int(rng.random() * (p0 + p1) >= p0)
            pb = p1 if b else p0
            logp += np.log(pb / (p0 + p1))
            x[c - 1, k] = b
            new = (a1 if b else a0) / np.sqrt(pb)
            if last:
                psi = np.moveaxis(np.stack([new, np.zeros_like(new)]), 0, k)  # qubit k is gone
            else:
                psi = np.moveaxis(new, 0, k)
        if last:
            break
        psi = psi * _column_phase(w, theta_v[c], phi[c])
        if c >= entropy_from:
            S, mid = _column_entropies(psi, w)
            ent.append(S)
            mids.append(mid)
    return dict(x=x, logp=logp, entropies=np.array(ent), mid_spectra=mids)


# ---------------------------------------------------------------------------
# Learning cost
# ---------------------------------------------------------------------------
def visibilities(spec: IQPSpec):
    """Closed-form ``c_j = cos(2 phi_j) prod_k cos(2 theta_jk)``."""
    c = np.cos(2.0 * np.asarray(spec.phi, float))
    for (i, j), t in zip(spec.edges, spec.theta):
        f = np.cos(2.0 * t)
        c[i] *= f
        c[j] *= f
    return c


def learning_cost(c1, n, tau=0.1, delta=0.05):
    a = np.abs(c1)
    s = float((1.0 / (2.0 * a)).sum())
    return dict(c_min=float(a.min()), c_med=float(np.median(a)), sum_inv_c=float((1 / a).sum()),
                M_cert=float(2.0 * np.log(2 * n / delta) * s ** 2 / tau ** 2))


def learn_and_score(c, q, n, M, rng):
    """Draw ``M`` strings from ``p_q``, learn the occupations in closed form and
    return the exact TV between the learned model and the target."""
    f = thermal_factor(q, n)
    p = project(from_spectrum(c * f))
    counts = rng.multinomial(int(M), p)
    mhat = spectrum(counts / float(M))
    idx = [1 << j for j in range(n)]
    qh = np.clip(0.5 * (1.0 - mhat[idx] / c[idx]), 0.0, 0.5)
    ph = project(from_spectrum(c * thermal_factor(qh, n)))
    return tv(p, ph), float(np.abs(qh - q).max())


# ---------------------------------------------------------------------------
# Graph families
# ---------------------------------------------------------------------------
_COMPACT = {8: (3, 3), 10: (3, 4), 12: (3, 4), 14: (4, 4), 16: (4, 4), 18: (4, 5),
            20: (4, 5), 22: (4, 6), 24: (4, 6), 30: (5, 6), 40: (5, 8), 60: (6, 10),
            100: (10, 10)}
_HOLES = {8: (3, 4), 10: (3, 4), 12: (4, 4), 14: (4, 4), 16: (4, 5), 18: (4, 5),
          20: (5, 5), 22: (5, 5), 24: (5, 6)}


def _remove(g: Graph, drop, name):
    keep = [v for v in range(g.n) if v not in set(drop)]
    remap = {v: i for i, v in enumerate(keep)}
    edges = [(remap[a], remap[b]) for a, b in g.edges if a in remap and b in remap]
    coords = tuple(g.coords[v] for v in keep)
    return _mk(edges, len(keep), name, coords)


def compact_square(n: int) -> Graph:
    """Most compact square-lattice patch with ``n`` qubits: a rectangle with up
    to two opposite corners removed (no ladders of width two)."""
    w, L = _COMPACT[n]
    g = square(w, L)
    corners = [g.n - 1, 0]
    return _remove(g, corners[: g.n - n], f"compact_square_{n}") if g.n > n else g


def square_with_holes(n: int, rng) -> Graph:
    """Square patch with random sites removed, kept connected."""
    import networkx as nx

    w, L = _HOLES[n]
    g = square(w, L)
    G = _nx(g)
    drop = []
    while G.number_of_nodes() > n:
        v = int(rng.choice(list(G.nodes)))
        H = G.copy()
        H.remove_node(v)
        if nx.is_connected(H):
            G = H
            drop.append(v)
    return _remove(g, drop, f"holes_{n}")


def heavy_hex_patch(n: int, root: int = 13) -> Graph:
    """Connected ``n``-qubit patch of the 27-qubit heavy-hex map: the first ``n``
    qubits in breadth-first order from ``root``.  (``graphs.heavy_hex_sub`` takes
    the first ``n`` labels, which is not connected for every ``n``.)"""
    import networkx as nx
    from .graphs import heavy_hex, induced_subgraph

    g = heavy_hex()
    order = [root] + [v for _, v in nx.bfs_edges(_nx(g), root)]
    h = induced_subgraph(g, sorted(order[:n]))
    return _mk(h.edges, n, f"heavy_hex_patch_{n}")


def with_chords(g: Graph, k: int, rng, min_dist=2) -> Graph:
    """Add ``k`` random edges between qubits at graph distance >= ``min_dist``+1
    ... i.e. not already neighbours and at least ``min_dist`` apart."""
    import networkx as nx

    G = _nx(g)
    dist = dict(nx.all_pairs_shortest_path_length(G))
    cand = [(i, j) for i in range(g.n) for j in range(i + 1, g.n) if dist[i][j] >= min_dist]
    pick = rng.choice(len(cand), size=min(k, len(cand)), replace=False)
    edges = list(g.edges) + [cand[int(t)] for t in pick]
    return _mk(edges, g.n, f"{g.name}_chords{k}", g.coords)


def random_regular(n: int, d: int, rng) -> Graph:
    import networkx as nx

    while True:
        G = nx.random_regular_graph(d, n, seed=int(rng.integers(2 ** 31)))
        if nx.is_connected(G):
            return _mk(list(G.edges), n, f"regular_d{d}_n{n}")


def erdos_renyi(n: int, p: float, rng, cap=None) -> Graph:
    """G(n, p); with ``cap`` an edge is dropped if it would raise a degree above it."""
    deg = [0] * n
    edges = []
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for k in rng.permutation(len(pairs)):
        i, j = pairs[int(k)]
        if rng.random() < p and (cap is None or (deg[i] < cap and deg[j] < cap)):
            edges.append((i, j))
            deg[i] += 1
            deg[j] += 1
    return _mk(edges, n, f"er_n{n}")


# ---------------------------------------------------------------------------
# Angles
# ---------------------------------------------------------------------------
def disordered_spec(g: Graph, target, rng, delta=0.3, uniform=False, name=None):
    """Angles with median visibility ``target``.

    ``theta_e = s_e theta0 (1 + delta u_e)`` with ``u_e`` uniform in [-1, 1] and
    random signs ``s_e``; ``phi_j`` uniform in [pi/16, 3pi/16] with a random
    sign.  ``theta0`` is found by bisection on ``(0, pi/4/(1+delta))``, where
    the median visibility decreases monotonically.  With ``uniform`` all edges
    share ``theta0`` and ``phi_j = pi/8``.  Returns ``(spec, theta0, reached)``;
    ``reached`` is False if the target lies below the range (theta0 is then the
    upper end)."""
    ne = len(g.edges)
    if uniform:
        a = np.ones(ne)
        se = np.ones(ne)
        phi = np.full(g.n, np.pi / 8)
    else:
        a = 1.0 + delta * rng.uniform(-1, 1, ne)
        se = rng.choice([-1.0, 1.0], ne)
        phi = rng.uniform(np.pi / 16, 3 * np.pi / 16, g.n) * rng.choice([-1.0, 1.0], g.n)

    def med(t0):
        return float(np.median(np.abs(visibilities(from_graph(g, t0 * a, phi)))))

    lo, hi = 0.0, np.pi / 4 / (a.max())
    reached = med(hi) <= target
    if reached:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if med(mid) > target:
                lo = mid
            else:
                hi = mid
    t0 = hi
    return from_graph(g, se * t0 * a, phi, name=name or g.name), float(t0), bool(reached)


def sparse_family_spec(n, gamma, rng, cap=None):
    """The paper's sparse family: G(n, gamma ln n / n), edge angles +-pi/8,
    vertex phases uniform on the odd multiples of pi/8."""
    g = erdos_renyi(n, gamma * np.log(n) / n, rng, cap=cap)
    theta = rng.choice([-1.0, 1.0], len(g.edges)) * np.pi / 8
    phi = rng.choice([1.0, 3.0, 5.0, 7.0], n) * np.pi / 8
    return from_graph(g, theta, phi, name=f"Fsp_g{gamma}_n{n}")


# ---------------------------------------------------------------------------
# Full analysis of one instance
# ---------------------------------------------------------------------------
Q_UNIFORM = (0.0, 0.02, 0.05, 0.10)
THRESHOLDS = (0.1, 0.2)


def analyse(spec: IQPSpec, rng, maxent_max_n=16, learn_M=(1e5, 1e6), entangle=True):
    """All observables for one circuit.  Returns a flat dict of
    scalars and small arrays (no array of length ``2**n``)."""
    n = spec.n
    w = popcount(n)
    p0 = base_distribution(spec)
    c = spectrum(p0)
    idx1 = [1 << j for j in range(n)]
    out = dict(n=n, n_edges=len(spec.edges))

    c1 = c[idx1]
    out["c_formula_err"] = float(np.abs(c1 - visibilities(spec)).max())
    out.update(learning_cost(c1, n))
    out.update(graph_cost(spec))
    if entangle:
        out.update(entanglement(spec))

    q_het = rng.uniform(0.02, 0.10, n)
    out["q_het"] = q_het
    cases = [(f"q{qq:g}", np.full(n, qq)) for qq in Q_UNIFORM] + [("qhet", q_het)]
    for tag, q in cases:
        m = c * thermal_factor(q, n)
        p = project(from_spectrum(m))
        st = spectrum_stats(m, w, n)
        for k, v in st.items():
            if k == "hist_edges":
                out[k] = v
            else:
                out[f"{tag}/{k}"] = v
        # low degree
        ld = lowdegree_curve(m, w, n, p)
        out[f"{tag}/tv_degree"] = ld
        # sparse
        sp = SparseTruncation(m, p)
        cur = sp.curve()
        out[f"{tag}/tv_topK"] = cur
        for thr in THRESHOLDS:
            out[f"{tag}/lstar_{thr:g}"] = first_below(ld, thr)
            out[f"{tag}/Kstar_{thr:g}"] = sp.kstar(cur, thr)
        # opponents with a fixed budget: TV and rejection sample number
        opp = {}
        opp["uniform"] = np.full(1 << n, 1.0 / (1 << n))
        m1 = m[idx1]
        opp["indep"] = project(from_spectrum(_product_spectrum(m1, n)))
        for ell in (2, 4):
            opp[f"deg{ell}"] = project(from_spectrum(np.where(w <= ell, m, 0.0)))
        for e in (2, 3):
            opp[f"topn{e}"] = sp.dist(min(n ** e, 1 << n))
        if n <= maxent_max_n and tag in ("q0", "q0.05"):
            from .baselines import pairwise_maxent

            m2 = np.ones((n, n))
            for i in range(n):
                for j in range(i + 1, n):
                    m2[i, j] = m2[j, i] = m[(1 << i) | (1 << j)]
            opp["maxent2"] = pairwise_maxent(m1, m2, n, maxiter=300)
        for name, s in opp.items():
            out[f"{tag}/tv_{name}"] = tv(p, s)
            out[f"{tag}/Mrej_{name}"] = rejection_samples(p, s, n)
        if tag == "qhet":
            for M in learn_M:
                t, dq = learn_and_score(c, q, n, M, rng)
                out[f"learn_tv_M{int(M)}"] = t
                out[f"learn_dq_M{int(M)}"] = dq
    return out


def _product_spectrum(m1, n):
    """Spectrum of the independent-bit model with single-qubit moments ``m1``."""
    f = np.ones(1 << n)
    for j in range(n):
        f[1 << j: 1 << (j + 1)] = f[: 1 << j] * m1[j]
    return f
