"""Two-replica transfer matrix for strips.

A strip is a ``w`` x ``L`` open square lattice built by ``graphs.square(w, L)``
(qubit ``v = r*w + c``; transfer runs along the length ``r = 0..L-1``, each layer
holding the ``w`` sites of a row).  The deployed distribution is written as a
two-replica sum

    p_q(x) = 2^{-2n} sum_{z,z'} e^{i(Phi(z)-Phi(z'))}
                 * prod_j [ (-1)^{x_j (z_j xor z'_j)} rho_j^{[z_j != z'_j]} ]   (observed j)
                 * prod_j [ z_j == z'_j ]                                        (summed j)

with an extra factor 2 per summed site.  Interactions are nearest-layer, so the
column (layer) state has ``4^w`` entries and the inter-layer coupling factorises
row by row -> each transfer step costs ``O(w 4^w)`` (no ``4^{2w}`` matrix).

Internal state encoding: ``t = sum_c (z_c + 2 z'_c) 4^c`` (one base-4 digit per
row ``c``), so the state tensor reshapes to ``(4,)*w`` with axis ``c`` = row ``c``.

Provides exact ``log p_q(x)``, exact marginals of any site set / block, and exact
forward-filter backward-sample sampling.  Validated against :mod:`iqpgibbs.exact`
for ``n <= 20``.  Strips are classically easy by construction -- a validation
regime, never a hardness claim.
"""

from __future__ import annotations

import numpy as np

from .circuit import IQPSpec
from .graphs import square


class StripTransfer:
    def __init__(self, spec: IQPSpec, w: int, L: int):
        if spec.n != w * L:
            raise ValueError("spec.n must equal w*L")
        self.spec = spec
        self.w = w
        self.L = L
        self.n = w * L
        self.dim = 4 ** w
        self._build()

    # -- qubit indexing --------------------------------------------------
    def qubit(self, r, c):
        return r * self.w + c

    # -- precompute angle lookups and per-layer tensors ------------------
    def _build(self):
        w, L = self.w, self.L
        spec = self.spec
        # angle lookups
        theta = {}
        for (a, b), t in zip(spec.edges, spec.theta):
            theta[(a, b)] = t
            theta[(b, a)] = t
        self.phi = np.array(spec.phi).reshape(L, w)

        # per-row (c) and per-layer intra edge angles theta_intra[r][c] = edge (r,c)-(r,c+1)
        self.theta_intra = np.zeros((L, w))  # last column unused
        self.theta_inter = np.zeros((L, w))  # theta_inter[r][c] = edge (r,c)-(r+1,c)
        for r in range(L):
            for c in range(w):
                if c + 1 < w:
                    self.theta_intra[r, c] = theta.get((self.qubit(r, c), self.qubit(r, c + 1)), 0.0)
                if r + 1 < L:
                    self.theta_inter[r, c] = theta.get((self.qubit(r, c), self.qubit(r + 1, c)), 0.0)

        # digit (pair) per row for every state t
        t = np.arange(self.dim)
        self.pair = np.stack([(t // (4 ** c)) % 4 for c in range(w)], axis=1)  # [dim, w]
        self.zc = (self.pair & 1)          # z bits  [dim, w]
        self.zpc = (self.pair >> 1) & 1    # z' bits [dim, w]
        self.d = self.zc ^ self.zpc        # disagreement [dim, w]
        self.sz = 1 - 2 * self.zc          # (-1)^z  [dim, w]
        self.szp = 1 - 2 * self.zpc

        # per-layer node_base = exp(i(Phi_intra(z) - Phi_intra(z')))
        self.node_base = np.empty((L, self.dim), dtype=complex)
        for r in range(L):
            Pz = np.zeros(self.dim)
            Pzp = np.zeros(self.dim)
            for c in range(w):
                Pz += self.phi[r, c] * self.sz[:, c]
                Pzp += self.phi[r, c] * self.szp[:, c]
                if c + 1 < w:
                    th = self.theta_intra[r, c]
                    Pz += th * self.sz[:, c] * self.sz[:, c + 1]
                    Pzp += th * self.szp[:, c] * self.szp[:, c + 1]
            self.node_base[r] = np.exp(1j * (Pz - Pzp))

        # inter-layer per-row 4x4 matrices M[r][c][a,b], a=incoming pair, b=outgoing pair
        # factor = exp(i theta[(1-2 z_a)(1-2 z_b) - (1-2 z'_a)(1-2 z'_b)])
        self.inter_mats = np.empty((L, w, 4, 4), dtype=complex)
        sgn_z = np.array([1 - 2 * (p & 1) for p in range(4)])
        sgn_zp = np.array([1 - 2 * ((p >> 1) & 1) for p in range(4)])
        for r in range(L - 1):
            for c in range(w):
                th = self.theta_inter[r, c]
                M = np.empty((4, 4), dtype=complex)
                for a in range(4):
                    for b in range(4):
                        ph = th * (sgn_z[a] * sgn_z[b] - sgn_zp[a] * sgn_zp[b])
                        M[a, b] = np.exp(1j * ph)
                self.inter_mats[r, c] = M

    # -- node vectors for a layer ---------------------------------------
    def _node_observed(self, r, xrow, rho_row):
        """Node vector with every site in layer r observed at xrow, flips rho_row."""
        v = self.node_base[r].copy()
        for c in range(self.w):
            dc = self.d[:, c]
            v = v * ((1 - 2 * (xrow[c] * dc)) * (rho_row[c] ** dc))
        return v

    def _node_observed_batch(self, r, xrows, rho_row):
        """Batched node: xrows is [K, w] (0/1); returns [K, dim]."""
        K = xrows.shape[0]
        v = np.broadcast_to(self.node_base[r], (K, self.dim)).copy()
        for c in range(self.w):
            dc = self.d[:, c][None, :]           # [1, dim]
            xc = xrows[:, c][:, None]            # [K, 1]
            v = v * ((1 - 2 * (xc * dc)) * (rho_row[c] ** dc))
        return v

    def _node_summed(self, r):
        """Node with all sites summed out (forces z=z' per site)."""
        v = self.node_base[r].copy()
        forced = np.all(self.d == 0, axis=1)
        return v * forced

    def _node_obs_table(self, r, rho_row):
        """Table [2^w, dim]: node for every candidate observed row value."""
        w = self.w
        tab = np.empty((1 << w, self.dim), dtype=complex)
        xrows = ((np.arange(1 << w)[:, None] >> np.arange(w)) & 1)
        for v in range(1 << w):
            tab[v] = self._node_observed(r, xrows[v], rho_row)
        return tab

    # -- inter-layer transfer (row-by-row, O(w 4^w)) --------------------
    def _apply_inter(self, vec, r, backward=False):
        """vec: [..., dim].  Forward: out[t'] = sum_t vec[t] H_r[t,t'].
        Backward: out[t] = sum_t' H_r[t,t'] vec[t']."""
        w = self.w
        batch = vec.shape[:-1]
        arr = vec.reshape(batch + (4,) * w)
        nb = len(batch)
        for c in range(w):
            # state t = sum_c pair_c 4^c ; in C-order (4,)*w, row c is axis (w-1-c)
            ax = nb + (w - 1 - c)
            M = self.inter_mats[r, c]
            cidx = 0 if not backward else 1
            arr = np.tensordot(arr, M, axes=([ax], [cidx]))  # contracted axis -> end
            arr = np.moveaxis(arr, -1, ax)
        return arr.reshape(batch + (self.dim,))

    # -- public: exact log-likelihood -----------------------------------
    def log_prob(self, x, q):
        """Exact ``log p_q(x)`` for a full string ``x`` (int) or array of ints."""
        probs = self.prob(x, q)
        return np.log(np.clip(probs, 1e-300, None))

    def prob(self, x, q, batch=200000):
        """Exact ``p_q(x)`` for one or many strings (vectorised over the batch)."""
        xs = np.atleast_1d(np.asarray(x, dtype=np.int64))
        rho = (1 - 2 * np.asarray(q, float)).reshape(self.L, self.w)
        out = np.empty(len(xs), float)
        for lo in range(0, len(xs), batch):
            chunk = xs[lo:lo + batch]
            xbits = ((chunk[:, None] >> np.arange(self.n)) & 1).reshape(-1, self.L, self.w)
            vec = self._node_observed_batch(0, xbits[:, 0, :], rho[0])
            for r in range(1, self.L):
                vec = self._apply_inter(vec, r - 1, backward=False)
                vec = vec * self._node_observed_batch(r, xbits[:, r, :], rho[r])
            out[lo:lo + batch] = (vec.sum(axis=1) * (2.0 ** (-2 * self.n))).real
        return out

    # -- public: marginal of a block ------------------------------------
    def marginal_block(self, sites, q):
        """Exact marginal distribution over ``sites`` (list of qubit ids): dict
        mapping the block value (bits ordered as in ``sites``) to probability."""
        sites = list(sites)
        k = len(sites)
        rho = (1 - 2 * np.asarray(q, float)).reshape(self.L, self.w)
        # which (r,c) are observed, and their position in the block value
        site_rc = {(v // self.w, v % self.w): i for i, v in enumerate(sites)}
        dist = {}
        for val in range(1 << k):
            bits = (val >> np.arange(k)) & 1
            # build per-layer observed flags/values
            vec = None
            for r in range(self.L):
                nb = self.node_base[r].copy()
                for c in range(self.w):
                    dc = self.d[:, c]
                    if (r, c) in site_rc:
                        xc = bits[site_rc[(r, c)]]
                        nb = nb * ((1 - 2 * (xc * dc)) * (rho[r, c] ** dc))
                    else:
                        nb = nb * (dc == 0)  # summed
                if vec is None:
                    vec = nb
                else:
                    vec = self._apply_inter(vec, r - 1, backward=False) * nb
            n_summed = self.n - k
            p = vec.sum() * (2.0 ** (-2 * self.n)) * (2.0 ** n_summed)
            dist[val] = float(p.real)
        return dist

    # -- public: forward-filter backward-sample --------------------------
    def sample(self, q, M, rng):
        """Draw ``M`` exact samples from ``p_q`` (integer strings)."""
        w, L = self.w, self.L
        rho = (1 - 2 * np.asarray(q, float)).reshape(L, w)
        # backward messages beta_r (all future summed)
        node_sum = [self._node_summed(r) for r in range(L)]
        beta = [None] * L
        beta[L - 1] = np.ones(self.dim, dtype=complex)
        for r in range(L - 2, -1, -1):
            g = node_sum[r + 1] * beta[r + 1]
            beta[r] = self._apply_inter(g, r, backward=True)
        obs_tab = [self._node_obs_table(r, rho[r]) for r in range(L)]

        xrows_out = np.zeros((M, L), dtype=np.int64)
        # layer 0
        alpha = np.ones((M, self.dim), dtype=complex)  # placeholder before layer 0
        # handle layer 0 specially: Ahat = alpha "entering" = uniform ones? No:
        # p(x_0) = sum_t node_0^{x0}[t] beta_0[t]
        nb0 = obs_tab[0] * beta[0][None, :]          # [2^w, dim]
        w0 = np.real(nb0.sum(axis=1))                # [2^w]
        w0 = np.clip(w0, 0, None)
        v0 = _sample_rows(np.broadcast_to(w0, (M, 1 << w)), rng)
        xrows_out[:, 0] = v0
        alpha = obs_tab[0][v0]                        # [M, dim]
        for r in range(1, L):
            Ahat = self._apply_inter(alpha, r - 1, backward=False)  # [M, dim]
            nb = obs_tab[r] * beta[r][None, :]         # [2^w, dim]
            weights = np.real(Ahat @ nb.T)             # [M, 2^w]
            weights = np.clip(weights, 0, None)
            vr = _sample_rows(weights, rng)
            xrows_out[:, r] = vr
            alpha = obs_tab[r][vr] * Ahat              # [M, dim]
        # assemble integer strings
        x = np.zeros(M, dtype=np.int64)
        for r in range(L):
            x |= xrows_out[:, r] << (r * w)
        return x


def _sample_rows(weights, rng):
    """Sample one column index per row of ``weights`` (>=0), proportional."""
    w = np.asarray(weights, float)
    s = w.sum(axis=1, keepdims=True)
    s[s <= 0] = 1.0
    p = w / s
    c = np.cumsum(p, axis=1)
    u = rng.random((w.shape[0], 1))
    idx = (u > c).sum(axis=1).astype(np.int64)
    return np.clip(idx, 0, w.shape[1] - 1)
