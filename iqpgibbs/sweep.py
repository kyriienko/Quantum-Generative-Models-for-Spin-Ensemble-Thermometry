"""Site-by-site sweep on wide square lattices.

For a ``w`` x ``L`` open square lattice (``graphs.square(w, L)``, qubit
``s = r*w + c``) this module gives

* exact samples of the base distribution ``p_0`` with a state of ``2^(w+1)``
  amplitudes per sample (:meth:`SquareSweep.sample_base`), and
* exact ``log p_q(x)`` with a two-replica state of ``4^(w+1)`` entries per
  string (:meth:`SquareSweep.log_prob`).

Both sweep the sites in row-major order and keep only the last ``w`` sites (the
frontier).  Site ``s`` is added with its vertex phase and its couplings to the
left and upper neighbours; the upper neighbour then has no pending coupling and
is measured (sampler) or contracted with its observed bit (likelihood).

Deployed samples follow from ``x = z XOR y`` with ``y ~ Bernoulli(q)``, because
the circuit commutes with bit flips.  Strings are ``uint8`` arrays ``[M, n]``
(column ``j`` = qubit ``j``), so ``n`` is not limited to 63.

Compared with :mod:`iqpgibbs.transfer` (row transfer, ``4^w`` state, whole-row
sampling tables) the cost per string drops from ``2^w 4^w`` to ``n 2^(w+1)``
for sampling.  Instances handled here are classically easy by construction: a
validation regime, never a hardness claim.
"""

from __future__ import annotations

import numpy as np

from .circuit import IQPSpec


class SquareSweep:
    def __init__(self, spec: IQPSpec, w: int, L: int):
        if spec.n != w * L:
            raise ValueError("spec.n must equal w*L")
        self.spec, self.w, self.L, self.n = spec, w, L, w * L
        th = {}
        for (a, b), t in zip(spec.edges, spec.theta):
            th[(a, b)] = th[(b, a)] = t
        n = self.n
        self.phi = np.asarray(spec.phi, float)
        self.th_left = np.array([th.get((s, s - 1), 0.0) if s % w else 0.0 for s in range(n)])
        self.th_up = np.array([th.get((s, s - w), 0.0) if s >= w else 0.0 for s in range(n)])
        known = {(s, s - 1) for s in range(n) if s % w} | {(s, s - w) for s in range(w, n)}
        for a, b in spec.edges:
            if (max(a, b), min(a, b)) not in known:
                raise ValueError("edge (%d, %d) is not a square-lattice edge" % (a, b))

    # ------------------------------------------------------------------
    # base distribution: exact sampling
    # ------------------------------------------------------------------
    def sample_base(self, M, rng, batch=None):
        """``M`` exact samples ``z ~ p_0`` as a ``uint8`` array ``[M, n]``."""
        w, n = self.w, self.n
        if batch is None:
            batch = max(1, min(M, (1 << 24) >> (w + 1)))
        out = np.empty((M, n), dtype=np.uint8)
        sgn = np.array([1.0, -1.0])
        for lo in range(0, M, batch):
            B = min(batch, M - lo)
            vec = np.ones((B, 1), dtype=complex)
            for s in range(n):
                k = vec.shape[1].bit_length() - 1          # frontier size before adding s
                new = np.exp(1j * self.phi[s] * sgn)        # [2]
                vec = vec[:, :, None] * new[None, None, :]  # new bit is the lowest bit
                if s % w:                                   # left neighbour: lowest old bit
                    C = np.exp(1j * self.th_left[s] * np.outer(sgn, sgn))
                    vec = vec.reshape(B, -1, 2, 2) * C[None, None]
                if s >= w:                                  # upper neighbour: highest old bit
                    C = np.exp(1j * self.th_up[s] * np.outer(sgn, sgn))
                    vec = vec.reshape(B, 2, -1, 2) * C[None, :, None, :]
                vec = vec.reshape(B, 1 << (k + 1))
                if s >= w:
                    vec, out[lo:lo + B, s - w] = self._measure_oldest(vec, rng)
            for s in range(max(n - w, 0), n):               # the last row
                vec, out[lo:lo + B, s] = self._measure_oldest(vec, rng)
        return out

    @staticmethod
    def _measure_oldest(vec, rng):
        """Measure the highest frontier bit in the X basis; returns (state, outcome)."""
        B = vec.shape[0]
        a = vec.reshape(B, 2, -1)
        plus, minus = a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]
        p0 = np.einsum("bk,bk->b", plus, plus.conj()).real
        p1 = np.einsum("bk,bk->b", minus, minus.conj()).real
        x = rng.random(B) < p1 / (p0 + p1)
        new = np.where(x[:, None], minus, plus)
        new /= np.sqrt(np.where(x, p1, p0))[:, None]
        return new, x.astype(np.uint8)

    def sample(self, q, M, rng, batch=None):
        """``M`` exact samples ``x ~ p_q`` (``uint8`` array ``[M, n]``)."""
        z = self.sample_base(M, rng, batch)
        y = rng.random((M, self.n)) < np.asarray(q, float)[None, :]
        return z ^ y.astype(np.uint8)

    # ------------------------------------------------------------------
    # exact likelihood (two replicas)
    # ------------------------------------------------------------------
    def log_prob(self, xbits, q, batch=None):
        """Exact ``log p_q(x)`` for strings ``xbits`` (``[K, n]`` array of 0/1)."""
        w, n = self.w, self.n
        xbits = np.atleast_2d(np.asarray(xbits)).astype(np.int64)
        rho = 1.0 - 2.0 * np.asarray(q, float)
        K = xbits.shape[0]
        if batch is None:
            batch = max(1, min(K, (1 << 24) >> (2 * (w + 1))))
        p = np.arange(4)
        sz, szp = 1.0 - 2.0 * (p & 1), 1.0 - 2.0 * (p >> 1)
        d = (p & 1) ^ (p >> 1)
        pair = np.outer(sz, sz) - np.outer(szp, szp)        # [4, 4]
        out = np.empty(K)
        for lo in range(0, K, batch):
            xb = xbits[lo:lo + batch]
            B = xb.shape[0]
            vec = np.ones((B, 1), dtype=complex)
            logs = np.zeros(B)
            for s in range(n):
                k = (vec.shape[1].bit_length() - 1) // 2
                new = 0.25 * np.exp(1j * self.phi[s] * (sz - szp))
                vec = vec[:, :, None] * new[None, None, :]
                if s % w:
                    vec = vec.reshape(B, -1, 4, 4) * np.exp(1j * self.th_left[s] * pair)[None, None]
                if s >= w:
                    vec = vec.reshape(B, 4, -1, 4) * np.exp(1j * self.th_up[s] * pair)[None, :, None, :]
                vec = vec.reshape(B, 4 ** (k + 1))
                if s >= w:
                    vec, logs = self._observe_oldest(vec, logs, xb[:, s - w], rho[s - w], d)
            for s in range(max(n - w, 0), n):
                vec, logs = self._observe_oldest(vec, logs, xb[:, s], rho[s], d)
            out[lo:lo + B] = logs + np.log(np.clip(vec[:, 0].real, 1e-300, None))
        return out

    @staticmethod
    def _observe_oldest(vec, logs, x, rho_j, d):
        """Contract the highest frontier pair with its observed bit ``x``."""
        B = vec.shape[0]
        wgt = (1.0 - 2.0 * (x[:, None] * d[None, :])) * (rho_j ** d)[None, :]   # [B, 4]
        vec = np.einsum("bpk,bp->bk", vec.reshape(B, 4, -1), wgt)
        scale = np.abs(vec).max(axis=1)
        scale[scale <= 0] = 1.0
        return vec / scale[:, None], logs + np.log(scale)


def pack(bits):
    """``[M, n]`` bit array -> integer strings (bit ``j`` = qubit ``j``); ``n <= 62``."""
    bits = np.asarray(bits, dtype=np.int64)
    return (bits << np.arange(bits.shape[1])[None, :]).sum(axis=1)


def collision_log(spec: IQPSpec, w: int, L: int) -> float:
    """Exact ``ln Z_0`` with ``Z_0 = 2^n sum_x p_0(x)^2`` on a ``w`` x ``L`` square lattice.

    ``sum_x p_0(x)^2`` is a sum over four copies of the phase string with the constraint
    ``z1 XOR z2 XOR z3 XOR z4 = 0``, so three free copies per site remain (8 states).
    The sites are swept as in :class:`SquareSweep` with a state of ``8^(w+1)`` entries.
    """
    S = SquareSweep(spec, w, L)
    n = S.n
    a = np.arange(8)
    s1, s2, s3 = 1.0 - 2.0 * (a & 1), 1.0 - 2.0 * ((a >> 1) & 1), 1.0 - 2.0 * ((a >> 2) & 1)
    s4 = s1 * s2 * s3
    vert = s1 - s2 + s3 - s4
    pair = np.outer(s1, s1) - np.outer(s2, s2) + np.outer(s3, s3) - np.outer(s4, s4)
    vec, logs = np.ones(1, dtype=complex), 0.0
    for s in range(n):
        vec = (vec[:, None] * (0.25 * np.exp(1j * S.phi[s] * vert))[None, :])
        if s % w:
            vec = vec.reshape(-1, 8, 8) * np.exp(1j * S.th_left[s] * pair)[None]
        if s >= w:
            vec = vec.reshape(8, -1, 8) * np.exp(1j * S.th_up[s] * pair)[:, None, :]
            vec = vec.reshape(8, -1).sum(axis=0)
        vec = vec.reshape(-1)
        scale = np.abs(vec).max()
        vec, logs = vec / scale, logs + np.log(scale)
    return float(logs + np.log(vec.sum().real))
