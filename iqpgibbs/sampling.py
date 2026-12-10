"""Samplers and the deployment map.

The generative process is ``y ~ Bernoulli(q)``, ``z ~ p_0``, ``x = z XOR y``
(the post-processed form, valid because ``[U, X_i] = 0``).  :class:`ExactSampler`
materialises ``p_0`` exactly (``n <= 26`` guard) and can draw either base samples
``z`` or deployed samples ``x`` for a given ``q``.

Samples are stored compactly as an integer array (each entry a string in
``[0, 2**n)``); :func:`unpack_signs` returns the ``+-1`` matrix used for moments.
"""

from __future__ import annotations

import numpy as np

from . import exact
from .circuit import IQPSpec


def unpack_bits(samples, n) -> np.ndarray:
    """Integer samples -> ``uint8`` array ``[M, n]`` with bit ``j`` of qubit ``j``."""
    s = np.asarray(samples, dtype=np.int64)
    return ((s[:, None] >> np.arange(n)) & 1).astype(np.uint8)


def unpack_signs(samples, n) -> np.ndarray:
    """Integer samples -> ``[M, n]`` array of ``(-1)^{x_j}`` in ``{+1, -1}``."""
    s = np.asarray(samples, dtype=np.int64)
    return 1 - 2 * ((s[:, None] >> np.arange(n)) & 1)


def pack_bits(bits) -> np.ndarray:
    """``[M, n]`` 0/1 array -> integer samples."""
    bits = np.asarray(bits, dtype=np.int64)
    n = bits.shape[1]
    return (bits * (1 << np.arange(n))).sum(axis=1)


def bernoulli_flips(q, M, rng) -> np.ndarray:
    """Draw ``M`` input strings ``y`` with ``y_i ~ Bernoulli(q_i)``; returns
    integer samples of length ``M``."""
    q = np.asarray(q, dtype=float)
    n = len(q)
    bits = (rng.random((M, n)) < q).astype(np.int64)
    return pack_bits(bits)


def deploy(z, y) -> np.ndarray:
    """Post-processed deployment ``x = z XOR y`` (integer samples)."""
    return np.asarray(z, dtype=np.int64) ^ np.asarray(y, dtype=np.int64)


def markov_latent_distribution(q, stay, n=None) -> np.ndarray:
    """Full ``2**n`` pmf of a *correlated* latent string ``y`` (a non-product,
    misspecified source for E2).

    ``y`` is a Markov chain along the qubit index with
    ``P(y_i=1 | y_{i-1}=1) = q_i + stay (1 - q_i)`` and
    ``P(y_i=1 | y_{i-1}=0) = q_i (1 - stay)``.  For uniform ``q`` the single-bit
    marginals stay exactly ``q`` (so singleton inversion still looks correct)
    while neighbours are correlated for ``stay > 0`` -- which the singles-vs-pairs
    diagnostic detects.
    """
    q = np.asarray(q, float)
    n = n or len(q)
    P = np.array([1.0 - q[0], q[0]])
    for i in range(1, n):
        idx = np.arange(1 << i)
        prev = (idx >> (i - 1)) & 1
        p1 = np.where(prev == 1, q[i] + stay * (1 - q[i]), q[i] * (1 - stay))
        P = np.concatenate([P * (1 - p1), P * p1])
    return P


class ExactSampler:
    """Exact sampler for a fixed :class:`IQPSpec` (``n <= 26``)."""

    def __init__(self, spec: IQPSpec):
        self.spec = spec
        self.n = spec.n
        self.P0 = exact.p0(spec.edges, spec.theta, spec.phi, n=spec.n)

    def base_distribution(self) -> np.ndarray:
        return self.P0

    def distribution(self, q) -> np.ndarray:
        """Full deployed distribution ``p_q = p_0 *_xor B_q``."""
        pq = exact.xor_convolve(self.P0, exact.bernoulli(q))
        return np.maximum(pq, 0) / max(pq.sum(), 1e-300)

    def sample_base(self, M, rng) -> np.ndarray:
        """Draw ``M`` base strings ``z ~ p_0``."""
        return rng.choice(len(self.P0), size=M, p=self.P0)

    def sample(self, q, M, rng, prepared=False) -> np.ndarray:
        """Draw ``M`` deployed strings ``x ~ p_q``.

        ``prepared=False`` (default) uses the post-processed form ``x = z XOR y``;
        ``prepared=True`` samples directly from the full ``p_q`` (the two are
        equal in distribution, a direct test of ``[U, X] = 0``)."""
        if prepared:
            pq = self.distribution(q)
            return rng.choice(len(pq), size=M, p=pq)
        z = self.sample_base(M, rng)
        y = bernoulli_flips(q, M, rng)
        return deploy(z, y)
