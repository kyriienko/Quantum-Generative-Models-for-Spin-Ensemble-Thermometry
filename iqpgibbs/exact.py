"""Exact (brute-force, state-vector) Walsh tools, limited to ``n <= 26``.

This module holds two things:

* The *generalised* exact tools used by the moment gate (:func:`p0`,
  :func:`xor_convolve`, :func:`moments_from_P`, :func:`walsh_moment`,
  :func:`tv`, :func:`chi2`, :func:`fourier_profile`).
* A faithful port of the legacy ``experiments.py`` functions
  (:func:`fwht`, :func:`prior`, :func:`kernel`, :func:`convolve`,
  :func:`direct_mixture`, :func:`moments`, :func:`coefficients`,
  :func:`ancilla_channel`) kept byte-for-byte equivalent so the published
  Petersen regression (seed 77, RMSE 0.00298, 9/9 edges) reproduces exactly.

Conventions follow :mod:`iqpgibbs.conventions`: bit ``j`` is qubit ``j`` and the
FWHT index is the Walsh subset mask.
"""

from __future__ import annotations

import numpy as np

MAX_EXACT_QUBITS = 26  # explicit guard for state-vector sized objects


class ExactSizeError(ValueError):
    """Raised when an exact object would exceed :data:`MAX_EXACT_QUBITS`."""


def _guard(N: int) -> None:
    if N > MAX_EXACT_QUBITS:
        raise ExactSizeError(
            f"exact object needs 2**{N} entries; guard is n<={MAX_EXACT_QUBITS}"
        )


# ===========================================================================
# Legacy ports (keep identical numerics to drafts/.../experiments.py)
# ===========================================================================
def fwht(v):
    """Fast Walsh-Hadamard transform (unnormalised). Involution up to 2**n."""
    a = np.array(v, copy=True)
    h = 1
    while h < len(a):
        b = a.reshape(-1, 2 * h)
        l = b[:, :h].copy()
        r = b[:, h:].copy()
        b[:, :h] = l + r
        b[:, h:] = l - r
        h *= 2
    return a


def prior(p):
    """Bernoulli product distribution over ``2**len(p)`` strings."""
    x = np.arange(1 << len(p))
    v = np.ones(len(x))
    for j, pj in enumerate(p):
        v *= np.where((x >> j) & 1, pj, 1 - pj)
    return v


def kernel(edges, theta, n, m):
    """Base output distribution ``p_0`` on ``n`` qubits, ``m`` ancillas traced.

    ZZ-only dressing (no local phases), ancillas prepared in ``|0>`` and summed
    out.  This is the legacy routine; :func:`p0` generalises it with local
    phases ``phi`` and an explicit input string.
    """
    N = n + m
    _guard(N)
    x = np.arange(1 << N)
    phase = np.zeros(len(x))
    for (i, j), t in zip(edges, theta):
        phase += t * (1 - 2 * ((x >> i) & 1)) * (1 - 2 * ((x >> j) & 1))
    a = fwht(np.exp(1j * phase)) / len(x)
    return (abs(a) ** 2).reshape(1 << m, 1 << n).sum(axis=0)


def convolve(q, p):
    """XOR-convolve distribution ``q`` with Bernoulli flips of probability ``p``."""
    out = fwht(fwht(q) * fwht(prior(p))) / len(q)
    return np.maximum(out, 0) / out.sum()


def direct_mixture(edges, theta, n, m, p):
    """Direct (gate-by-gate) mixture over Bernoulli inputs; cross-check of
    :func:`kernel` composed with :func:`convolve`."""
    _guard(n + m)
    x = np.arange(1 << (n + m))
    out = np.zeros(1 << n)
    for z, w in enumerate(prior(p)):
        a = np.zeros(len(x), dtype=complex)
        a[z] = 1
        for (i, j), t in zip(edges, theta):
            a = np.cos(t) * a + 1j * np.sin(t) * a[x ^ ((1 << i) | (1 << j))]
        out += w * (abs(a) ** 2).reshape(1 << m, 1 << n).sum(axis=0)
    return out


def moments(P, n):
    """Legacy moments: returns ``(m1, m2)`` with ``m1[j] = p_hat({j})`` and
    ``m2[i,j] = p_hat({i,j})`` (and ``m2[i,i] = sum P``)."""
    x = np.arange(len(P))
    s = 1 - 2 * ((x[:, None] >> np.arange(n)) & 1)
    return P @ s, s.T @ (P[:, None] * s)


def coefficients(edges, theta, n):
    """Legacy singleton coefficients ``c_j = prod_{k~j} cos(2 theta_jk)`` (no
    local phase)."""
    c = np.ones(n)
    for (i, j), t in zip(edges, theta):
        if i < n:
            c[i] *= np.cos(2 * t)
        if j < n:
            c[j] *= np.cos(2 * t)
    return c


def ancilla_channel(edges, theta, n, m, p):
    """Legacy ancilla-as-random-rotation channel (regression only)."""
    _guard(n)
    x = np.arange(1 << n)
    out = np.zeros(1 << n)
    bb = [(e, t) for e, t in zip(edges, theta) if max(e) < n]
    ba = [(e, t) for e, t in zip(edges, theta) if min(e) < n <= max(e)]
    for z, w in enumerate(prior(p)):
        a = np.zeros(len(x), dtype=complex)
        a[z] = 1
        for (i, j), t in bb:
            a = np.cos(t) * a + 1j * np.sin(t) * a[x ^ ((1 << i) | (1 << j))]
        for sa in range(1 << m):
            b = a.copy()
            fields = np.zeros(n)
            for (i, j), t in ba:
                fields[i] += t * (1 - 2 * ((sa >> (j - n)) & 1))
            for j, t in enumerate(fields):
                b = np.cos(t) * b + 1j * np.sin(t) * b[x ^ (1 << j)]
            out += w * (abs(b) ** 2) / (1 << m)
    return out


# ===========================================================================
# Generalised exact tools (edges + local phases + input string)
# ===========================================================================
def base_phase(edges, theta, phi, N):
    """Accumulated dressing phase ``Phi(z) = sum_e theta_e chi_e + sum_j phi_j chi_j``
    over all ``z`` in ``[0, 2**N)``; ``chi_t(z) = prod_{i in t}(1 - 2 z_i)``."""
    x = np.arange(1 << N)
    phase = np.zeros(len(x))
    for (i, j), t in zip(edges, theta):
        phase += t * (1 - 2 * ((x >> i) & 1)) * (1 - 2 * ((x >> j) & 1))
    if phi is not None:
        for j, f in enumerate(phi):
            if f:
                phase += f * (1 - 2 * ((x >> j) & 1))
    return phase


def p0(edges, theta, phi=None, n=None, m=0):
    """Exact base output distribution ``p_0(x) = |<x|U|0>|^2`` on ``n`` qubits.

    ``U = H^{N} D H^{N}`` with ``D`` carrying edge angles ``theta`` and vertex
    angles ``phi`` on ``N = n + m`` qubits; the ``m`` ancillas start in ``|0>``
    and are traced out.  Guarded to ``N <= MAX_EXACT_QUBITS``.
    """
    if n is None:
        raise ValueError("n (number of output qubits) is required")
    N = n + m
    _guard(N)
    phase = base_phase(edges, theta, phi, N)
    a = fwht(np.exp(1j * phase)) / (1 << N)
    P = (abs(a) ** 2).reshape(1 << m, 1 << n).sum(axis=0)
    return P


def bernoulli(q):
    """Alias of :func:`prior`: the Bernoulli-flip distribution ``B_q``."""
    return prior(q)


def xor_convolve(a, b):
    """XOR convolution of two distributions of equal length:
    ``a *_xor b = FWHT^{-1}(FWHT(a) FWHT(b)) / len``."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if len(a) != len(b):
        raise ValueError("xor_convolve needs equal-length distributions")
    return fwht(fwht(a) * fwht(b)) / len(a)


def walsh_moment(P, S, n=None):
    """Walsh moment ``p_hat(S) = sum_x P(x)(-1)^{popcount(x & S)}``.

    ``S`` is an iterable of qubit indices or an integer mask.  Computed via the
    FWHT (the transform index is the subset mask)."""
    from .conventions import subset_to_index

    mask = S if isinstance(S, (int, np.integer)) else subset_to_index(S)
    return float(fwht(np.asarray(P, dtype=float))[int(mask)])


def moments_from_P(P, n):
    """Return ``(m1, m2)`` of singleton and pair Walsh moments (see
    :func:`moments`)."""
    return moments(P, n)


def tv(p, q):
    """Total variation distance ``0.5 * sum|p - q|``."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    return 0.5 * float(np.sum(np.abs(p - q)))


def chi2(p, q=None):
    """Chi-square divergence.

    ``chi2(p)`` (q omitted) returns ``chi2(p || Unif) = sum_{S != 0} p_hat(S)^2``
    via the FWHT (Appendix A).  ``chi2(p, q)`` returns ``sum_x (p-q)^2 / q``.
    """
    p = np.asarray(p, dtype=float)
    if q is None:
        ph = fwht(p)  # ph[0] = sum p = 1 for a normalised distribution
        return float(np.sum(ph[1:] ** 2))
    q = np.asarray(q, dtype=float)
    return float(np.sum((p - q) ** 2 / q))


def fourier_profile(P, n):
    """Fourier weight profile: ``prof[w] = sum_{|S| = w} p_hat(S)^2`` for
    ``w = 0..n``."""
    from .conventions import _popcount64

    ph = fwht(np.asarray(P, dtype=float))
    weights = _popcount64(np.arange(1 << n))
    prof = np.zeros(n + 1)
    np.add.at(prof, weights, ph ** 2)
    return prof
