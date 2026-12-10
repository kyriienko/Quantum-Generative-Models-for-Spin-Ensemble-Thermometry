"""Reusable-base-sample training.

Two things:

* :func:`reusable_base_gradient` -- the per-coordinate gradient estimator
  ``g_i = (1 - 2 y_i) [f(x XOR e_i) - f(x)]`` evaluated on reusable base samples
  ``z`` (with ``x = z XOR y``).  It is unbiased for
  ``d/dq_i E_{x ~ p_q}[f(x)]`` (verified against finite differences in the tests).

* :func:`fit_walsh_moments` -- a bounded-Fourier / MMD critic made explicit:
  match the low-order Walsh moments of the data by gradient descent on ``q``.
  Because ``E_{p_q}[chi_S] = p_hat_0(S) prod_{i in S} rho_i`` this objective's
  minimiser is exactly the moment inversion, so SGD converges to it.
"""

from __future__ import annotations

import itertools

import numpy as np

from . import moments as _moments
from .circuit import IQPSpec
from .sampling import unpack_bits


def reusable_base_gradient(f, z_samples, q, n, rng):
    """Monte-Carlo estimate of ``grad_q E_{x~p_q}[f(x)]`` from base samples ``z``.

    Draws one input ``y ~ Bernoulli(q)`` per base sample, forms ``x = z XOR y``,
    and averages ``g_i = (1 - 2 y_i)[f(x XOR e_i) - f(x)]``.  ``f`` maps an
    integer-array of strings to a float-array of values.
    """
    z = np.asarray(z_samples, dtype=np.int64)
    M = len(z)
    q = np.asarray(q, float)
    y_bits = (rng.random((M, n)) < q).astype(np.int64)
    y = (y_bits * (1 << np.arange(n))).sum(axis=1)
    x = z ^ y
    fx = np.asarray(f(x), float)
    g = np.zeros(n)
    for i in range(n):
        xi = x ^ (1 << i)
        fxi = np.asarray(f(xi), float)
        g[i] = np.mean((1 - 2 * y_bits[:, i]) * (fxi - fx))
    return g


# ---------------------------------------------------------------------------
def _base_moment_table(spec: IQPSpec, order):
    subsets = []
    base = []
    for k in range(1, order + 1):
        for S in itertools.combinations(range(spec.n), k):
            b = _moments.cut_term_moment(spec, S)
            if abs(b) > 1e-14:
                subsets.append(S)
                base.append(b)
    return subsets, np.array(base)


def fit_walsh_moments(spec: IQPSpec, target_moments, order=2, q0=None,
                      lr=None, steps=None, weights=None):
    """Fit ``q`` so model Walsh moments match ``target_moments`` (a dict
    ``{S: m_hat_S}``) up to ``order``.

    Model moment ``m_S(q) = p_hat_0(S) prod_{i in S} rho_i``, ``rho = 1 - 2 q``.
    This is the bounded-Fourier / MMD critic made explicit; its minimiser equals
    the moment inversion.  Solved with Levenberg-Marquardt (``least_squares``)
    using the analytic Jacobian, which converges robustly on every geometry.
    (``lr`` / ``steps`` are accepted for backward compatibility and ignored.)
    """
    from scipy.optimize import least_squares

    n = spec.n
    subsets, base = _base_moment_table(spec, order)
    tgt = np.array([target_moments.get(S, 0.0) for S in subsets])
    w = np.ones(len(subsets)) if weights is None else np.asarray(weights, float)
    sw = np.sqrt(w)
    masks = [np.array(S) for S in subsets]
    q0 = np.full(n, 0.1) if q0 is None else np.array(q0, float)

    def residuals(q):
        rho = 1.0 - 2.0 * q
        model = np.array([base[a] * np.prod(rho[masks[a]]) for a in range(len(subsets))])
        return sw * (model - tgt)

    def jac(q):
        rho = 1.0 - 2.0 * q
        model = np.array([base[a] * np.prod(rho[masks[a]]) for a in range(len(subsets))])
        J = np.zeros((len(subsets), n))
        for a, S in enumerate(masks):
            for i in S:
                # d model_a / d q_i = base_a * prod_{k in S, k!=i} rho_k * (-2)
                others = [k for k in S if k != i]
                J[a, i] = base[a] * np.prod(rho[others]) * (-2.0)
        return sw[:, None] * J

    res = least_squares(residuals, q0, jac=jac, bounds=(0.0, 0.5), xtol=1e-14,
                        ftol=1e-14, gtol=1e-14)
    return res.x
