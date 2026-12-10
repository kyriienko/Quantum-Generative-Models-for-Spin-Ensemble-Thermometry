"""Classical competitor baselines with identical information.

Each baseline returns a full distribution over ``2**n`` strings (``n`` small),
so it can be scored with :func:`iqpgibbs.exact.tv`.  They are the competitors the
hardness conjecture must beat: uniform, independent-bit, pairwise MaxEnt, Fourier
truncation (given the circuit + ``q``), and empirical resampling.
"""

from __future__ import annotations

import numpy as np

from . import exact
from . import moments as _moments
from .circuit import IQPSpec
from .conventions import sign_table, subset_to_index
from .sampling import unpack_signs

import itertools


def uniform(n) -> np.ndarray:
    return np.full(1 << n, 1.0 / (1 << n))


# ---------------------------------------------------------------------------
def product_distribution(p1) -> np.ndarray:
    """Independent-bit distribution with marginals ``P(x_j = 1) = p1[j]``."""
    p1 = np.asarray(p1, float)
    x = np.arange(1 << len(p1))
    v = np.ones(len(x))
    for j, pj in enumerate(p1):
        v *= np.where((x >> j) & 1, pj, 1.0 - pj)
    return v


def independent_from_samples(samples, n) -> np.ndarray:
    m1 = unpack_signs(samples, n).mean(axis=0)
    return product_distribution((1.0 - m1) / 2.0)


def independent_from_moments(m1) -> np.ndarray:
    """Independent model matching singleton moments ``m1[j] = <(-1)^{x_j}>``."""
    return product_distribution((1.0 - np.asarray(m1, float)) / 2.0)


# ---------------------------------------------------------------------------
def pairwise_maxent(m1, m2, n, pairs=None, tol=1e-10, maxiter=500):
    """Maximum-entropy (Ising) distribution matching singleton moments ``m1`` and
    pair moments ``m2[i,j]`` on the given ``pairs`` (default: all pairs).

    Minimises the convex dual ``log Z(theta) - theta . target`` with L-BFGS;
    the gradient is ``E_model[phi] - target``, so the optimum reproduces the
    fitted moments.  Returns the distribution over ``2**n``.
    """
    from scipy.optimize import minimize

    if pairs is None:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    x = np.arange(1 << n)
    S = np.stack([1 - 2 * ((x >> j) & 1) for j in range(n)], axis=1).astype(float)
    # feature matrix phi: singles then pairs
    feats = [S[:, j] for j in range(n)]
    for i, j in pairs:
        feats.append(S[:, i] * S[:, j])
    Phi = np.stack(feats, axis=1)  # [2^n, F]
    target = np.concatenate([np.asarray(m1, float), [m2[i, j] for i, j in pairs]])

    def negdual(theta):
        e = Phi @ theta
        shift = e.max()
        w = np.exp(e - shift)
        Z = w.sum()
        p = w / Z
        logZ = np.log(Z) + shift
        f = logZ - theta @ target
        grad = (Phi.T @ p) - target
        return f, grad

    theta0 = np.zeros(Phi.shape[1])
    res = minimize(negdual, theta0, jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "gtol": tol, "ftol": 1e-15})
    e = Phi @ res.x
    e -= e.max()
    w = np.exp(e)
    return w / w.sum()


# ---------------------------------------------------------------------------
def fourier_truncation(spec: IQPSpec, q, ell, n=None, project=True):
    """Degree-``ell`` Fourier-truncation sampler given the circuit and ``q``.

    Keeps ``p_hat(S) = p_hat_0(S) prod_{i in S} rho_i`` for ``1 <= |S| <= ell``
    (and ``p_hat(empty) = 1``), zeroes higher weights, inverts the FWHT, and
    (optionally) projects to a valid distribution (clip >= 0, renormalise).
    """
    n = n or spec.n
    q = np.asarray(q, float)
    rho = 1.0 - 2.0 * q
    phat = np.zeros(1 << n)
    phat[0] = 1.0
    for k in range(1, ell + 1):
        for Ssub in itertools.combinations(range(n), k):
            base = _moments.cut_term_moment(spec, Ssub)
            if base == 0.0:
                continue
            coeff = base * np.prod([rho[i] for i in Ssub])
            phat[subset_to_index(Ssub)] = coeff
    # p(x) = 2^-n sum_S phat(S) chi_S(x) = FWHT(phat)/2^n
    p = exact.fwht(phat) / (1 << n)
    if project:
        p = np.maximum(p, 0.0)
        s = p.sum()
        if s > 0:
            p = p / s
    return p


# ---------------------------------------------------------------------------
def empirical_resample(samples, n) -> np.ndarray:
    """Empirical distribution of the samples over ``2**n`` strings."""
    counts = np.bincount(np.asarray(samples, dtype=np.int64), minlength=1 << n)
    return counts / counts.sum()
