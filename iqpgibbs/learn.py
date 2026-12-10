"""Moment-inversion learners and finite-sample confidence.

Given samples ``x`` (or exact moments) and the known base coefficients
``c_j = p_hat_0({j})`` of the fixed dressing, recover the per-qubit flip
probabilities ``q_j`` and bound ``TV(p_qhat, p_q*)``.
"""

from __future__ import annotations

import numpy as np

from . import moments as _moments
from .circuit import IQPSpec
from .sampling import unpack_signs


# ---------------------------------------------------------------------------
# Empirical moments
# ---------------------------------------------------------------------------
def empirical_singletons(samples, n) -> np.ndarray:
    """Empirical singleton moments ``m_hat_j = mean_x (-1)^{x_j}``."""
    s = unpack_signs(samples, n)
    return s.mean(axis=0)


def empirical_moment(samples, S, n) -> float:
    """Empirical Walsh moment of subset ``S``."""
    s = unpack_signs(samples, n)
    prod = np.ones(len(s))
    for i in S:
        prod = prod * s[:, i]
    return float(prod.mean())


def empirical_pairs(samples, n) -> np.ndarray:
    """Empirical pair-moment matrix ``m_hat_{ij} = mean_x (-1)^{x_i + x_j}``."""
    s = unpack_signs(samples, n)
    return (s.T @ s) / len(s)


# ---------------------------------------------------------------------------
# Diagonal inversion (singletons)
# ---------------------------------------------------------------------------
def base_singletons(spec: IQPSpec) -> np.ndarray:
    """``c_j = p_hat_0({j})`` for every qubit (closed form)."""
    return np.array([_moments.singleton_closed_form(spec, j) for j in range(spec.n)])


def invert_diagonal(mhat, c, rho_min=None, rho_max=1.0):
    """``rho_hat_j = m_hat_j / c_j``, ``q_hat_j = (1 - rho_hat_j)/2`` with optional
    clipping of ``rho_hat`` to ``[rho_min, rho_max]``."""
    mhat = np.asarray(mhat, float)
    c = np.asarray(c, float)
    rho = mhat / c
    if rho_min is not None or rho_max is not None:
        rho = np.clip(rho, -1.0 if rho_min is None else rho_min, rho_max)
    q = (1.0 - rho) / 2.0
    return q, rho


def hoeffding_radius(M, n, delta) -> float:
    """Common Hoeffding half-width on singleton moments: ``r = sqrt(2 log(2n/δ)/M)``."""
    return float(np.sqrt(2.0 * np.log(2.0 * n / delta) / M))


def diagonal_ci(M, n, delta, c):
    """Per-qubit CI half-width on ``q_hat_j``: ``r / (2 |c_j|)``, and the TV bound
    ``min(1, sum_j r/(2|c_j|))``."""
    r = hoeffding_radius(M, n, delta)
    c = np.asarray(c, float)
    half = r / (2.0 * np.abs(c))
    tv_bound = min(1.0, float(half.sum()))
    return half, tv_bound, r


# ---------------------------------------------------------------------------
# Least-squares inversion (general, uses subsets)
# ---------------------------------------------------------------------------
def invert_lsq(spec: IQPSpec, subsets, mhat_S, base_S=None, rho_min=1e-6):
    """Least-squares inversion ``b = A tau`` on log-moments.

    For each chosen subset ``S``, ``m_S = p_hat_0(S) prod_{i in S} rho_i`` so
    ``b_S := log|p_hat_0(S)| - log|m_hat_S| = sum_{i in S} tau_i`` with
    ``tau_i = -log rho_i``.  Solves ``tau = lstsq(A, b)`` (``A`` = incidence),
    then ``rho = exp(-tau)``, ``q = (1 - rho)/2``.
    """
    subsets = list(subsets)
    if base_S is None:
        base_S = [_moments.cut_term_moment(spec, S) for S in subsets]
    base_S = np.abs(np.asarray(base_S, float))
    mhat_S = np.abs(np.asarray(mhat_S, float))
    good = (base_S > 1e-12) & (mhat_S > 1e-12)
    A = _moments.incidence_matrix(spec, [S for S, g in zip(subsets, good) if g])
    b = np.log(base_S[good]) - np.log(mhat_S[good])
    tau, *_ = np.linalg.lstsq(A, b, rcond=None)
    rho = np.clip(np.exp(-tau), rho_min, 1.0)
    q = (1.0 - rho) / 2.0
    return q, rho


# ---------------------------------------------------------------------------
# L1 loss (Route A) and differential thermometry
# ---------------------------------------------------------------------------
def l1_loss(q, q_star_hat) -> float:
    """``L_src(q) = sum_j |q_j - q_star_hat_j|``; ``TV <= min(1, L_src)`` under
    realizability.  The minimiser is the inversion ``q = q_star_hat``."""
    return float(np.sum(np.abs(np.asarray(q, float) - np.asarray(q_star_hat, float))))


def differential_invert(m_target, m_base, tol=1e-12):
    """Added spectrum without knowing ``c``: ``rho_added_j = m_target_j / m_base_j``
    where ``m_base_j != 0``; returns ``(rho_added, q_added, valid_mask)``."""
    m_target = np.asarray(m_target, float)
    m_base = np.asarray(m_base, float)
    valid = np.abs(m_base) > tol
    rho_added = np.where(valid, m_target / np.where(valid, m_base, 1.0), np.nan)
    q_added = (1.0 - rho_added) / 2.0
    return rho_added, q_added, valid


# ---------------------------------------------------------------------------
# Edge recovery (legacy diagnostic, kept for E1/regression continuity)
# ---------------------------------------------------------------------------
def recover_edges(samples, n, threshold=1.5):
    """Infer edges from normalised pair ratios ``m_ij / (m_i m_j) > threshold``."""
    s = unpack_signs(samples, n)
    sm = s.mean(axis=0)
    ss = (s.T @ s) / len(s)
    return {
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if ss[i, j] / (sm[i] * sm[j]) > threshold
    }


# ---------------------------------------------------------------------------
# Closed-form circuit learning from pair ratios (no vertex phases)
# ---------------------------------------------------------------------------
def pair_ratio_table(samples, n, input_bits=None):
    """Pair ratios ``R_jk = m_jk / (m_j m_k)`` with delta-method standard errors.

    For a product input and a circuit without vertex phases on a triangle-free graph,
    ``R_jk = 1 / cos^2(2 theta_jk)`` on an edge and ``R_jk = 1`` otherwise, independently of
    the input polarisations and of any bit-flip noise (both cancel in the ratio).
    Returns ``(R, se)`` as symmetric ``n x n`` arrays with ``nan`` on the diagonal.

    ``input_bits`` (shape ``(K, n)``): the known input strings when the thermal input was
    realised by a finite set of prepared strings.  Their empirical pair correlations are
    divided out, ``R_jk -> R_jk * e_j e_k / e_jk``, so that the ratio refers to the circuit.
    """
    s = unpack_signs(samples, n).astype(float)
    M = len(s)
    m1 = s.mean(axis=0)
    m2 = (s.T @ s) / M
    R = np.full((n, n), np.nan)
    se = np.full((n, n), np.nan)
    e1 = e2 = None
    if input_bits is not None:
        si = 1.0 - 2.0 * np.asarray(input_bits, float)
        e1 = si.mean(axis=0)
        e2 = (si.T @ si) / len(si)
    for j in range(n):
        for k in range(j + 1, n):
            mj, mk, mjk = m1[j], m1[k], m2[j, k]
            if abs(mj) < 1e-12 or abs(mk) < 1e-12:
                continue
            r = mjk / (mj * mk)
            # covariance of the sample means of (s_j, s_k, s_j s_k); note s^2 = 1
            cov = np.array([[1 - mj * mj, mjk - mj * mk, mk - mj * mjk],
                            [mjk - mj * mk, 1 - mk * mk, mj - mk * mjk],
                            [mk - mj * mjk, mj - mk * mjk, 1 - mjk * mjk]]) / M
            grad = np.array([-r / mj, -r / mk, 1.0 / (mj * mk)])
            if e1 is not None:
                r = r * e1[j] * e1[k] / e2[j, k]
            R[j, k] = R[k, j] = r
            se[j, k] = se[k, j] = float(np.sqrt(max(grad @ cov @ grad, 0.0)))
    return R, se


def learn_circuit_from_pairs(samples, n, z_edge=5.0, input_bits=None):
    """Graph, edge angles and occupations from single- and two-qubit averages only.

    A pair is declared an edge when its ratio exceeds one by more than ``z_edge`` standard
    errors.  The angle follows from ``|theta_jk| = arccos(R_jk^{-1/2}) / 2`` (the sign is a
    gauge), the visibilities from ``c_j = prod_k cos(2 theta_jk)`` and the occupations from
    ``q_j = (1 - m_j / c_j) / 2``.  Returns a dict with ``edges``, ``theta``, ``theta_se``,
    ``c``, ``q``, ``R``, ``R_se`` and the z-score matrix ``z``.
    """
    R, se = pair_ratio_table(samples, n, input_bits=input_bits)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (R - 1.0) / se
    edges, theta, theta_se = [], [], []
    c = np.ones(n)
    for j in range(n):
        for k in range(j + 1, n):
            if np.isfinite(z[j, k]) and z[j, k] > z_edge and R[j, k] > 1.0:
                r = R[j, k]
                th = 0.5 * np.arccos(r ** -0.5)
                # d theta / dR = 1 / (4 R sqrt(R - 1))
                dth = 1.0 / (4.0 * r * np.sqrt(max(r - 1.0, 1e-12)))
                edges.append((j, k))
                theta.append(float(th))
                theta_se.append(float(dth * se[j, k]))
                cj = r ** -0.5  # cos(2 theta)
                c[j] *= cj
                c[k] *= cj
    m1 = empirical_singletons(samples, n)
    q = 0.5 * (1.0 - m1 / c)
    return {"edges": edges, "theta": np.array(theta), "theta_se": np.array(theta_se),
            "c": c, "q": q, "R": R, "R_se": se, "z": z}
