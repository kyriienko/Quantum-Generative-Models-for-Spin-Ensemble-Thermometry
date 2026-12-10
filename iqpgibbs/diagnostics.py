"""Consistency diagnostics.

These are the model-checking statistics that must flag misspecification even
though a point estimate ``q_hat`` always exists:

* :func:`singles_vs_pairs` (D2) -- is the data consistent with an X-type
  (independent-flip) model on the assumed dressing?  Compares the per-qubit
  attenuation implied by singletons with the one implied by edge pairs.
* :func:`witness_moments` (D4) -- empirical vs model-predicted higher moments.
* :func:`accuracy_budget` -- the deployment TV bound
  ``sum_i |q_hat_i - q*_i| + TV(p0_dev, p0)``.
"""

from __future__ import annotations

import numpy as np

from . import learn
from . import moments as _moments
from .circuit import IQPSpec
from .sampling import unpack_signs


def singles_vs_pairs(spec: IQPSpec, samples, use_edges=True, tol=1e-12):
    """D2 consistency statistic on the assumed dressing ``spec``.

    For an X-type model, the edge pair moment factorises as
    ``m_ij = p_hat_0({i,j}) rho_i rho_j`` with ``rho_i = m_i / c_i``.  So the
    *observed* pair attenuation ``a_ij^obs = m_ij / p_hat_0({i,j})`` must equal
    the *singles-predicted* ``a_ij^pred = (m_i/c_i)(m_j/c_j)``.  Returns the
    maximum and RMS discrepancy over edges, plus ``q`` estimated independently
    from singletons and from the pair system (via LSQ).
    """
    n = spec.n
    s = unpack_signs(samples, n)
    m1 = s.mean(axis=0)
    c = learn.base_singletons(spec)
    rho_singles = m1 / c
    pairs = [tuple(e) for e in spec.edges] if use_edges else [
        (i, j) for i in range(n) for j in range(i + 1, n)
    ]
    disc = []
    for (i, j) in pairs:
        base_ij = _moments.cut_term_moment(spec, (i, j))
        if abs(base_ij) < tol:
            continue
        a_obs = float((s[:, i] * s[:, j]).mean()) / base_ij
        a_pred = rho_singles[i] * rho_singles[j]
        disc.append(abs(a_obs - a_pred))
    disc = np.array(disc) if disc else np.array([0.0])

    # q from singletons and, independently, from the pair (edge) system
    q_singles, _ = learn.invert_diagonal(m1, c, rho_min=1e-6)
    mhat_pairs = [float((s[:, i] * s[:, j]).mean()) for (i, j) in pairs]
    q_pairs, _ = learn.invert_lsq(spec, pairs, mhat_pairs)
    return {
        "d2_max": float(disc.max()),
        "d2_rms": float(np.sqrt(np.mean(disc ** 2))),
        "q_from_singles": q_singles,
        "q_from_pairs": q_pairs,
        "q_singles_vs_pairs_max": float(np.max(np.abs(q_singles - q_pairs))),
        "n_pairs_used": len(disc),
    }


def witness_moments(spec: IQPSpec, samples, q_hat, subsets):
    """Empirical vs model-predicted (deployed) Walsh moments for held-out
    ``subsets``.  Model prediction: ``p_hat_0(S) prod_{i in S} rho_hat_i``."""
    n = spec.n
    s = unpack_signs(samples, n)
    rho = 1.0 - 2.0 * np.asarray(q_hat, float)
    rows = []
    for S in subsets:
        emp = float(np.prod([s[:, i] for i in S], axis=0).mean())
        base = _moments.cut_term_moment(spec, S)
        pred = base * np.prod([rho[i] for i in S])
        rows.append({"S": tuple(S), "empirical": emp, "predicted": pred,
                     "abs_err": abs(emp - pred)})
    return rows


def accuracy_budget(q_hat, q_star, tv_p0_dev_vs_p0=0.0):
    """Deployment TV bound ``sum_i |q_hat_i - q*_i| + TV(p0_dev, p0)``."""
    param = float(np.sum(np.abs(np.asarray(q_hat, float) - np.asarray(q_star, float))))
    return {
        "param_l1": param,
        "hardware_term": float(tv_p0_dev_vs_p0),
        "tv_bound": min(1.0, param + float(tv_p0_dev_vs_p0)),
    }
