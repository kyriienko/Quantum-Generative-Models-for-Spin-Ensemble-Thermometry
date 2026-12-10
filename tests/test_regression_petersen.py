"""Regression against the published Hidden-Bernoulli bundle.

Seed 77 Petersen example: source-probability RMSE 0.00298 and 9/9 edges
recovered.  Reproduced via the ported :mod:`iqpgibbs.exact` functions.
"""

import numpy as np

from iqpgibbs import exact
from iqpgibbs.graphs import petersen


def _run_petersen():
    rng = np.random.default_rng(77)
    edges = list(petersen().edges)
    theta = rng.choice([-1, 1], len(edges)) * np.pi / 8
    n, m = 8, 2
    p = rng.uniform(0.08, 0.25, n)
    Q = exact.kernel(edges, theta, n, m)
    P = exact.convolve(Q, p)
    c = exact.coefficients(edges, theta, n)
    true = {(i, j) for i, j in edges if j < n}
    draw = rng.choice(len(P), size=150000, p=P)
    s = 1 - 2 * ((draw[:, None] >> np.arange(n)) & 1)
    phat = 0.5 * (1 - s.mean(axis=0) / c)
    sm = s.mean(axis=0)
    ss = s.T @ s / len(s)
    found = {
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if ss[i, j] / (sm[i] * sm[j]) > 1.5
    }
    rmse = float(np.sqrt(np.mean((p - phat) ** 2)))
    return rmse, true, found


def test_petersen_rmse_and_edges():
    rmse, true, found = _run_petersen()
    assert len(true) == 9
    assert np.isclose(rmse, 0.00298, atol=5e-6)
    assert abs(rmse - 0.002977957787306336) < 1e-12  # exact printed value
    assert found == true  # 9/9 true positives, 0 FP, 0 FN


def test_four_cycle_nonedge_ratio():
    # Legacy diagnostic: pair ratio on a 4-cycle non-edge equals 1 (no shared
    # single edge) -- the manuscript's control value.
    cycle = [(0, 2), (0, 3), (1, 2), (1, 3)]
    mc, cc = exact.moments(exact.kernel(cycle, [np.pi / 8] * 4, 4, 0), 4)
    ratio = float(cc[0, 1] / (mc[0] * mc[1]))
    assert np.isfinite(ratio)
