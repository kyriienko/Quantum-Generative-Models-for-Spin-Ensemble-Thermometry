"""Tests for iqpgibbs.molecular (E20): closed forms against the light-cone moments, the
exact tree sampler against brute force, exact recovery from exact moments, the
polarised-endpoint rule, and withheld-time predictions."""

import numpy as np
import pytest

from iqpgibbs import exact, molecular as mol, moments
from iqpgibbs.circuit import IQPSpec
from iqpgibbs.sampling import ExactSampler, unpack_signs


def _random_tree(n, rng):
    edges = []
    for v in range(1, n):
        u = int(rng.integers(0, v))
        edges.append((u, v))
    return tuple(sorted(edges))


def test_singleton_and_pair_closed_forms_match_cut_term():
    rng = np.random.default_rng(1)
    n = 9
    edges = _random_tree(n, rng)
    g = rng.uniform(5, 40, size=len(edges))
    for t in (0.004, 0.017, 0.05):
        spec = mol.deploy_spec(g, t, edges, n)
        C = mol.singleton_coefficients(edges, g, [t], n)[0]
        P = mol.edge_pair_coefficients(edges, g, [t], n)[0]
        for j in range(n):
            assert abs(C[j] - moments.cut_term_moment(spec, (j,))) < 1e-12
        for idx, e in enumerate(edges):
            assert abs(P[idx] - moments.cut_term_moment(spec, e)) < 1e-12


def test_tree_sampler_matches_brute_force():
    rng = np.random.default_rng(2)
    n = 7
    edges = _random_tree(n, rng)
    theta = tuple(rng.uniform(-0.7, 0.7, size=len(edges)))
    phi = tuple(rng.uniform(-0.5, 0.5, size=n))
    spec = IQPSpec(n, edges, theta, phi)
    P0 = exact.p0(edges, theta, phi, n=n)
    ts = mol.TreeSampler(spec, root=int(rng.integers(0, n)))
    # normalisation: every bit summed gives 4^n
    assert abs(ts._upward({})[0] / 4.0 ** n - 1.0) < 1e-12
    # full distribution and a block marginal
    full = ts.block_distribution(range(n))
    assert np.abs(full - P0).max() < 1e-12
    block = [1, 4, 5]
    marg = ts.block_distribution(block)
    ref = np.zeros(8)
    for x in range(1 << n):
        idx = sum(((x >> s) & 1) << i for i, s in enumerate(block))
        ref[idx] += P0[x]
    assert np.abs(marg - ref).max() < 1e-12
    # samples
    M = 200_000
    x = ts.sample(M, rng, batch=70_000)
    hist = np.bincount(x, minlength=1 << n) / M
    assert exact.tv(hist, P0) < 0.01
    assert abs(np.exp(ts.logp(5)) - P0[5]) < 1e-12


def test_sample_output_tree_matches_exact_route():
    rng = np.random.default_rng(3)
    n = 8
    edges = _random_tree(n, rng)
    g = rng.uniform(5, 30, size=len(edges))
    r = rng.uniform(-0.5, 0.5, size=n)
    t = 0.02
    M = 200_000
    xa = mol.sample_output(edges, g, r, n, t, M, rng, method="exact")
    xb = mol.sample_output(edges, g, r, n, t, M, rng, method="tree")
    ma, mb = mol.moments_from_samples(xa, n, edges), mol.moments_from_samples(xb, n, edges)
    pred1 = mol.predict_singletons(r, g, [t], edges, n)[0]
    pred2 = mol.predict_edge_pairs(r, g, [t], edges, n)[0]
    tol = 5 / np.sqrt(M)
    assert np.abs(ma[0] - pred1).max() < tol and np.abs(mb[0] - pred1).max() < tol
    assert np.abs(ma[1] - pred2).max() < tol and np.abs(mb[1] - pred2).max() < tol


def test_exact_recovery_from_exact_moments():
    rng = np.random.default_rng(4)
    m = mol.tree_molecule(3, rng, scale=1.0)
    times = np.array([3, 6, 10, 15, 22, 30, 45, 65, 90, 120]) * 1e-3
    M = 10 ** 6
    settings = [mol.Setting(t, M, mol.predict_singletons(m.r, m.g, [t], m.edges, m.n)[0],
                            mol.predict_edge_pairs(m.r, m.g, [t], m.edges, m.n)[0]) for t in times]
    fr = mol.fit_multitime(settings, m.edges, m.n, g_max=np.pi * 20, restarts=3, rng=rng)
    assert np.abs(fr.r - m.r).max() < 1e-4
    assert np.abs(fr.g - m.g).max() / np.pi < 1e-3     # Hz
    assert fr.chi2_per_point < 1e-6


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(5)
    m = mol.tree_molecule(3, rng)
    times = np.array([5, 20, 60]) * 1e-3
    settings = [mol.Setting(t, 1000, mol.predict_singletons(m.r, m.g, [t], m.edges, m.n)[0]
                            + 0.01 * rng.normal(size=m.n)) for t in times]
    tt, w, m1, _ = mol._stack(settings)
    inc = mol._incidence(m.edges, m.n)
    g = m.g * rng.uniform(0.7, 1.3, size=len(m.g))
    loss, grad, _, _ = mol._singles_loss_grad(g, tt, w, m1, m.edges, m.n, inc)
    eps = 1e-6
    for e in range(len(g)):
        d = np.zeros_like(g)
        d[e] = eps
        lp = mol._singles_loss_grad(g + d, tt, w, m1, m.edges, m.n, inc, need_grad=False)[0]
        lm = mol._singles_loss_grad(g - d, tt, w, m1, m.edges, m.n, inc, need_grad=False)[0]
        assert abs((lp - lm) / (2 * eps) - grad[e]) < 1e-5 * max(1.0, abs(grad[e]))


def test_polarised_endpoint_rule():
    """A coupling whose two endpoints are unpolarised is invisible: the weighted
    Jacobian loses one rank."""
    rng = np.random.default_rng(6)
    m = mol.tree_molecule(3, rng)
    times = np.array([5, 20, 60, 120]) * 1e-3
    shots = [1000] * 4
    ok = mol.identifiability(m.r, m.g, times, shots, m.edges, m.n)
    assert ok["full_rank"]
    r = m.r.copy()
    a, b = m.edges[0]
    r[a] = r[b] = 0.0
    bad = mol.identifiability(r, m.g, times, shots, m.edges, m.n)
    assert bad["rank"] == ok["rank"] - 1
    assert bad["fisher_g"][0] == 0.0


def test_withheld_predictions_match_exact_distribution():
    rng = np.random.default_rng(7)
    m = mol.tree_molecule(3, rng)
    t = 0.033
    spec = m.spec(t)
    P = ExactSampler(spec).distribution(m.q)
    subsets = [(0,), (2,), m.edges[1], (0, 1, 3), (1, 2, 4, 5)]
    pred = mol.predict_moments(m.r, m.g, t, subsets, m.edges, m.n)
    for S, p in zip(subsets, pred):
        assert abs(p - exact.walsh_moment(P, S, m.n)) < 1e-12
    mean, lo, hi = mol.predicted_interval(np.array([m.r, m.r]), np.array([m.g, m.g]), t, subsets,
                                          m.edges, m.n)
    assert np.abs(mean - pred).max() < 1e-12


def test_shot_schedule():
    times = [0.003, 0.02, 0.05]
    assert mol.shot_schedule(times, 3000) == [1000, 1000, 1000]
    s = mol.shot_schedule(times, 1000, short_fraction=0.5)
    assert s[0] == 500 and s[1] == s[2] == 250


def test_ratio_initialisation_recovers_polarised_edges():
    rng = np.random.default_rng(8)
    m = mol.tree_molecule(3, rng, scale=1.0)
    times = np.array([3, 6, 10, 15, 22, 30, 45, 65, 90, 120]) * 1e-3
    M = 10 ** 7
    settings = [mol.Setting(t, M, mol.predict_singletons(m.r, m.g, [t], m.edges, m.n)[0],
                            mol.predict_edge_pairs(m.r, m.g, [t], m.edges, m.n)[0]) for t in times]
    g0 = mol.init_from_pair_ratios(settings, m.edges, m.n, g_max=np.pi * 20, grid_points=4001)
    for idx, (a, b) in enumerate(m.edges):
        if min(abs(m.r[a]), abs(m.r[b])) >= 0.03:      # both endpoints resolved at this M
            assert abs(g0[idx] - m.g[idx]) / np.pi < 0.02   # Hz


def test_tree_peeling_initialisation_on_exact_moments():
    rng = np.random.default_rng(9)
    m = mol.tree_molecule(4, rng, scale=1.0)
    times = np.array([3, 6, 10, 15, 22, 30, 45, 65, 90, 120]) * 1e-3
    settings = [mol.Setting(t, 10 ** 6, mol.predict_singletons(m.r, m.g, [t], m.edges, m.n)[0]) for t in times]
    g0 = mol.init_by_tree_peeling(settings, m.edges, m.n, g_max=np.pi * 20, grid_points=4001)
    assert np.abs(g0 - m.g).max() / np.pi < 0.03    # Hz, within the grid spacing
    with pytest.raises(ValueError):
        mol.init_by_tree_peeling(settings, m.edges + ((0, 3),), m.n, g_max=np.pi * 20)
