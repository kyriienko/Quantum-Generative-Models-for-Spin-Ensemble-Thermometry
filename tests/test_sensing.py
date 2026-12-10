"""Tests for iqpgibbs.sensing (E21): the five-spin ordering of the NMR note, the ratio
estimator on exact moments, readout flips absorbed into the polarisations, the Fisher
inequality, the candidate-class generator, and the maximum-likelihood fit against the
package's generic sample fit and against exact moments."""

import numpy as np

from iqpgibbs import exact, fit, latent, sensing as sn
from iqpgibbs.graphs import _mk
from iqpgibbs.sampling import ExactSampler


def test_five_spin_ordering_chain_best_star_worst():
    cands = sn.note_candidates_n5()
    th = np.pi / 8
    r = np.array([0.80, -0.65, 0.72, 0.61, -0.75])
    spec = sn.spec_uniform(cands[0], th)
    x = ExactSampler(spec).sample((1 - r) / 2, 20000, np.random.default_rng(27))
    sel = sn.select_graph(sn.histogram(x, 5), cands, th, 20000)
    ex = {row["name"]: row["excess_nll"] for row in sel["rows"]}
    assert sel["correct_nll"] and sel["correct_bic"]
    assert ex["star"] == max(ex.values())
    assert min(v for k, v in ex.items() if k != "chain") > 50
    assert np.max(np.abs(np.array(sel["rows"][0]["r"]) - r)) < 0.03


def test_ml_fit_matches_generic_sample_fit_and_exact_moments():
    rng = np.random.default_rng(3)
    g = sn.pendant_tree(4, [1, 2])
    n = g.n
    th = 0.21
    r = rng.uniform(-0.8, 0.8, n)
    spec = sn.spec_uniform(g, th)
    c = sn.kernel_spectrum(spec)
    P = ExactSampler(spec).distribution((1 - r) / 2)
    assert np.abs(sn.model_from_spectrum(c, r) - P).max() < 1e-12
    f = sn.ml_fit_r(P, c, n, rng=rng)
    assert np.abs(f["r"] - r).max() < 1e-4          # exact moments -> exact recovery
    x = ExactSampler(spec).sample((1 - r) / 2, 5000, rng)
    Pe = sn.histogram(x, n)
    f1 = sn.ml_fit_r(Pe, c, n, rng=rng)
    fam = fit.CircuitFamily(g, "fixed", theta=th, phi=0.0)
    f2 = fit.sample_fit(Pe, fam, latent.ProductLatent(n, q_max=1.0), rng, restarts=1)
    assert np.abs(f1["r"] - (1 - 2 * np.array(f2["latent"]["q"]))).max() < 2e-3


def test_ratio_estimator_exact_on_exact_moments():
    rng = np.random.default_rng(5)
    g = sn.pendant_tree(4, [1, 2])
    n = g.n
    th = float(rng.uniform(0.05, 0.7))
    r = rng.uniform(0.3, 0.8, n) * rng.choice([-1, 1], n)
    spec = sn.spec_uniform(g, th)
    P = ExactSampler(spec).distribution((1 - r) / 2)
    m1, m2 = exact.moments_from_P(P, n)
    for e in g.edges:
        est, _ = sn.ratio_angle(m1, m2, e)
        assert abs(est - th) < 1e-9


def test_readout_flips_absorbed_into_polarisations():
    g = sn.pendant_tree(4, [1, 2])
    n = g.n
    th = 0.3
    r = np.array([0.7, -0.5, 0.6, 0.4, -0.6, 0.5])
    spec = sn.spec_uniform(g, th)
    c = sn.kernel_spectrum(spec)
    P = ExactSampler(spec).distribution((1 - r) / 2)
    for eps in (0.01, 0.05):
        Pf = sn.readout_flip_distribution(P, eps, n)
        f = sn.ml_fit_r(Pf, c, n)
        assert np.abs(f["r"] - (1 - 2 * eps) * r).max() < 1e-5


def test_fisher_inequality_random_instance():
    rng = np.random.default_rng(11)
    g = _mk([(0, 1), (1, 2), (2, 3), (1, 3)], 4, "g4")
    th = float(rng.uniform(0.05, 0.7))
    r = rng.uniform(-0.7, 0.7, 4)
    c = sn.kernel_spectrum(sn.spec_uniform(g, th))
    assert sn.fisher_gap_min_eig(c, r) > -1e-9
    F0 = sn.fisher_output(c, np.full(4, 1e-5))
    cj2 = np.array([c[1 << j] ** 2 for j in range(4)])
    assert np.abs(np.diag(F0) - cj2).max() < 1e-6


def test_candidate_class_distinct_graphs():
    g = sn.pendant_tree(5, [1, 2, 3])
    cands = sn.candidate_class(g, np.random.default_rng(0))
    keys = [tuple(c.edges) for c in cands]
    assert len(keys) == len(set(keys))
    assert cands[0].edges == g.edges
    assert len(cands) >= 20
    for c in cands:
        assert all(0 <= a < g.n and 0 <= b < g.n and a < b for a, b in c.edges)
    trees = [c for c in cands if c.name.startswith("tree_")]
    assert trees and all(sn._is_connected(c.edges, g.n) and len(c.edges) == g.n - 1 for c in trees)


def test_xy_exchange_reduces_to_model_at_zero():
    g = sn.pendant_tree(3, [1])
    n = g.n
    r = np.array([0.6, -0.4, 0.5, 0.3])
    th = 0.25
    P = ExactSampler(sn.spec_uniform(g, th)).distribution((1 - r) / 2)
    Pxy = sn.xy_exchange_distribution(g.edges, th, 0.0, r, n)
    assert np.abs(P - Pxy).max() < 1e-12
    Pxy2 = sn.xy_exchange_distribution(g.edges, th, 0.1, r, n)
    assert abs(Pxy2.sum() - 1) < 1e-12 and exact.tv(P, Pxy2) > 1e-3
