"""Pure-numpy helpers of experiments/e24_fake_hardware.py (no fake backend needed)."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "experiments"))

import e24_fake_hardware as e24  # noqa: E402
from iqpgibbs import circuit, graphs, learn, sampling  # noqa: E402


def test_spanning_tree_and_random_tree():
    g = graphs.square(3, 3)
    tree = e24.spanning_tree(g.edges, g.n)
    assert len(tree) == g.n - 1 and all(e in g.edges for e in tree)
    rng = np.random.default_rng(0)
    for _ in range(5):
        t = e24.random_labelled_tree(7, rng)
        assert len(t) == 6
        assert e24.spanning_tree(t, 7) == sorted(t)        # connected and acyclic


def test_connected_sets_and_distance_two():
    g = graphs.square(3, 4)
    rng = np.random.default_rng(1)
    adj = {e for e in g.edges}
    for S in e24.random_connected_sets(g.edges, g.n, 4, 10, rng):
        assert len(S) == 4
        comp = {v: v for v in S}

        def find(v):
            while comp[v] != v:
                v = comp[v]
            return v
        for a, b in g.edges:
            if a in comp and b in comp:
                comp[find(a)] = find(b)
        assert len({find(v) for v in S}) == 1
    for a, b in e24.non_edges_at_distance(g.edges, g.n, 2, 5, rng):
        assert (a, b) not in adj
        assert any(((a, k) in adj or (k, a) in adj) and ((k, b) in adj or (b, k) in adj) for k in range(g.n))


def test_subset_moments_match_exact_model():
    g = graphs.square(2, 3)
    spec = circuit.from_graph(g, np.pi / 10, 0.0)
    q = np.array([0.05, 0.1, 0.2, 0.15, 0.08, 0.3])
    rng = np.random.default_rng(2)
    x = sampling.ExactSampler(spec).sample(q, 200_000, rng)
    sets = [(0,), (0, 1), (1, 2, 3), (0, 1, 2, 3)]
    emp = e24.empirical_subset_moments(x, g.n, sets)
    pred = e24.model_subset_moments(spec, 1 - 2 * q, sets)
    assert np.max(np.abs(emp - pred)) < 0.01


def test_boot_delta_r_and_llr():
    g = graphs.square(2, 2)
    spec = circuit.from_graph(g, np.pi / 12, 0.0)
    c = learn.base_singletons(spec)
    rA = np.array([0.3, 0.1, 0.2, 0.05])
    rB = rA + np.array([0.1, 0.0, 0.0, 0.0])
    rng = np.random.default_rng(3)
    M = 200_000
    smp = sampling.ExactSampler(spec)
    xA = smp.sample((1 - rA) / 2, M, rng)
    xB = smp.sample((1 - rB) / 2, M, rng)
    m1A = learn.empirical_singletons(xA, 4)
    m1B = learn.empirical_singletons(xB, 4)
    d, lo, hi = e24.boot_delta_r(m1A, m1B, M, M, c, 500, rng)
    assert abs(d[0] - 0.1) < 0.02 and lo[0] > 0 and lo[1] < 0 < hi[1]
    PA, PB = smp.distribution((1 - rA) / 2), smp.distribution((1 - rB) / 2)
    acc, nb = e24.llr_classify(smp.sample((1 - rA) / 2, 20_000, rng), smp.sample((1 - rB) / 2, 20_000, rng), PA, PB, 1000, rng)
    assert nb == 40 and acc > 0.9
