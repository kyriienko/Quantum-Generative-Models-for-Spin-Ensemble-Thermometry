"""D2 ratio theorem: closed-form pair ratios of the
F_pi/8(G, A) family, the general-angle even-subgraph formula, and the sign rule."""

import itertools

import numpy as np

from iqpgibbs import circuit, graphs, moments
from iqpgibbs.circuit import IQPSpec
from iqpgibbs.conventions import T_ANGLE
from iqpgibbs.graphs import Graph

TRI = Graph(n=7, edges=((0, 1), (0, 2), (0, 6), (1, 2), (1, 5), (2, 3), (2, 4), (3, 4), (4, 5)), name="tri7")
LADDER = graphs.square(3, 2)


def masked(g, mask, theta=T_ANGLE):
    phi = [T_ANGLE if j in set(mask) else 0.0 for j in range(g.n)]
    return circuit.from_graph(g, theta, phi)


def ratio_cut(spec, S):
    c1 = [moments.cut_term_moment(spec, (j,)) for j in S]
    return moments.cut_term_moment(spec, S) / np.prod(c1)


def test_pair_ratio_closed_form_pi8():
    for g in (LADDER, TRI):
        for mask in ([], list(range(g.n)), [0, 2, 4], [1, 2, 4]):
            spec = masked(g, mask)
            for j, k in itertools.combinations(range(g.n), 2):
                assert abs(ratio_cut(spec, (j, k)) - moments.pair_ratio_pi8(spec, j, k)) < 1e-12


def test_pair_ratio_values_triangle_free():
    # every edge of a triangle-free graph gives 2 regardless of degrees and marks;
    # distance >= 3 gives 1
    spec = masked(LADDER, [0, 2, 4])
    for j, k in LADDER.edges:
        assert abs(moments.pair_ratio_pi8(spec, j, k) - 2.0) < 1e-12
    assert abs(moments.pair_ratio_pi8(spec, 0, 5) - 1.0) < 1e-12  # distance 3
    # distance-2 pair through two common neighbours, both marked -> 4
    assert abs(moments.pair_ratio_pi8(spec, 0, 4) - 4.0) < 1e-12


def test_general_ratio_theorem_random_angles():
    spec = circuit.f_gen(TRI, seed=3, lo=0.05, hi=0.6)
    for r in (1, 2, 3):
        for S in itertools.combinations(range(TRI.n), r):
            assert abs(ratio_cut(spec, S) - moments.ratio_theorem(spec, S)) < 1e-10


def test_sign_rule_pairs_at_any_angles():
    # R_jk >= 1 for every pair when all angles lie in (-pi/4, pi/4)
    for seed in range(4):
        spec = circuit.f_gen(TRI, seed=seed, lo=0.0, hi=0.75)
        R = moments.pair_ratio_matrix(spec)
        assert np.all(R >= 1.0 - 1e-12)


def test_pair_ratio_edge_free_angle_triangle_free():
    # triangle-free edge: R_jk = 1 / cos^2(2 theta_jk), independent of the rest
    rng = np.random.default_rng(5)
    theta = rng.uniform(0.05, 0.7, len(LADDER.edges))
    phi = rng.uniform(0.0, 0.6, LADDER.n)
    spec = IQPSpec(n=LADDER.n, edges=tuple(LADDER.edges), theta=tuple(theta), phi=tuple(phi))
    for (j, k), t in zip(LADDER.edges, theta):
        assert abs(ratio_cut(spec, (j, k)) - 1.0 / np.cos(2 * t) ** 2) < 1e-10
