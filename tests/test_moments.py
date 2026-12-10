import itertools

import numpy as np

from iqpgibbs import exact, graphs, circuit, moments


def test_cut_term_equals_fwht_moments_random():
    # cut-term p_hat_0(S) == FWHT moments for all |S| <= 4, several n <= 16
    for g, seed in [
        (graphs.square(3, 4), 1),  # n = 12
        (graphs.random_sparse(14, 20, 2), 2),  # n = 14
        (graphs.square(4, 4), 3),  # n = 16
    ]:
        spec = circuit.f_gen(g, seed=seed)
        P = exact.p0(spec.edges, spec.theta, spec.phi, n=spec.n)
        maxerr = 0.0
        for k in range(1, 5):
            for S in itertools.combinations(range(spec.n), k):
                maxerr = max(
                    maxerr, abs(moments.cut_term_moment(spec, S) - exact.walsh_moment(P, S))
                )
        assert maxerr < 1e-12, (g.name, maxerr)


def test_singleton_closed_form():
    # c_j = cos(2 phi_j) prod_k cos(2 theta_jk) exactly, for any graph
    for g, seed in [(graphs.square(3, 4), 4), (graphs.heavy_hex(), 5)]:
        spec = circuit.f_gen(g, seed=seed)
        for j in range(spec.n):
            assert abs(
                moments.cut_term_moment(spec, (j,)) - moments.singleton_closed_form(spec, j)
            ) < 1e-12


def test_fpi8_singletons_equal_power_of_two():
    for g in [graphs.square(6, 6), graphs.heavy_hex(), graphs.square(3, 4)]:
        spec = circuit.f_pi8(g)
        degs = spec.degree()
        for j in range(spec.n):
            pred = 2.0 ** (-(degs[j] + 1) / 2)
            assert abs(moments.cut_term_moment(spec, (j,)) - pred) < 1e-12


def test_even_cut_support_predicted_equals_observed_on_cz():
    # Clifford-entangler families: predicate (necessary condition) must have zero
    # violations, and on these lattices predicted-allowed == observed-nonzero.
    for g, seed in [(graphs.rhg3d_patch(2), 3), (graphs.square(4, 5), 6)]:
        spec = circuit.rw_cz_t(g, seed=seed)
        assert moments.all_clifford(spec)
        chk = moments.even_cut_support_check(spec, max_order=3)
        assert chk["exceptions"] == []
        assert chk["n_predicted_allowed"] == chk["n_observed_nonzero"]


def test_even_cut_bulk_vertex_has_odd_neighbour_on_square():
    # The geometric fact behind the lemma: a maximal (x+y, then x) vertex in a
    # bulk set has a right-neighbour outside S with exactly one S-neighbour.
    g = graphs.square(5, 5)
    spec = circuit.rw_cz_t(g, seed=0)
    S = (12,)  # a single bulk vertex -> its 4 neighbours each have odd cut
    assert not moments.even_cut_allows(spec, S)
    assert abs(moments.cut_term_moment(spec, S)) < 1e-12


def test_conditioning_singletons_fpi8():
    spec = circuit.f_pi8(graphs.square(6, 6))
    cond = moments.conditioning(spec)
    assert cond["incidence_rank"] == spec.n
    assert np.isclose(cond["cond_diagonal_scaled"], 1.0)
    # c_min on a degree-4 square patch is 2^{-5/2}
    assert np.isclose(cond["c_min"], 2.0 ** (-2.5), atol=1e-12)


def test_plaquette_table_square():
    spec = circuit.f_pi8(graphs.square(3, 3))
    pl = moments.plaquette_table(spec)
    # a 3x3 grid has 4 unit plaquettes
    assert len(pl) == 4
    for row in pl:
        assert len(row["S"]) == 4
