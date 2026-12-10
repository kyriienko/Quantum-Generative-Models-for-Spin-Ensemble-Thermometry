"""Tests for iqpgibbs.hardness (E26 observables)."""

import numpy as np
import pytest

from iqpgibbs import exact, hardness as hd
from iqpgibbs.circuit import from_graph
from iqpgibbs.graphs import square


def _spec(n=10, seed=0):
    rng = np.random.default_rng(seed)
    g = hd.random_regular(n, 3, rng)
    spec, _, _ = hd.disordered_spec(g, 0.2, rng)
    return spec, rng


def test_fwht_matches_reference():
    rng = np.random.default_rng(1)
    a = rng.normal(size=256) + 1j * rng.normal(size=256)
    assert np.allclose(hd.fwht_inplace(a.copy()), exact.fwht(a))


def test_base_distribution_and_visibilities():
    spec, _ = _spec()
    p = hd.base_distribution(spec)
    assert np.allclose(p, exact.p0(spec.edges, spec.theta, spec.phi, n=spec.n))
    c = hd.spectrum(p)
    assert abs(c[0] - 1) < 1e-12
    assert np.allclose(c[[1 << j for j in range(spec.n)]], hd.visibilities(spec), atol=1e-12)


def test_thermal_identity():
    """m_S = c_S prod r_j equals the spectrum of the XOR-convolved distribution."""
    spec, rng = _spec()
    n = spec.n
    q = rng.uniform(0.02, 0.2, n)
    p0 = hd.base_distribution(spec)
    pq = exact.xor_convolve(p0, exact.prior(q))
    assert np.allclose(hd.spectrum(pq), hd.spectrum(p0) * hd.thermal_factor(q, n), atol=1e-12)


def test_target_visibility_reached():
    spec, _ = _spec(12, 3)
    assert abs(np.median(np.abs(hd.visibilities(spec))) - 0.2) < 1e-6


def test_truncations_recover_target():
    spec, _ = _spec(8)
    n = spec.n
    w = hd.popcount(n)
    m = hd.spectrum(hd.base_distribution(spec)) * hd.thermal_factor(0.05, n)
    p = hd.project(hd.from_spectrum(m))
    ld = hd.lowdegree_curve(m, w, n, p)
    assert ld[-1] < 1e-12 and abs(ld[0] - hd.tv(p, np.full(1 << n, 2.0 ** -n))) < 1e-12
    sp = hd.SparseTruncation(m, p)
    cur = sp.curve()
    assert cur[-1] < 1e-12
    K = sp.kstar(cur, 0.1)
    assert sp.tv(K) <= 0.1 and K <= (1 << n)


def test_entropy_edge_formula_on_matching_cut():
    """A straight cut of a square lattice crosses disjoint edges: the entropy is
    the sum of the edge entropies and the rank is 2**(number of cut edges)."""
    rng = np.random.default_rng(5)
    g = square(3, 4)  # index r*3 + c
    spec = from_graph(g, rng.uniform(0.1, 0.6, len(g.edges)), rng.uniform(0.1, 0.6, g.n))
    A = list(range(6))  # rows 0, 1
    S, rk, _ = hd.entropy_stats(hd.schmidt_values(hd.plus_state_tensor(spec), spec.n, A))
    bound, rkb = hd.cut_edge_bound(spec, A)
    assert abs(S - bound) < 1e-9 and rk == 8 and rkb == 3


def test_entropy_below_bound_when_edges_share_qubits():
    spec, _ = _spec(10, 7)
    A = hd.best_bisection(spec)
    S, rk, _ = hd.entropy_stats(hd.schmidt_values(hd.plus_state_tensor(spec), spec.n, A))
    bound, rkb = hd.cut_edge_bound(spec, A)
    assert S <= bound + 1e-9 and rk <= 2 ** rkb


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cut_spectrum_from_edges_matches_state(seed):
    """The spectrum computed from the cut edges alone equals the SVD spectrum of
    the full state, for an arbitrary cut."""
    rng = np.random.default_rng(seed)
    g = hd.random_regular(12, 4, rng)
    spec, _, _ = hd.disordered_spec(g, 0.1, rng)
    A = sorted(rng.choice(12, 6, replace=False).tolist())
    S, rk, chi = hd.entropy_stats(hd.schmidt_values(hd.plus_state_tensor(spec), 12, A))
    st = hd.cut_spectrum_stats(spec, A)
    assert st["exact"]
    assert abs(st["S"] - S) < 1e-8
    assert abs(st["log2_rank"] - np.log2(rk)) < 1e-9
    assert abs(st["log2_chi_0.001"] - np.log2(chi)) < 0.25  # histogram resolution


def test_ordering_and_tt_truncation():
    rng = np.random.default_rng(4)
    g = hd.random_regular(12, 3, rng)
    spec, _, _ = hd.disordered_spec(g, 0.2, rng)
    order = hd.search_ordering(spec)
    assert sorted(order) == list(range(12))
    assert hd._prefix_bounds(spec, order).max() <= hd._prefix_bounds(spec, list(range(12))).max() + 1e-12
    b = hd._prefix_bounds(spec, order)
    assert abs(b[4] - hd.cut_edge_bound(spec, order[:5])[0]) < 1e-12
    psi = hd.plus_state_tensor(spec).reshape(-1)
    full, d0 = hd.tt_truncate(psi, 12, order, 64)
    assert d0 < 1e-12 and abs(abs(np.vdot(full, psi)) - 1) < 1e-10
    cut, d1 = hd.tt_truncate(psi, 12, order, 2)
    assert d1 > 0 and abs(np.vdot(cut, psi)) < 1


@pytest.mark.parametrize("w,L", [(2, 3), (3, 3), (3, 4)])
def test_boundary_sweep_probabilities(w, L):
    """The sweep assigns to every forced outcome string the exact probability
    p_0(x), and its free samples follow p_0."""
    rng = np.random.default_rng(w * 10 + L)
    th_h = rng.uniform(-0.7, 0.7, (L - 1, w))
    th_v = rng.uniform(-0.7, 0.7, (L, w - 1))
    phi = rng.uniform(-0.7, 0.7, (L, w))
    spec = hd.lattice_spec(w, L, th_h, th_v, phi)
    p = hd.base_distribution(spec)
    n = w * L
    for _ in range(5):
        idx = int(rng.integers(1 << n))
        bits = np.array([(idx >> j) & 1 for j in range(n)]).reshape(L, w)
        out = hd.boundary_sweep(w, L, th_h, th_v, phi, outcomes=bits)
        assert abs(np.exp(out["logp"]) - p[idx]) < 1e-12
    out = hd.boundary_sweep(w, L, th_h, th_v, phi, rng=rng)
    idx = int((out["x"].reshape(-1) << np.arange(n)).sum())
    assert abs(np.exp(out["logp"]) - p[idx]) < 1e-12
    assert out["entropies"].shape == (L - 1, w - 1)


def test_boundary_sweep_clifford_entropy_is_integer():
    """CZ entanglers without vertex phases: stabiliser states, integer entropies."""
    w, L = 4, 6
    rng = np.random.default_rng(0)
    q = np.pi / 4
    out = hd.boundary_sweep(w, L, np.full((L - 1, w), q), np.full((L, w - 1), q),
                            np.zeros((L, w)), rng=rng)
    assert np.abs(out["entropies"] - np.round(out["entropies"])).max() < 1e-9


def test_rejection_samples():
    p = np.array([0.5, 0.25, 0.125, 0.125])
    assert hd.rejection_samples(p, p, 2) == np.inf
    assert hd.rejection_samples(p, np.full(4, 0.25), 2) < 1e3


@pytest.mark.parametrize("n", [8, 10, 14, 18, 20])
def test_graph_families(n):
    import networkx as nx

    rng = np.random.default_rng(n)
    gs = [hd.compact_square(n), hd.square_with_holes(n, rng), hd.heavy_hex_patch(n),
          hd.with_chords(hd.compact_square(n), n // 4, rng), hd.random_regular(n, 5, rng)]
    for g in gs:
        assert g.n == n and nx.is_connected(hd._nx(g)), g.name
    assert len(gs[3].edges) == len(gs[0].edges) + n // 4
    assert min(hd.compact_square(n).degree()) >= 2
    for m in (22, 24):
        assert nx.is_connected(hd._nx(hd.heavy_hex_patch(m)))


def test_analyse_runs_and_is_consistent():
    spec, rng = _spec(8, 11)
    out = hd.analyse(spec, rng)
    assert out["c_formula_err"] < 1e-12
    assert out["q0/tv_degree"][-1] < 1e-12
    assert out["q0.1/Z"] <= out["q0/Z"]
    assert out["S_bis"] <= out["S_bis_edge_bound"] + 1e-9
    assert out["learn_tv_M1000000"] < 0.1
