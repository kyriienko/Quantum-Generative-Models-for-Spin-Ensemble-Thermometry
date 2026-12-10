import numpy as np
import pytest

from iqpgibbs import exact
from iqpgibbs import graphs, circuit


def test_fwht_involution():
    rng = np.random.default_rng(0)
    for n in range(1, 11):
        v = rng.standard_normal(1 << n)
        assert np.allclose(exact.fwht(exact.fwht(v)), (1 << n) * v, atol=1e-10)


def test_p0_sums_to_one():
    g = graphs.square(3, 4)
    spec = circuit.f_gen(g, seed=2)
    P = exact.p0(spec.edges, spec.theta, spec.phi, n=spec.n)
    assert np.isclose(P.sum(), 1.0, atol=1e-12)
    assert (P >= -1e-15).all()


def test_xor_convolve_equals_direct_mixture():
    # xor_convolve(p_0, B_q) == direct gate-by-gate mixture, n <= 10
    rng = np.random.default_rng(5)
    g = graphs.random_sparse(8, 10, seed=1)
    theta = rng.uniform(0.1, 0.5, len(g.edges))
    q = rng.uniform(0.05, 0.3, g.n)
    P0 = exact.kernel(list(g.edges), theta, g.n, 0)
    conv_mix = exact.xor_convolve(P0, exact.bernoulli(q))
    direct = exact.direct_mixture(list(g.edges), theta, g.n, 0, q)
    assert np.max(np.abs(conv_mix - direct)) < 1e-12


def test_guard_raises_above_26():
    with pytest.raises(exact.ExactSizeError):
        exact.p0([(0, 1)], [0.1], phi=None, n=27)


def test_walsh_moment_matches_moments_from_P():
    g = graphs.square(3, 3)
    spec = circuit.f_gen(g, seed=7)
    P = exact.p0(spec.edges, spec.theta, spec.phi, n=spec.n)
    m1, m2 = exact.moments_from_P(P, spec.n)
    for j in range(spec.n):
        assert np.isclose(m1[j], exact.walsh_moment(P, (j,)), atol=1e-12)
    for i in range(spec.n):
        for j in range(i + 1, spec.n):
            assert np.isclose(m2[i, j], exact.walsh_moment(P, (i, j)), atol=1e-12)


def test_chi2_and_tv_consistency():
    g = graphs.square(2, 3)
    spec = circuit.f_pi8(g)
    P = exact.p0(spec.edges, spec.theta, spec.phi, n=spec.n)
    unif = np.full(1 << spec.n, 1.0 / (1 << spec.n))
    # chi2(p || Unif) via Fourier == sum (p-u)^2 / u
    assert np.isclose(exact.chi2(P), exact.chi2(P, unif), atol=1e-12)
    # Pinsker-style Appendix A sanity: TV <= 0.5 sqrt(chi2)
    assert exact.tv(P, unif) <= 0.5 * np.sqrt(exact.chi2(P)) + 1e-12


def test_fourier_profile_sums_to_chi2_plus_one():
    g = graphs.square(2, 4)
    spec = circuit.f_gen(g, seed=3)
    P = exact.p0(spec.edges, spec.theta, spec.phi, n=spec.n)
    prof = exact.fourier_profile(P, spec.n)
    assert np.isclose(prof[0], 1.0, atol=1e-12)  # p_hat(empty)^2 = 1
    assert np.isclose(prof[1:].sum(), exact.chi2(P), atol=1e-12)


# --- legacy identities (port fidelity) -------------------------------------
def _legacy_setup():
    rng = np.random.default_rng(77)
    edges = list(graphs.petersen().edges)
    theta = rng.choice([-1, 1], len(edges)) * np.pi / 8
    n, m = 8, 2
    p = rng.uniform(0.08, 0.25, n)
    return rng, edges, theta, n, m, p


def test_legacy_exact_identities_below_1e12():
    rng, edges, theta, n, m, p = _legacy_setup()
    Q = exact.kernel(edges, theta, n, m)
    P = exact.convolve(Q, p)
    c = exact.coefficients(edges, theta, n)
    m1, m2 = exact.moments(P, n)
    ratios = m2 / np.outer(m1, m1)
    true = {(i, j) for i, j in edges if j < n}

    errors = {
        "direct_mixed_state_vs_convolution": float(
            np.max(np.abs(P - exact.direct_mixture(edges, theta, n, m, p)))
        ),
        "singleton_formula": float(np.max(np.abs(m1 - c * (1 - 2 * p)))),
        "pair_formula": float(
            max(
                abs(ratios[i, j] - (2 if (i, j) in true else 1))
                for i in range(n)
                for j in range(i + 1, n)
            )
        ),
        "ancilla_random_rotation_channel": float(
            np.max(np.abs(P - exact.ancilla_channel(edges, theta, n, m, p)))
        ),
        "ancilla_only_edge_invisible": float(
            np.max(np.abs(Q - exact.kernel(edges + [(8, 9)], np.r_[theta, 0.239], n, m)))
        ),
    }
    readout = np.linspace(0.01, 0.09, n)
    Pr = exact.convolve(P, readout)
    r1, r2 = exact.moments(Pr, n)
    errors["readout_ratio_cancellation"] = float(
        max(
            abs(r2[i, j] / (r1[i] * r1[j]) - ratios[i, j])
            for i in range(n)
            for j in range(i + 1, n)
        )
    )
    target = 0.5 * (1 - (1 - 2 * p) * 0.6)
    errors["classical_noise_increasing_intervention"] = float(
        np.max(np.abs(exact.convolve(P, np.full(n, 0.2)) - exact.convolve(Q, target)))
    )
    assert max(errors.values()) < 1e-12, errors
