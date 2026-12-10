import numpy as np

from iqpgibbs import exact, graphs, circuit, sampling, baselines


def test_uniform_valid():
    p = baselines.uniform(5)
    assert np.isclose(p.sum(), 1.0)
    assert np.allclose(p, 1.0 / 32)


def test_independent_matches_singletons():
    spec = circuit.f_pi8(graphs.square(2, 3))
    smp = sampling.ExactSampler(spec)
    q = np.full(spec.n, 0.1)
    pq = smp.distribution(q)
    m1 = exact.moments_from_P(pq, spec.n)[0]
    p_ind = baselines.independent_from_moments(m1)
    m1_ind = exact.moments_from_P(p_ind, spec.n)[0]
    assert np.max(np.abs(m1_ind - m1)) < 1e-12


def test_pairwise_maxent_reproduces_moments():
    spec = circuit.f_pi8(graphs.square(2, 3))  # n = 6
    smp = sampling.ExactSampler(spec)
    q = np.full(spec.n, 0.12)
    pq = smp.distribution(q)
    m1, m2 = exact.moments_from_P(pq, spec.n)
    p = baselines.pairwise_maxent(m1, m2, spec.n)
    assert np.isclose(p.sum(), 1.0)
    m1f, m2f = exact.moments_from_P(p, spec.n)
    assert np.max(np.abs(m1f - m1)) < 1e-4
    for i in range(spec.n):
        for j in range(i + 1, spec.n):
            assert abs(m2f[i, j] - m2[i, j]) < 1e-4


def test_fourier_truncation_is_valid_distribution():
    spec = circuit.f_pi8(graphs.square(2, 3))
    q = np.full(spec.n, 0.1)
    for ell in (2, 4):
        p = baselines.fourier_truncation(spec, q, ell)
        assert np.isclose(p.sum(), 1.0)
        assert (p >= -1e-15).all()
        tv = exact.tv(p, sampling.ExactSampler(spec).distribution(q))
        assert 0.0 <= tv <= 1.0


def test_fourier_truncation_full_order_matches_exact():
    # keeping all weights up to n reconstructs p_q exactly (no projection needed)
    spec = circuit.f_pi8(graphs.square(2, 3))
    q = np.full(spec.n, 0.1)
    p = baselines.fourier_truncation(spec, q, spec.n, project=False)
    ref = sampling.ExactSampler(spec).distribution(q)
    assert np.max(np.abs(p - ref)) < 1e-12


def test_empirical_resample():
    spec = circuit.f_pi8(graphs.square(2, 2))
    smp = sampling.ExactSampler(spec)
    rng = np.random.default_rng(0)
    x = smp.sample(np.full(spec.n, 0.1), 50000, rng)
    p = baselines.empirical_resample(x, spec.n)
    assert np.isclose(p.sum(), 1.0)
    assert exact.tv(p, smp.distribution(np.full(spec.n, 0.1))) < 0.05
