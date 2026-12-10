import numpy as np

from iqpgibbs import exact, graphs, circuit, sampling


def test_pack_unpack_round_trip():
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, size=(50, 7))
    s = sampling.pack_bits(bits)
    assert np.array_equal(sampling.unpack_bits(s, 7), bits)
    assert np.array_equal(sampling.unpack_signs(s, 7), 1 - 2 * bits)


def test_deploy_is_xor():
    z = np.array([0b101, 0b010])
    y = np.array([0b001, 0b010])
    assert np.array_equal(sampling.deploy(z, y), np.array([0b100, 0b000]))


def test_distribution_matches_xor_convolve():
    spec = circuit.f_pi8(graphs.square(2, 3))
    smp = sampling.ExactSampler(spec)
    q = np.linspace(0.05, 0.2, spec.n)
    pq = smp.distribution(q)
    ref = exact.xor_convolve(smp.P0, exact.bernoulli(q))
    ref = np.maximum(ref, 0) / ref.sum()
    assert np.max(np.abs(pq - ref)) < 1e-12
    assert np.isclose(pq.sum(), 1.0)


def test_empirical_moments_match_exact_within_5sigma():
    spec = circuit.f_pi8(graphs.square(2, 3))
    smp = sampling.ExactSampler(spec)
    q = np.full(spec.n, 0.1)
    rng = np.random.default_rng(1)
    M = 200000
    x = smp.sample(q, M, rng)
    s = sampling.unpack_signs(x, spec.n)
    mhat = s.mean(axis=0)
    pq = smp.distribution(q)
    mexact = exact.moments_from_P(pq, spec.n)[0]
    sigma = 1.0 / np.sqrt(M)
    assert np.all(np.abs(mhat - mexact) < 5 * sigma)


def test_prepared_and_postprocessed_agree_in_distribution():
    # [U, X] = 0 : prepared and post-processed sampling have the same law.
    spec = circuit.f_pi8(graphs.square(2, 3))
    smp = sampling.ExactSampler(spec)
    q = np.full(spec.n, 0.12)
    rng = np.random.default_rng(2)
    M = 300000
    xa = smp.sample(q, M, rng, prepared=False)
    xb = smp.sample(q, M, rng, prepared=True)
    ma = sampling.unpack_signs(xa, spec.n).mean(axis=0)
    mb = sampling.unpack_signs(xb, spec.n).mean(axis=0)
    assert np.all(np.abs(ma - mb) < 0.02)
