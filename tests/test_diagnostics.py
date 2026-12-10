import numpy as np

from iqpgibbs import exact, graphs, circuit, sampling, diagnostics


def _spec():
    return circuit.f_pi8(graphs.square(3, 4))  # n = 12


def test_markov_latent_distribution_valid_and_marginals():
    n = 8
    q = np.full(n, 0.15)
    P = sampling.markov_latent_distribution(q, stay=0.5, n=n)
    assert np.isclose(P.sum(), 1.0)
    # single-bit marginals are exactly q for uniform q
    m1 = exact.moments_from_P(P, n)[0]
    p1 = (1 - m1) / 2
    assert np.max(np.abs(p1 - q)) < 1e-12
    # nearest-neighbour correlation is present (pair moment != product)
    s_indep = sampling.markov_latent_distribution(q, stay=0.0, n=n)
    assert exact.tv(P, s_indep) > 0.05


def test_singles_vs_pairs_consistent_when_realizable():
    spec = _spec()
    smp = sampling.ExactSampler(spec)
    rng = np.random.default_rng(0)
    q = rng.uniform(0.03, 0.12, spec.n)
    x = smp.sample(q, 1000000, rng)
    d = diagnostics.singles_vs_pairs(spec, x)
    assert d["d2_max"] < 0.02  # pure sampling noise amplified by 1/base_ij
    assert d["q_singles_vs_pairs_max"] < 0.02


def test_singles_vs_pairs_flags_correlated_latents():
    spec = _spec()
    smp = sampling.ExactSampler(spec)
    n = spec.n
    q = np.full(n, 0.1)
    # correlated latents: p_data = p0 *xor B_corr
    Bcorr = sampling.markov_latent_distribution(q, stay=0.7, n=n)
    p_data = exact.xor_convolve(smp.P0, Bcorr)
    p_data = np.maximum(p_data, 0)
    p_data /= p_data.sum()
    rng = np.random.default_rng(1)
    x = rng.choice(len(p_data), size=1000000, p=p_data)
    d = diagnostics.singles_vs_pairs(spec, x)
    # the independent-flip model is misspecified -> D2 is large (realizable ~0.01)
    assert d["d2_max"] > 0.05
    assert d["q_singles_vs_pairs_max"] > 0.03


def test_witness_moments_predict_realizable():
    spec = _spec()
    smp = sampling.ExactSampler(spec)
    rng = np.random.default_rng(2)
    q = np.full(spec.n, 0.1)
    x = smp.sample(q, 300000, rng)
    subs = [tuple(e) for e in spec.edges[:5]]
    rows = diagnostics.witness_moments(spec, x, q, subs)
    assert all(r["abs_err"] < 0.01 for r in rows)


def test_accuracy_budget():
    b = diagnostics.accuracy_budget([0.1, 0.2], [0.11, 0.18], tv_p0_dev_vs_p0=0.05)
    assert np.isclose(b["param_l1"], 0.03)
    assert np.isclose(b["tv_bound"], 0.08)
