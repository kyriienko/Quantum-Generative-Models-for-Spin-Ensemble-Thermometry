"""Baseline models of Fig. 3: transforms, exact MMD^2, normalisation of the networks."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from iqpgibbs import baselines, circuit, compare, exact, graphs, sampling  # noqa: E402


def _target(w=2, L=4, seed=0):
    g = graphs.square(w, L)
    spec = circuit.from_graph(g, np.pi / 8, np.pi / 8)
    q = np.random.default_rng(seed).uniform(0.02, 0.13, g.n)
    ex = sampling.ExactSampler(spec)
    return g, spec, q, ex


def test_fwht_and_kron():
    rng = np.random.default_rng(0)
    v = rng.normal(size=1 << 11)
    assert np.allclose(compare.fwht_np(v), exact.fwht(v))
    r = rng.uniform(0.2, 0.9, 6)
    k = compare.kron_ones(torch.as_tensor(r)).numpy()
    assert np.allclose(k, exact.fwht(exact.bernoulli((1 - r) / 2)))


def test_same_model_mmd_recovers_q():
    g, spec, q, ex = _target()
    c_all = exact.fwht(ex.base_distribution())
    m = exact.fwht(ex.distribution(q))
    w = compare.mmd_weights(g.n, compare.default_sigmas(g.n))
    qh, hist, _ = compare.mmd_same_model(c_all, m, w, steps=1500)
    assert hist[-1] < 1e-10
    assert np.abs(qh - q).max() < 2e-3


def test_iqp_ancilla_contains_target():
    g, spec, q, ex = _target()
    n = g.n
    S = compare.sign_matrix(n)
    ia = torch.as_tensor([a for a, b in spec.edges])
    ib = torch.as_tensor([b for a, b in spec.edges])
    m = compare.iqp_ancilla_moments(S, ia, ib, torch.as_tensor(np.array(spec.theta)),
                                    torch.as_tensor(np.array(spec.phi)),
                                    torch.as_tensor(np.arcsin(np.sqrt(q))))
    assert np.allclose(m.numpy(), exact.fwht(ex.distribution(q)), atol=1e-10)


def test_maxent_matches_reference():
    g, spec, q, ex = _target(2, 3)
    n = g.n
    m = exact.fwht(ex.distribution(q))
    p, _ = compare.pairwise_maxent(m, n)
    m1 = np.array([m[1 << j] for j in range(n)])
    m2 = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            m2[i, j] = m2[j, i] = m[(1 << i) | (1 << j)]
    assert np.allclose(p, baselines.pairwise_maxent(m1, m2, n), atol=1e-6)


@pytest.mark.parametrize("cls", [compare.MADE, compare.DiscreteFlow])
def test_networks_are_normalised(cls):
    torch.manual_seed(0)
    n = 8
    model = cls(n, hidden=32)
    for p in model.parameters():          # random weights, so the flow shifts are non-trivial
        torch.nn.init.normal_(p, std=0.7)
    assert abs(compare.full_distribution(model, n).sum() - 1) < 1e-5


def test_made_learns_small_target():
    g, spec, q, ex = _target()
    rng = np.random.default_rng(1)
    x = sampling.unpack_bits(ex.sample(q, 20000, rng), g.n)
    torch.manual_seed(0)
    model = compare.MADE(g.n, hidden=64)
    compare.train_nll(model, x, max_steps=3000)
    p, pm = ex.distribution(q), compare.full_distribution(model, g.n)
    assert np.sum(p * (np.log(p) - np.log(pm))) < 0.05
