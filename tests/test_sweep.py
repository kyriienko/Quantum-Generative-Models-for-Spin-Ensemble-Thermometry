"""Site-by-site sweep on square lattices against brute force and the row transfer."""
import numpy as np
import pytest

from iqpgibbs import circuit, graphs, sampling, sweep, transfer


def _spec(w, L, seed):
    g = graphs.square(w, L)
    rng = np.random.default_rng(seed)
    return circuit.from_graph(g, rng.uniform(0.15, 0.7, len(g.edges)), rng.uniform(0.1, 0.6, g.n))


@pytest.mark.parametrize("w,L", [(1, 5), (2, 4), (3, 3), (3, 4), (4, 3)])
def test_log_prob_matches_exact(w, L):
    spec = _spec(w, L, 10 * w + L)
    n = spec.n
    rng = np.random.default_rng(1)
    q = rng.uniform(0.01, 0.3, n)
    pq = sampling.ExactSampler(spec).distribution(q)
    xs = np.arange(1 << n)
    bits = (xs[:, None] >> np.arange(n)) & 1
    lp = sweep.SquareSweep(spec, w, L).log_prob(bits, q)
    assert np.allclose(np.exp(lp), pq, atol=1e-12)
    assert abs(np.exp(lp).sum() - 1) < 1e-10


def test_log_prob_matches_row_transfer():
    w, L = 4, 6
    spec = _spec(w, L, 3)
    rng = np.random.default_rng(2)
    q = rng.uniform(0.01, 0.2, spec.n)
    xs = rng.integers(0, 1 << spec.n, size=200)
    bits = (xs[:, None] >> np.arange(spec.n)) & 1
    a = sweep.SquareSweep(spec, w, L).log_prob(bits, q)
    b = transfer.StripTransfer(spec, w, L).log_prob(xs, q)
    assert np.allclose(a, b, atol=1e-9)


@pytest.mark.parametrize("w,L", [(1, 4), (3, 3), (4, 3)])
def test_base_sampler_distribution(w, L):
    spec = _spec(w, L, 7 * w + L)
    n = spec.n
    M = 400_000
    z = sweep.SquareSweep(spec, w, L).sample_base(M, np.random.default_rng(5), batch=50_000)
    emp = np.bincount(sweep.pack(z), minlength=1 << n) / M
    p0 = sampling.ExactSampler(spec).base_distribution()
    tv = 0.5 * np.abs(emp - p0).sum()
    floor = 0.5 * np.sqrt(2 / np.pi) * np.sqrt(p0 * (1 - p0) / M).sum()   # expected TV of an exact sampler
    assert tv < 1.5 * floor + 1e-4


def test_sample_singletons_at_scale():
    """8 x 6 lattice: single-qubit averages of deployed samples follow m_j = c_j r_j."""
    from iqpgibbs import learn
    w, L = 8, 6
    spec = circuit.from_graph(graphs.square(w, L), np.pi / 16, np.pi / 8)
    rng = np.random.default_rng(11)
    q = rng.uniform(0.02, 0.13, spec.n)
    M = 40_000
    x = sweep.SquareSweep(spec, w, L).sample(q, M, rng)
    m = 1 - 2 * x.mean(axis=0)
    c = learn.base_singletons(spec)
    assert np.abs(m - c * (1 - 2 * q)).max() < 5 / np.sqrt(M)
