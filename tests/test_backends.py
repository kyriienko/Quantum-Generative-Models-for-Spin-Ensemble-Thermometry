import numpy as np
import pytest

from iqpgibbs import exact, graphs, circuit, sampling
from iqpgibbs.backends import NumpyBackend


def _dist_from_samples(x, n):
    from iqpgibbs import baselines
    return baselines.empirical_resample(x, n)


def test_numpy_backend_base_matches_exact_chi2():
    spec = circuit.f_pi8(graphs.square(3, 3))  # n = 9
    n = spec.n
    be = NumpyBackend()
    rng = np.random.default_rng(0)
    M = 300000
    x = be.run(spec, M, inputs_y=None, rng=rng)
    p_emp = _dist_from_samples(x, n)
    p0 = sampling.ExactSampler(spec).base_distribution()
    # chi-square goodness of fit: sum (obs-exp)^2/exp ~ chi2_{2^n-1}
    obs = np.bincount(x, minlength=1 << n)
    exp = p0 * M
    mask = exp > 5
    chi2 = np.sum((obs[mask] - exp[mask]) ** 2 / exp[mask])
    dof = mask.sum() - 1
    assert chi2 < dof + 5 * np.sqrt(2 * dof)  # within 5 sigma of the mean dof
    assert exact.tv(p_emp, p0) < 0.02


def test_numpy_backend_deployed_matches_distribution():
    spec = circuit.f_pi8(graphs.square(3, 3))
    n = spec.n
    be = NumpyBackend()
    rng = np.random.default_rng(1)
    q = np.full(n, 0.1)
    # per-shot inputs y ~ Bernoulli(q) -> deployed p_q
    M = 300000
    y = (rng.random((M, n)) < q).astype(np.int64)
    x = be.run(spec, M, inputs_y=y, rng=rng)
    p_emp = _dist_from_samples(x, n)
    pq = sampling.ExactSampler(spec).distribution(q)
    assert exact.tv(p_emp, pq) < 0.02


# --- Aer-dependent tests -----------------------------------------------------
aer = pytest.importorskip("qiskit_aer")


def test_aer_noiseless_matches_numpy_moments():
    from iqpgibbs.backends import AerBackend
    spec = circuit.f_gen(graphs.square(3, 3), seed=1)
    n = spec.n
    rng = np.random.default_rng(2)
    M = 80000
    xa = AerBackend(seed=1).run(spec, M, inputs_y=None, rng=rng)
    xn = NumpyBackend().run(spec, M, inputs_y=None, rng=np.random.default_rng(3))
    ma = sampling.unpack_signs(xa, n).mean(axis=0)
    mn = sampling.unpack_signs(xn, n).mean(axis=0)
    assert np.max(np.abs(ma - mn)) < 6.0 / np.sqrt(M) + 0.005


def test_aer_readout_equals_classical_flips_moments():
    from iqpgibbs.backends import AerBackend
    spec = circuit.f_pi8(graphs.square(3, 3))
    n = spec.n
    p_ro = 0.05
    M = 120000
    # Aer with readout error
    xa = AerBackend(readout=p_ro, seed=2).run(spec, M, inputs_y=None,
                                              rng=np.random.default_rng(4))
    # numpy base samples + classical readout flips
    rng = np.random.default_rng(5)
    xn = NumpyBackend().run(spec, M, inputs_y=None, rng=rng)
    flips = (rng.random((M, n)) < p_ro).astype(np.int64)
    xn = xn ^ (flips * (1 << np.arange(n))).sum(axis=1)
    ma = sampling.unpack_signs(xa, n).mean(axis=0)
    mn = sampling.unpack_signs(xn, n).mean(axis=0)
    assert np.max(np.abs(ma - mn)) < 6.0 / np.sqrt(M) + 0.006
    # readout flips attenuate singletons by (1-2 p_ro)
    m_clean = sampling.unpack_signs(
        NumpyBackend().run(spec, M, rng=np.random.default_rng(6)), n).mean(axis=0)
    assert np.allclose(ma, m_clean * (1 - 2 * p_ro), atol=0.02)
