import numpy as np

from iqpgibbs import exact, graphs, circuit, sampling, learn


def _spec():
    return circuit.f_pi8(graphs.square(2, 4))  # n = 8, degree <= 3


def test_diagonal_inversion_from_exact_moments():
    spec = _spec()
    smp = sampling.ExactSampler(spec)
    rng = np.random.default_rng(0)
    q_true = rng.uniform(0.02, 0.15, spec.n)
    pq = smp.distribution(q_true)
    m1 = exact.moments_from_P(pq, spec.n)[0]
    c = learn.base_singletons(spec)
    q_hat, rho = learn.invert_diagonal(m1, c)
    assert np.max(np.abs(q_hat - q_true)) < 1e-12


def test_l1_minimiser_is_inversion():
    spec = _spec()
    c = learn.base_singletons(spec)
    rng = np.random.default_rng(1)
    q_true = rng.uniform(0.02, 0.15, spec.n)
    rho = 1 - 2 * q_true
    m1 = c * rho
    q_hat, _ = learn.invert_diagonal(m1, c)
    assert learn.l1_loss(q_hat, q_true) < 1e-12
    # any perturbation increases the L1 loss vs q_true
    pert = q_hat + 0.01
    assert learn.l1_loss(pert, q_true) > learn.l1_loss(q_hat, q_true)


def test_parameter_error_scales_as_sqrt_M():
    spec = _spec()
    smp = sampling.ExactSampler(spec)
    c = learn.base_singletons(spec)
    q_true = np.full(spec.n, 0.1)
    Ms = [2000, 8000, 32000, 128000]
    rmse = []
    for M in Ms:
        errs = []
        for seed in range(12):
            rng = np.random.default_rng(1000 + seed)
            x = smp.sample(q_true, M, rng)
            m1 = learn.empirical_singletons(x, spec.n)
            q_hat, _ = learn.invert_diagonal(m1, c)
            errs.append(np.sqrt(np.mean((q_hat - q_true) ** 2)))
        rmse.append(np.mean(errs))
    slope = np.polyfit(np.log(Ms), np.log(rmse), 1)[0]
    assert -0.62 < slope < -0.38  # expect -0.5


def test_hoeffding_ci_coverage():
    spec = _spec()
    smp = sampling.ExactSampler(spec)
    c = learn.base_singletons(spec)
    q_true = np.full(spec.n, 0.1)
    delta = 0.1
    M = 4000
    n_seeds = 300
    half, tv_bound, r = learn.diagonal_ci(M, spec.n, delta, c)
    covered = 0
    for seed in range(n_seeds):
        rng = np.random.default_rng(5000 + seed)
        x = smp.sample(q_true, M, rng)
        m1 = learn.empirical_singletons(x, spec.n)
        q_hat, _ = learn.invert_diagonal(m1, c)
        if np.all(np.abs(q_hat - q_true) <= half):
            covered += 1
    assert covered / n_seeds >= 1 - delta


def test_differential_invert_recovers_added_rho():
    spec = _spec()
    smp = sampling.ExactSampler(spec)
    # base run at q_dev, target run at q_tgt >= q_dev; recover added rho without c
    rng = np.random.default_rng(3)
    q_dev = rng.uniform(0.02, 0.08, spec.n)
    rho_added_true = rng.uniform(0.6, 0.95, spec.n)
    q_added = (1 - rho_added_true) / 2
    # compose flips: rho_tgt = rho_dev * rho_added
    rho_dev = 1 - 2 * q_dev
    rho_tgt = rho_dev * rho_added_true
    q_tgt = (1 - rho_tgt) / 2
    m_base = exact.moments_from_P(smp.distribution(q_dev), spec.n)[0]
    m_tgt = exact.moments_from_P(smp.distribution(q_tgt), spec.n)[0]
    rho_added, _, valid = learn.differential_invert(m_tgt, m_base)
    assert np.all(valid)
    assert np.max(np.abs(rho_added - rho_added_true)) < 1e-10


def test_lsq_inversion_recovers_q():
    spec = circuit.f_pi8(graphs.square(2, 4))
    smp = sampling.ExactSampler(spec)
    rng = np.random.default_rng(7)
    q_true = rng.uniform(0.03, 0.12, spec.n)
    pq = smp.distribution(q_true)
    subsets = [(j,) for j in range(spec.n)] + [(i, j) for i, j in spec.edges]
    ph = exact.fwht(pq)
    from iqpgibbs.conventions import subset_to_index
    mhat_S = [ph[subset_to_index(S)] for S in subsets]
    q_hat, rho = learn.invert_lsq(spec, subsets, mhat_S)
    assert np.max(np.abs(q_hat - q_true)) < 1e-8
