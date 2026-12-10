import numpy as np

from iqpgibbs import exact, graphs, circuit, sampling, learn, train


def test_reusable_base_gradient_unbiased_vs_finite_difference():
    # g_i estimates d/dq_i E_{x~p_q}[f(x)]; compare to exact finite difference.
    spec = circuit.f_pi8(graphs.square(2, 3))  # n = 6
    smp = sampling.ExactSampler(spec)
    n = spec.n
    rng = np.random.default_rng(0)
    # f = single Walsh character chi_T for a fixed subset T
    T = (0, 3)

    def f(x):
        s = sampling.unpack_signs(x, n)
        return np.prod([s[:, i] for i in T], axis=0)

    q = np.full(n, 0.15)
    # exact gradient of E[chi_T] = p_hat_0(T) * prod_{i in T} rho_i
    base_T = exact.walsh_moment(smp.P0, T)
    rho = 1 - 2 * q
    exact_grad = np.zeros(n)
    for i in range(n):
        if i in T:
            exact_grad[i] = base_T * np.prod([rho[k] for k in T]) * (-2.0 / rho[i])
    # Monte-Carlo estimator on reusable base samples
    z = smp.sample_base(400000, rng)
    g = train.reusable_base_gradient(f, z, q, n, rng)
    assert np.max(np.abs(g - exact_grad)) < 0.02


def test_fit_walsh_moments_converges_to_inversion():
    spec = circuit.f_pi8(graphs.square(2, 4))  # n = 8
    smp = sampling.ExactSampler(spec)
    rng = np.random.default_rng(1)
    q_true = rng.uniform(0.03, 0.12, spec.n)
    pq = smp.distribution(q_true)
    ph = exact.fwht(pq)
    from iqpgibbs.conventions import subset_to_index

    order = 2
    targets = {}
    import itertools

    for k in range(1, order + 1):
        for S in itertools.combinations(range(spec.n), k):
            targets[S] = ph[subset_to_index(S)]
    q_fit = train.fit_walsh_moments(spec, targets, order=order, lr=0.3, steps=4000)
    # should match the diagonal inversion (and the truth) closely
    assert np.max(np.abs(q_fit - q_true)) < 1e-3
