import numpy as np

from iqpgibbs import exact, graphs, circuit, sampling, transfer


def _exact_marginal(pq, n, sites):
    out = {}
    for val in range(1 << len(sites)):
        mask = 0
        target = 0
        for i, s in enumerate(sites):
            mask |= 1 << s
            target |= ((val >> i) & 1) << s
        out[val] = pq[(np.arange(1 << n) & mask) == target].sum()
    return out


def test_log_prob_matches_exact():
    # full enumeration for n <= 16
    for (w, L, fam, seed) in [(3, 3, "gen", 1), (4, 4, "gen", 2), (3, 4, "pi8", 0)]:
        g = graphs.square(w, L)
        n = w * L
        spec = circuit.f_gen(g, seed=seed) if fam == "gen" else circuit.f_pi8(g)
        q = np.linspace(0.04, 0.14, n)
        pq = sampling.ExactSampler(spec).distribution(q)
        tf = transfer.StripTransfer(spec, w, L)
        assert np.max(np.abs(tf.prob(np.arange(1 << n), q) - pq)) < 1e-12
        lp = tf.log_prob(np.arange(1 << n), q)
        assert np.max(np.abs(np.exp(lp) - pq)) < 1e-12


def test_log_prob_matches_exact_n20_subset():
    # n = 20: spot-check a random subset of strings against exact
    w, L = 4, 5
    n = w * L
    spec = circuit.f_pi8(graphs.square(w, L))
    q = np.linspace(0.04, 0.14, n)
    pq = sampling.ExactSampler(spec).distribution(q)
    tf = transfer.StripTransfer(spec, w, L)
    rng = np.random.default_rng(0)
    xs = rng.integers(0, 1 << n, size=3000)
    assert np.max(np.abs(tf.prob(xs, q) - pq[xs])) < 1e-12


def test_block_marginal_matches_exact():
    w, L = 4, 4
    n = w * L
    spec = circuit.f_gen(graphs.square(w, L), seed=3)
    q = np.linspace(0.03, 0.15, n)
    pq = sampling.ExactSampler(spec).distribution(q)
    tf = transfer.StripTransfer(spec, w, L)
    for block in [[0, 1, w, w + 1], [5, 6, 9, 10], [0, 5, 10, 15]]:
        md = tf.marginal_block(block, q)
        exm = _exact_marginal(pq, n, block)
        assert abs(sum(md.values()) - 1.0) < 1e-10
        assert max(abs(md[v] - exm[v]) for v in exm) < 1e-12


def test_sampler_moments_within_5sigma():
    w, L = 3, 4
    n = w * L
    spec = circuit.f_gen(graphs.square(w, L), seed=4)
    q = np.full(n, 0.1)
    tf = transfer.StripTransfer(spec, w, L)
    smp_exact = sampling.ExactSampler(spec)
    rng = np.random.default_rng(0)
    M = 200000
    x = tf.sample(q, M, rng)
    s = sampling.unpack_signs(x, n)
    m1 = s.mean(axis=0)
    m1e = exact.moments_from_P(smp_exact.distribution(q), n)[0]
    assert np.max(np.abs(m1 - m1e)) < 5.0 / np.sqrt(M) + 0.002
    # a few pair moments too
    for (i, j) in [(0, 1), (0, 3), (2, 5)]:
        pe = exact.walsh_moment(smp_exact.distribution(q), (i, j))
        ps = float((s[:, i] * s[:, j]).mean())
        assert abs(ps - pe) < 5.0 / np.sqrt(M) + 0.003


def test_sampler_normalisation_small():
    # the sampler's empirical distribution matches exact in TV at small n
    w, L = 3, 3
    n = w * L
    spec = circuit.f_pi8(graphs.square(w, L))
    q = np.full(n, 0.12)
    tf = transfer.StripTransfer(spec, w, L)
    rng = np.random.default_rng(1)
    x = tf.sample(q, 200000, rng)
    from iqpgibbs import baselines
    p_emp = baselines.empirical_resample(x, n)
    assert exact.tv(p_emp, sampling.ExactSampler(spec).distribution(q)) < 0.03
