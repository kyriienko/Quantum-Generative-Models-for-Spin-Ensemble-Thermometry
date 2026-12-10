"""Tests for iqpgibbs.spoof (E41 spoofers)."""

import numpy as np

from iqpgibbs import hardness as hd
from iqpgibbs import spoof as sp


def _model(n=10, seed=0, q=0.05, d=3):
    rng = np.random.default_rng(seed)
    g = hd.random_regular(n, d, rng)
    spec, _, _ = hd.disordered_spec(g, 0.2, rng)
    c = hd.spectrum(hd.base_distribution(spec))
    m = c * hd.thermal_factor(q, n)
    p = hd.project(hd.from_spectrum(m))
    return spec, hd.spectrum(p), p


def test_sample_subsets_orders_and_masks():
    rng = np.random.default_rng(0)
    n = 12
    pk = sp.order_weights(n, 0.2, kmax=5)
    assert pk[0] == 0 and pk[6:].sum() == 0 and abs(pk.sum() - 1) < 1e-12
    A, masks = sp.sample_subsets(n, pk, 2000, rng)
    k = A.sum(1)
    assert k.min() >= 1 and k.max() <= 5
    assert np.array_equal(hd.popcount(n)[masks], k)
    assert np.array_equal((masks[:, None] >> np.arange(n)) & 1, A.astype(int))


def test_mixture_parities_and_distribution():
    """Closed-form parities equal the spectrum of the exact distribution."""
    rng = np.random.default_rng(1)
    n, R = 10, 37
    mix = sp.ProductMixture(rng.uniform(-1, 1, (n, R)))
    P = mix.distribution(chunk_elems=1 << 12)
    assert abs(P.sum() - 1) < 1e-12 and P.min() >= 0
    spec = hd.spectrum(P)
    masks = rng.integers(1, 1 << n, size=50)
    A = ((masks[:, None] >> np.arange(n)) & 1).astype(bool)
    assert np.allclose(mix.parities(A), spec[masks], atol=1e-12)
    x = mix.sample(200000, rng)
    assert abs((1 - 2.0 * x[:, 3]).mean() - spec[1 << 3]) < 0.01


def test_marginal_matches_brute_force():
    _, m, p = _model()
    n = 10
    A = [7, 2, 5]
    marg = sp.marginal(lambda masks: m[masks], A)
    x = np.arange(1 << n)
    loc = sum(((x >> j) & 1) << t for t, j in enumerate(A))
    assert np.allclose(marg, np.bincount(loc, weights=p, minlength=8), atol=1e-12)


def test_bayesnet_full_parents_is_exact():
    _, m, p = _model(n=8)
    n = 8
    target = lambda masks: m[masks]
    net = sp.fit_bayesnet(n, target, list(range(n)), [n - 1])[n - 1]
    s = net.distribution()
    assert hd.tv(p, s) < 1e-9
    assert abs(net.cross_entropy - sp.entropy(p)) < 1e-9


def test_bayesnet_recovers_markov_chain_and_cross_entropy():
    """A distribution that is a chain is reproduced with one parent, and the
    cross-entropy from marginals equals H(p) + KL(p || net) in general."""
    rng = np.random.default_rng(3)
    n = 9
    x = np.arange(1 << n)
    p = np.full(1 << n, 0.5)
    for j in range(1, n):
        T = rng.uniform(0.1, 0.9, 2)  # P(x_j = 1 | x_{j-1})
        prev, cur = (x >> (j - 1)) & 1, (x >> j) & 1
        p = p * np.where(cur == 1, T[prev], 1 - T[prev])
    m = hd.spectrum(p)
    target = lambda masks: m[masks]
    net = sp.fit_bayesnet(n, target, list(range(n)), [1])[1]
    assert hd.tv(p, net.distribution()) < 1e-9
    assert [pa for pa in net.parents[1:]] == [[j - 1] for j in range(1, n)]

    _, m2, p2 = _model(n=10)
    target2 = lambda masks: m2[masks]
    nets = sp.fit_bayesnet(10, target2, sp.chow_liu_order(10, target2), [1, 3])
    for k, net in nets.items():
        s = net.distribution()
        assert abs(s.sum() - 1) < 1e-9
        kl = float((p2 * (np.log(p2) - np.log(s))).sum())
        assert abs(net.cross_entropy - (sp.entropy(p2) + kl)) < 1e-8
    assert nets[3].cross_entropy <= nets[1].cross_entropy + 1e-12
    xs = nets[3].sample(200000, rng)
    assert abs((1 - 2.0 * xs[:, 4]).mean() - m2[1 << 4]) < 0.01


def test_herding_bound_and_distance():
    """CF Theorem 1 invariant: truncated MMD^2 <= 4/t; the list stays far in TV."""
    _, m, p = _model(n=10)
    n = 10
    xs, hist = sp.herding(m, n, sigma2=n, k=4, steps=200)
    t = np.arange(1, len(hist) + 1)
    assert np.all(hist[:, 0] <= 4.0 / t + 1e-12)
    assert hist[-1, 1] < 0.02
    assert hd.tv(p, sp.list_distribution(xs, n)) > 0.5


def test_fit_mixture_lowers_parity_error():
    _, m, p = _model(n=10)
    n = 10
    target = lambda masks: m[masks]
    mix, trace = sp.fit_mixture(n, target, K_fit=4, R=200, steps=600, batch=512, seed=0)
    assert trace[-1, 1] < 0.1 * trace[0, 1]
    s = mix.distribution()
    sc = sp.score(p, s, n)
    indep = hd.project(hd.from_spectrum(hd._product_spectrum(m[[1 << j for j in range(n)]], n)))
    assert sc["tv"] < hd.tv(p, indep)
    w = hd.popcount(n)
    assert abs(sc["d2_by_order"].sum() - ((m - hd.spectrum(s)) ** 2).sum()) < 1e-10
    assert sp.mmd2_from_delta(sc["d2_by_order"], n, n) < 1e-4
    assert w.max() == n
