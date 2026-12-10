import numpy as np

from iqpgibbs import exact, graphs, latent, targets

G = graphs.square(3, 2)
N = 6


def test_target_distribution_and_coupling_round_trip():
    t = targets.ferro_aligned(G, 0.4, 0.2)
    P = t.distribution()
    assert abs(P.sum() - 1) < 1e-12 and np.all(P > 0)
    J = targets.couplings_from_distribution(P)
    assert np.max(np.abs(targets.distribution_from_couplings(J) - P)) < 1e-12
    # the recovered dictionary is the original one (pairwise target: no higher terms)
    K = t.coefficient_vector()
    assert np.max(np.abs(J[1:] - K[1:])) < 1e-10


def test_builders_and_sign_rule_check():
    rng = np.random.default_rng(0)
    assert targets.ferro_aligned(G, 0.4, 0.2).is_ferro_aligned()
    assert not targets.antiferro_aligned_field(G, 0.4, 0.2).is_ferro_aligned()
    assert not targets.random_sign_fields(G, 0.4, 0.2, rng).is_ferro_aligned()
    assert not targets.zero_field(G, 0.2).is_ferro_aligned()
    pl = targets.square_plaquettes(3, 2)
    assert pl == [(0, 1, 3, 4), (1, 2, 4, 5)]
    t3 = targets.with_plaquette_triples(targets.ferro_aligned(G, 0.4, 0.2), pl, 0.15)
    assert t3.order_counts() == {1: 6, 2: 7, 3: 8}
    t4 = targets.with_plaquette_quads(targets.ferro_aligned(G, 0.4, 0.2), pl, 0.3)
    assert t4.order_counts()[4] == 2
    code = targets.parity_code(G, pl, 1.0, 0.2)
    assert code.order_counts() == {1: 6, 4: 2}
    assert targets.non_edges_at_distance(G, 3) == [(0, 5), (2, 3)]


def test_block_latent_pmf_sampling_and_partitions():
    rng = np.random.default_rng(1)
    bl = latent.BlockLatent(N, latent.dimer_partition(G))
    assert bl.blocks == [(0, 1), (2, 5), (3, 4)] and bl.n_params == 9
    # default start equals the product latent q = 0.1
    assert np.max(np.abs(bl.pmf(bl.x0()) - exact.bernoulli(np.full(N, 0.1)))) < 1e-12
    x = bl.x0(rng)
    p = bl.pmf(x)
    assert abs(p.sum() - 1) < 1e-12
    # marginal of block (2,5) equals its block pmf (bit order: 2 -> pos 0, 5 -> pos 1)
    pb = bl.block_pmfs(x)[1]
    idx = np.arange(1 << N)
    key = ((idx >> 2) & 1) | (((idx >> 5) & 1) << 1)
    marg = np.array([p[key == s].sum() for s in range(4)])
    assert np.max(np.abs(marg - pb)) < 1e-12
    y = bl.sample(x, 200000, rng)
    emp = np.bincount(y, minlength=1 << N) / 200000
    assert np.max(np.abs(emp - p)) < 0.005
    assert latent.plaquette_partition(3, 4) == [(0, 1, 3, 4), (6, 7, 9, 10)]
    # output distribution = kernel * latent reproduces ExactSampler for a product latent
    from iqpgibbs import circuit, sampling
    spec = circuit.f_pi8(G)
    smp = sampling.ExactSampler(spec)
    q = rng.uniform(0, 0.2, N)
    pl = latent.ProductLatent(N)
    assert np.max(np.abs(latent.output_distribution(smp.P0, pl.pmf(q)) - smp.distribution(q))) < 1e-12
