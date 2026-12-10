import numpy as np

from iqpgibbs import fit, graphs, latent, membership, sampling, targets

G = graphs.square(3, 2)
N = 6
MASK = (0, 2, 4)
Q = np.array([0.07, 0.04, 0.07, 0.06, 0.05, 0.09])


def realizable():
    spec = fit.pi8_mask_family(G, MASK).spec(np.zeros(0))
    smp = sampling.ExactSampler(spec)
    return smp, smp.distribution(Q)


def test_realizable_control_refits_exactly_and_deconvolves():
    rng = np.random.default_rng(0)
    smp, P = realizable()
    lat = latent.ProductLatent(N)
    f = fit.fit_pi8_masks(P, G, lat, rng, masks=[MASK])
    assert f["tv"] < 1e-6
    assert np.max(np.abs(np.array(f["latent"]["q"]) - Q)) < 1e-3
    d = fit.deconvolution_test(P, smp.P0)
    assert d["feasible"] and d["support_violation"] < 1e-9
    d2 = fit.deconvolution_test(targets.ferro_aligned(G, 0.4, 0.2).distribution(), smp.P0)
    assert not d2["feasible"] and d2["latent_min"] < -0.01


def test_maxent_and_truncation_baselines():
    t = targets.ferro_aligned(G, 0.4, 0.2)
    P = t.distribution()
    bl = fit.baselines_table(P, G, N)
    assert bl["maxent_graph_pairs"] < 1e-6 and bl["maxent_all_pairs"] < 1e-6
    assert bl["independent"] > 0.1
    # truncation at full order is the identity; lower orders only lose accuracy
    assert fit.tv(fit.walsh_truncation(P, N, N), P) < 1e-12
    assert bl["walsh_trunc_2"] >= bl["walsh_trunc_3"] - 1e-12


def test_free_fit_hosts_ferro_but_not_antiferro():
    rng = np.random.default_rng(2)
    lat = latent.ProductLatent(N)
    fam = fit.CircuitFamily(G, "free")
    P = targets.ferro_aligned(G, 0.4, 0.2).distribution()
    f = fit.fit_tv(P, fam, lat, rng, restarts=2, maxiter=200)
    assert f["tv"] < 0.06
    Pa = targets.antiferro_aligned_field(G, 0.4, 0.2).distribution()
    fa = fit.fit_tv(Pa, fam, lat, rng, restarts=2, maxiter=200)
    indep = fit.tv(Pa, fit.independent_fit(Pa, N))
    assert fa["tv"] > indep - 0.03  # no better than independent bits (D3)


def test_minimal_dictionary_monotone_and_complete():
    _, P = realizable()
    md = fit.minimal_dictionary(P, N, eps_list=(0.05, 0.02), batch=6)
    tvs = [r["tv"] for r in md["trace"]]
    assert md["by_eps"]["0.05"]["n_terms"] <= md["by_eps"]["0.02"]["n_terms"]
    assert tvs[-1] <= 0.02


def test_membership_tests_from_exact_moments():
    smp, P = realizable()
    m1, m2 = membership.exact_low_order(P, N)
    rho = 1e-9
    assert membership.sign_test(m1, m2, rho)["n_violations"] == 0
    assert membership.warmth_test(m1, m2, G, rho)["passes"]
    R, sig, inf = membership.ratio_matrix(m1, m2, rho)
    lat = membership.ratio_lattice_test(R, sig + 1e-6, inf, tol=1.0)
    assert lat["fraction_on_lattice"] == 1.0
    prop = membership.propose_graph(m1, m2, rho)
    assert set(G.edges) <= set(prop["edges"])
    Pa = targets.antiferro_aligned_field(G, 0.4, 0.2).distribution()
    m1a, m2a = membership.exact_low_order(Pa, N)
    assert membership.sign_test(m1a, m2a, rho)["n_violations"] >= 5
    # triple consistency of the true circuit on exact moments is perfect
    triples = [(0, 1, 2), (0, 1, 3), (1, 4, 5), (0, 2, 4)]
    m3 = membership.exact_triples(P, N, triples)
    tc = membership.triple_consistency(smp.spec, m1, m3, triples, 1e-9, 1e-9)
    assert tc["max_abs_z"] < 1e-3


def test_deconvolution_lp_completion_on_kernel_zero_set():
    # pi/8 kernels on square patches have exact spectral zeros (3x3 with mask (0,2):
    # ten of 512); the zero-filled latent can be negative although the target is in
    # the family, and the LP completion must recover feasibility while still
    # rejecting an out-of-family target
    g = graphs.square(3, 3)
    spec = fit.pi8_mask_family(g, (0, 2)).spec(np.zeros(0))
    smp = sampling.ExactSampler(spec)
    d = fit.deconvolution_test(smp.distribution(np.linspace(0.05, 0.14, g.n)), smp.P0)
    assert d["n_kernel_zeros"] == 10 and d["lp_completion"]
    assert d["feasible"] and d["support_violation"] < 1e-9
    d2 = fit.deconvolution_test(targets.ferro_aligned(g, 0.4, 0.2).distribution(), smp.P0)
    assert not d2["feasible"] and d2["max_excess_over_warmth"] > 0.01



def test_pi8_pair_ratios_match_ratio_theorem():
    # closed-form ratio matrix of a candidate (E', A') against the exact moments
    from iqpgibbs import moments
    for g, mask in ((graphs.square(3, 2), (0, 2, 4)), (graphs.square(3, 3), (0, 2, 4, 8))):
        spec = membership.pi8_spec_from(g.n, g.edges, mask)
        adj = np.zeros((g.n, g.n), dtype=int)
        for j, k in g.edges:
            adj[j, k] = adj[k, j] = 1
        marks = np.array([1 if j in mask else 0 for j in range(g.n)])
        R = membership.pi8_pair_ratios(adj, marks)
        assert np.max(np.abs(R - moments.pair_ratio_matrix(spec))) < 1e-10


def test_structure_search_recovers_geometry_from_exact_moments():
    rho = 1e-6
    # ladder: exact recovery
    g = graphs.square(3, 2)
    spec = membership.pi8_spec_from(g.n, g.edges, (0, 2, 4))
    P = sampling.ExactSampler(spec).distribution(np.linspace(0.03, 0.12, g.n))
    m1, m2 = membership.exact_low_order(P, g.n)
    prop = membership.propose_graph(m1, m2, rho, M=1.0 / rho ** 2, rng=np.random.default_rng(0))
    assert membership.edge_recovery(prop["edges"], g.edges)["exact"]
    assert prop["chi2_per_pair"] < 1e-6
    assert membership.lattice_test(m1, m2, rho)["fraction_on_lattice"] == 1.0
    # 3x3 patch: the pair level has exact degeneracies (H13), so demand pair-level
    # equivalence of the found structure and full recall of the true edges
    g = graphs.square(3, 3)
    spec = membership.pi8_spec_from(g.n, g.edges, (0, 2, 4, 8))
    P = sampling.ExactSampler(spec).distribution(np.linspace(0.03, 0.12, g.n))
    m1, m2 = membership.exact_low_order(P, g.n)
    prop = membership.propose_graph(m1, m2, rho, M=1.0 / rho ** 2, rng=np.random.default_rng(0),
                                    restarts=3, n_anneal=30000)
    rec = membership.edge_recovery(prop["edges"], g.edges)
    assert prop["chi2_per_pair"] < 1e-6, (prop["chi2_per_pair"], rec)
    assert rec["recall"] == 1.0, rec


def test_structure_search_from_finite_samples():
    g = graphs.square(3, 2)
    mask = (0, 2, 4)
    spec = membership.pi8_spec_from(g.n, g.edges, mask)
    P = sampling.ExactSampler(spec).distribution(np.full(g.n, 0.08))
    rng = np.random.default_rng(1)
    M = 10 ** 6
    P_emp = rng.multinomial(M, P) / M
    m1, m2 = membership.exact_low_order(P_emp, g.n)
    rho = membership.hoeffding(M, 15)
    prop = membership.propose_graph(m1, m2, rho, M=M, rng=rng)
    rec = membership.edge_recovery(prop["edges"], g.edges)
    assert rec["recall"] == 1.0 and rec["false"] <= 1
    assert prop["chi2_per_pair"] < 3.0


def test_geometry_fit_and_sample_fit():
    g = graphs.square(3, 2)
    P = targets.ferro_aligned(g, 0.4, 0.1).distribution()
    rng = np.random.default_rng(3)
    M = 200000
    P_tr = rng.multinomial(int(0.8 * M), P) / (0.8 * M)
    P_ho = rng.multinomial(int(0.2 * M), P) / (0.2 * M)
    m1, m2 = membership.exact_low_order(P_tr, g.n)
    prop = membership.propose_graph(m1, m2, membership.hoeffding(int(0.8 * M), 15), mode="free")
    assert set(g.edges) <= set(prop["edges"])
    gf = fit.geometry_fit(P_tr, P_ho, g.n, prop["edges"], rng, theta_init=prop["theta"],
                          restarts=1, maxiter=150)
    chosen = gf[gf["chosen"]]
    assert fit.tv(chosen["model"], P) < 0.08
    assert fit.mean_log_likelihood(chosen["model"], P_ho) <= 0.0
