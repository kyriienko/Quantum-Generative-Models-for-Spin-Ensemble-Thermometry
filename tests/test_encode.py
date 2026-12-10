import numpy as np

from iqpgibbs import encode


def test_decode_reversible_clean():
    code = encode.FlagCode(n_logical=6, r=3)
    rng = np.random.default_rng(0)
    logical = rng.integers(0, 2, size=(1000, 6))
    phys = code.encode(logical)
    assert phys.shape == (1000, 18)
    assert np.array_equal(code.decode(phys), logical)


def test_decode_corrects_single_error():
    code = encode.FlagCode(n_logical=4, r=3)
    logical = np.array([[1, 0, 1, 0]])
    phys = code.encode(logical).copy()
    # flip one physical qubit in each site -> majority still recovers
    for site in range(4):
        phys[0, code.physical_index(site, 1)] ^= 1
    assert np.array_equal(code.decode(phys), logical)


def test_p_fail_matches_formula_and_bound():
    for r in (3, 5):
        for p in (0.05, 0.1, 0.2):
            code = encode.FlagCode(n_logical=1, r=r)
            rng = np.random.default_rng(1)
            N = 400000
            logical = rng.integers(0, 2, size=(N, 1))
            phys = encode.apply_physical_noise(code.encode(logical), p, rng)
            dec = code.decode(phys)
            emp = float(np.mean(dec != logical))
            exact_pf = encode.p_fail_exact(r, p)
            assert abs(emp - exact_pf) < 0.004
            assert emp <= encode.rw_bound(r, p) + 1e-9


def test_flag_pair_product_reveals_rho_squared():
    code = encode.FlagCode(n_logical=3, r=3)
    p = 0.12
    rho = 1 - 2 * p
    rng = np.random.default_rng(2)
    N = 400000
    logical = rng.integers(0, 2, size=(N, 3))
    phys = encode.apply_physical_noise(code.encode(logical), p, rng)
    x = (phys * (1 << np.arange(code.n_physical))).sum(axis=1)
    est = encode.flag_pair_product(x, code, site=1, ka=0, kb=1)
    assert abs(est - rho ** 2) < 0.01


def test_estimate_physical_rho():
    code = encode.FlagCode(n_logical=4, r=3)
    # heterogeneous per-physical-qubit flip probabilities
    rng = np.random.default_rng(3)
    p = rng.uniform(0.05, 0.2, code.n_physical)
    rho_true = (1 - 2 * p).reshape(code.n_logical, code.r)
    N = 600000
    logical = rng.integers(0, 2, size=(N, code.n_logical))
    phys = encode.apply_physical_noise(code.encode(logical), p, rng)
    x = (phys * (1 << np.arange(code.n_physical))).sum(axis=1)
    rho_hat = encode.estimate_physical_rho(x, code)
    assert np.nanmax(np.abs(rho_hat - rho_true)) < 0.02


def test_decoded_distribution_matches_source():
    # encode a Bernoulli source, apply noise, decode -> marginals ~ source
    code = encode.FlagCode(n_logical=5, r=5)
    q = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
    p_phys = 0.08
    rng = np.random.default_rng(4)
    N = 300000
    logical = (rng.random((N, 5)) < q).astype(np.int64)
    phys = encode.apply_physical_noise(code.encode(logical), p_phys, rng)
    dec = code.decode(phys)
    q_dec = dec.mean(axis=0)
    # decode error is small (p_fail), so recovered marginals ~ source
    assert np.max(np.abs(q_dec - q)) < 0.02
