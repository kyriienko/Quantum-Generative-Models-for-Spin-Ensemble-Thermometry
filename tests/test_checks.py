import numpy as np

from iqpgibbs import checks as ck
from iqpgibbs import hardness as hd
from iqpgibbs.circuit import IQPSpec


def _logical(n, rng):
    edges = tuple((i, (i + 1) % n) for i in range(n)) if n > 2 else ((0, 1),)
    edges = tuple(sorted((min(e), max(e)) for e in set(edges)))
    return IQPSpec(n=n, edges=edges, theta=tuple(rng.uniform(0.2, 0.7, len(edges))),
                   phi=tuple(rng.uniform(0.2, 0.7, n)))


def test_symmetry_space_matches_unit_parities():
    rng = np.random.default_rng(1)
    spec = _logical(4, rng)
    for r in (2, 3):
        terms, n = ck.repetition_terms(spec, r)
        p0 = ck.base_distribution(terms, n)
        K = ck.span(ck.symmetry_basis(terms, n))
        assert K == ck.unit_parities(p0)
        assert len(K) == 2 ** (n - spec.n)


def test_check_parities_with_thermal_input_direct():
    rng = np.random.default_rng(2)
    spec = _logical(3, rng)
    terms, n = ck.repetition_terms(spec, 3)
    q = rng.uniform(0.02, 0.2, n)
    P = ck.direct_thermal(terms, n, q)
    assert np.allclose(P, ck.thermal(ck.base_distribution(terms, n), q, n), atol=1e-12)
    m = hd.spectrum(P)
    for S in ck.span(ck.symmetry_basis(terms, n)):
        want = np.prod([1 - 2 * q[j] for j in range(n) if (S >> j) & 1])
        assert abs(m[S] - want) < 1e-12


def test_decoded_equals_logical_at_zero_temperature():
    rng = np.random.default_rng(3)
    spec = _logical(4, rng)
    pl = hd.base_distribution(spec)
    for r, mode in ((2, "detect"), (3, "detect"), (3, "majority")):
        terms, n = ck.repetition_terms(spec, r)
        kept, dec = ck.decode(ck.base_distribution(terms, n), n, ck.repetition_layout(4, r), "repetition", mode)
        assert abs(kept - 1) < 1e-12 and np.allclose(dec, pl, atol=1e-12)


def test_parity_blocks_and_global_parity():
    rng = np.random.default_rng(4)
    terms, n = ck.parity_block_terms(3, 4, rng)
    K = ck.span(ck.symmetry_basis(terms, n))
    assert K == ck.span([0b1111, 0b1111 << 4, 0b1111 << 8])
    assert K == ck.unit_parities(ck.base_distribution(terms, n))
    spec = _logical(5, rng)
    terms, n = ck.global_parity_terms(spec)
    assert ck.span(ck.symmetry_basis(terms, n)) == [0, (1 << n) - 1]
    # the first n bits follow the logical circuit
    _, dec = ck.decode(ck.base_distribution(terms, n), n, [list(range(n))], "parity")
    assert np.allclose(dec, hd.base_distribution(spec), atol=1e-12)


def test_flip_statistics_against_exact():
    rng = np.random.default_rng(5)
    lay = ck.repetition_layout(4, 2)
    q = rng.uniform(0.02, 0.1, 8)
    P = ck.thermal(np.eye(1, 256, 0)[0], q, 8)  # flips only
    kept, dec = ck.decode(P, 8, lay, "repetition", "detect")
    k2, res = ck.flip_statistics(q, lay, "repetition")
    assert abs(kept - k2) < 1e-12 and abs((1 - dec[0]) - res) < 1e-12
