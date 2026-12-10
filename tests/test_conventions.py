import numpy as np

from iqpgibbs import conventions as conv


def test_subset_index_round_trip():
    n = 10
    for S in [(), (0,), (3,), (0, 1, 9), (2, 5, 7, 8), tuple(range(n))]:
        mask = conv.subset_to_index(S, n)
        assert conv.index_to_subset(mask) == tuple(sorted(S))


def test_subset_index_bit_positions():
    assert conv.subset_to_index([0]) == 1
    assert conv.subset_to_index([1]) == 2
    assert conv.subset_to_index([0, 2]) == 5
    assert conv.index_to_subset(0) == ()


def test_sign_convention():
    n = 4
    # chi_S(x) = (-1)^{popcount(x & S)}
    tab = conv.sign_table((0, 2), n)
    x = np.arange(1 << n)
    expected = 1 - 2 * (conv.popcount((x & 0b0101)) & 1)
    assert np.array_equal(tab, expected)
    assert tab[0] == 1  # empty intersection -> +1


def test_popcount_matches_python():
    x = np.arange(1 << 12)
    pc = conv.popcount(x)
    assert np.array_equal(pc, np.array([bin(int(v)).count("1") for v in x]))


def test_rw_adapter_cz_angle():
    assert np.isclose(conv.cz_as_zz_angle(), np.pi / 4)


def test_cz_local_identity_holds_numerically():
    # exp(i pi/4 ZZ) is proportional to CZ . (local phases)
    assert conv.cz_local_identity_residual() < 1e-12


def test_is_proportional():
    A = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    assert conv.is_proportional(A, np.exp(1j * 0.7) * A)
    assert not conv.is_proportional(A, A + np.array([[0, 0], [0, 1]]))
