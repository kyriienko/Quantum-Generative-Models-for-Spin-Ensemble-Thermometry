"""Reading a register whose coupling graph has loops (4-qubit ring, 3x3 lattice)."""
import numpy as np
import pytest

from iqpgibbs import exact, graphs, molecular as mol
from iqpgibbs.sampling import ExactSampler

RING = ((0, 1), (1, 2), (2, 3), (0, 3))
J_RING = np.array([4.0, 7.5, 11.0, 5.5])            # Hz
R_RING = np.array([0.25, 0.10, 0.30, 0.15])
TIMES = np.linspace(3, 120, 30) * 1e-3


def _exact_singletons(edges, g, r, n, times):
    """Single-site averages from the full output distribution (no closed form used)."""
    out = []
    for t in times:
        p = ExactSampler(mol.deploy_spec(g, t, edges, n)).distribution((1 - r) / 2)
        m = exact.fwht(p)
        out.append([m[1 << j] for j in range(n)])
    return np.array(out)


def test_ring_formula_matches_exact_distribution():
    """m_j(t) = r_j cos(2 g_a t) cos(2 g_b t) on the ring, checked against brute force."""
    g = np.pi * J_RING
    m = _exact_singletons(RING, g, R_RING, 4, TIMES)
    assert np.allclose(m, mol.predict_singletons(R_RING, g, TIMES, RING, 4), atol=1e-12)
    # by hand for qubit 0: its edges are (0,1) and (0,3)
    hand = R_RING[0] * np.cos(2 * g[0] * TIMES) * np.cos(2 * g[3] * TIMES)
    assert np.allclose(m[:, 0], hand, atol=1e-12)


def test_ring_fit_from_exact_averages():
    g = np.pi * J_RING
    m = _exact_singletons(RING, g, R_RING, 4, TIMES)
    st = [mol.Setting(float(t), 10 ** 6, m[l]) for l, t in enumerate(TIMES)]
    fit = mol.fit_multitime(st, RING, 4, np.pi * 20.0, rng=np.random.default_rng(0))
    assert np.abs(fit.g / np.pi - J_RING).max() < 1e-3
    assert np.abs(fit.r - R_RING).max() < 1e-4


def test_ring_fit_from_samples():
    rng = np.random.default_rng(1)
    g = np.pi * J_RING
    M = 200_000
    st = []
    for t in TIMES:
        x = mol.sample_output(RING, g, R_RING, 4, t, M, rng)
        st.append(mol.Setting(float(t), M, mol.moments_from_samples(x, 4, RING)[0]))
    fit = mol.fit_multitime(st, RING, 4, np.pi * 20.0, rng=rng)
    assert fit.chi2_per_point < 2.0
    assert np.abs(fit.g / np.pi - J_RING).max() < 0.3


def test_lattice_start_is_close():
    """3x3 lattice, exact averages: the site-by-site start lands near the true couplings."""
    gr = graphs.square(3, 3)
    edges = tuple(tuple(sorted(e)) for e in gr.edges)
    rng = np.random.default_rng(3)
    J = rng.uniform(3.0, 12.0, len(edges))
    r = rng.uniform(0.05, 0.30, gr.n)
    m = mol.predict_singletons(r, np.pi * J, TIMES, edges, gr.n)
    st = [mol.Setting(float(t), 10 ** 6, m[l]) for l, t in enumerate(TIMES)]
    g0 = mol.init_by_site_fits(st, edges, gr.n, np.pi * 20.0, rng=rng)
    assert np.abs(g0 / np.pi - J).max() < 0.5
