"""Stored data against fresh calculations.

The other tests check the package against exact enumeration. These check that numbers stored
in the repository, which the paper quotes, follow from their stored inputs: figure data
from the closed formulas, processor summaries from the measured averages.
"""
import math
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "hardware_runs"))

from iqpgibbs import circuit, graphs, sampling  # noqa: E402

DATA = os.path.join(ROOT, "figure_scripts", "data")
PHI = math.pi / 8


def load(name):
    return np.load(os.path.join(DATA, name + ".npz"), allow_pickle=False)


def test_visibility_is_the_closed_form():
    """fig4_visibility: the stored closed form is c_j = cos(2 phi) cos(2 theta)^degree on the 4 x 4 lattice,
    and the stored sampled averages agree with it to within sampling error."""
    d = load("fig4_visibility")
    g = graphs.square(4, 4)
    deg = np.bincount(np.array(g.edges).ravel(), minlength=g.n)
    for theta, c, m in zip(d["thetas"], d["c"], d["m"]):
        assert np.allclose(c, math.cos(2 * PHI) * np.cos(2 * theta) ** deg)
        assert np.abs(m - c).max() < 6 / math.sqrt(float(d["M"]))


@pytest.mark.parametrize("key,theta", [("pi8", math.pi / 8), ("pi16", math.pi / 16)])
def test_stored_tv_follows_from_stored_averages(key, theta):
    """fig2_tv: exact total variation distance and its two bounds, recomputed from the stored
    single-qubit averages of the training samples."""
    d, t = load("fig2_4x4_" + key), load("fig2_tv_4x4_" + key)
    spec = circuit.from_graph(graphs.square(4, 4), theta, PHI)
    ex = sampling.ExactSampler(spec)
    p = ex.distribution(d["q_true"])
    for k, m in enumerate(d["m_check"]):
        qh = np.clip(0.5 * (1 - m / d["c"]), 1e-4, 0.5)
        dq = np.abs(qh - d["q_true"])
        assert 0.5 * np.abs(p - ex.distribution(qh)).sum() == pytest.approx(t["tv"][k], rel=1e-9)
        assert (np.abs(d["c"]) * dq).max() == pytest.approx(t["lower"][k], rel=1e-9)
        assert dq.sum() == pytest.approx(t["upper"][k], rel=1e-9)
        assert t["lower"][k] <= t["tv"][k] <= t["upper"][k]


def test_stored_kl_follows_from_stored_averages():
    """fig2: the exact relative entropy of the 4 x 4 lattice at the stored training sizes."""
    d = load("fig2_4x4_pi8")
    spec = circuit.from_graph(graphs.square(4, 4), math.pi / 8, PHI)
    ex = sampling.ExactSampler(spec)
    p = ex.distribution(d["q_true"])
    for Mn, kl in zip(d["M_nll"], d["kl"]):
        m = d["m_check"][list(d["M_check"]).index(Mn)]
        qh = np.clip(0.5 * (1 - m / d["c"]), 1e-4, 0.5)
        assert float(np.sum(p * (np.log(p) - np.log(ex.distribution(qh))))) == pytest.approx(kl, rel=1e-9)


def test_processor_sweep_summary():
    """Rows of the table of angle sweeps, recomputed from the stored measured averages."""
    import analyse_sweeps as A
    rows = {r["arm"]: r for r in A.analyse(os.path.join(ROOT, "hardware_runs", "results", "batch14_chicago_n16_v2"))}
    assert rows["raw"]["gates_2q"] == 134 and rows["raw"]["labelling"]
    assert rows["raw"]["flip_s0"] == pytest.approx(0.110, abs=0.001)
    assert rows["raw"]["q_mean"] == pytest.approx(0.107, abs=0.001)
    assert rows["mitigated"]["flip_s0"] == pytest.approx(0.009, abs=0.001)
    rows = {r["arm"]: r for r in A.analyse(os.path.join(ROOT, "hardware_runs", "results", "batch15_chicago_n16_native"))}
    assert rows["raw"]["gates_2q"] == 46
    assert rows["raw"]["flip_s0"] == pytest.approx(0.036, abs=0.001)
