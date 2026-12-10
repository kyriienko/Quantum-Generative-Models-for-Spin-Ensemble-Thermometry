"""Closed-form circuit learning from pair ratios, and physical inputs as a parameter sweep."""
import numpy as np
import pytest

from iqpgibbs import circuit, graphs, learn, sampling
from iqpgibbs.graphs import _mk


def _tree_spec(seed=0):
    # branched tree on 9 qubits, heterogeneous angles, no vertex phases
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (2, 6), (3, 7), (7, 8)]
    g = _mk(edges, 9, "tree9")
    rng = np.random.default_rng(seed)
    theta = rng.uniform(np.pi / 14, np.pi / 8, len(g.edges))
    return circuit.from_graph(g, theta, 0.0), rng


def test_pair_ratio_recovers_graph_angles_and_occupations():
    spec, rng = _tree_spec()
    q = rng.uniform(0.03, 0.12, spec.n)
    x = sampling.ExactSampler(spec).sample(q, 400_000, rng)
    out = learn.learn_circuit_from_pairs(x, spec.n)
    assert set(out["edges"]) == {tuple(sorted(e)) for e in spec.edges}
    true = {tuple(sorted(e)): abs(t) for e, t in zip(spec.edges, spec.theta)}
    err = np.array([th - true[e] for e, th in zip(out["edges"], out["theta"])])
    assert np.all(np.abs(err) < 5 * out["theta_se"] + 1e-3)
    assert np.max(np.abs(err)) < 0.02
    assert np.max(np.abs(out["q"] - q)) < 0.02


def test_pair_ratio_is_blind_to_flip_noise():
    spec, rng = _tree_spec(1)
    smp = sampling.ExactSampler(spec)
    R_lo, _ = learn.pair_ratio_table(smp.sample(np.full(spec.n, 0.02), 400_000, rng), spec.n)
    R_hi, se = learn.pair_ratio_table(smp.sample(np.full(spec.n, 0.15), 400_000, rng), spec.n)
    for (a, b), t in zip(spec.edges, spec.theta):
        exact = 1.0 / np.cos(2 * t) ** 2
        assert abs(R_lo[a, b] - exact) < 0.05
        assert abs(R_hi[a, b] - exact) < 6 * se[a, b] + 0.02


def test_parameterized_inputs_match_exact_distribution():
    pytest.importorskip("qiskit_aer")
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
    from iqpgibbs.backends.ibm_backend import IBMBackend
    spec = circuit.from_graph(graphs.square(2, 2), np.pi / 8, 0.0)
    n = spec.n
    be = IBMBackend(sampler=AerSamplerV2(seed=3), backend=None)
    y = np.array([[0, 0, 0, 0], [1, 0, 1, 0], [1, 1, 1, 1]])
    out = be.run_parameterized(spec, y, 40_000)
    P0 = sampling.ExactSampler(spec).base_distribution()
    for k, row in enumerate(y):
        key = int(sum(int(b) << i for i, b in enumerate(row)))
        emp = np.bincount(out[k] ^ key, minlength=1 << n) / out.shape[1]
        assert 0.5 * np.abs(emp - P0).sum() < 0.03
