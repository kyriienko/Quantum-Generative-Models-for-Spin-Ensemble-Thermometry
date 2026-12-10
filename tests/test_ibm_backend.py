import numpy as np
import pytest

from iqpgibbs import circuit, exact, graphs, learn, sampling
from iqpgibbs.backends.qiskit_common import build_circuit, physical_subgraph

qiskit = pytest.importorskip("qiskit")
qiskit_aer = pytest.importorskip("qiskit_aer")


def _ideal_backend(spec, **kw):
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
    from iqpgibbs.backends.ibm_backend import IBMBackend
    sim = AerSimulator(seed_simulator=1)
    return IBMBackend(sampler=AerSamplerV2(options={"backend_options": {"seed_simulator": 1}}),
                      backend=sim, **kw)


def test_ibm_backend_ideal_base_matches_exact():
    spec = circuit.f_pi8(graphs.square(2, 3))  # n = 6
    be = _ideal_backend(spec)
    x = be.run(spec, 60000, inputs_y=None, rng=np.random.default_rng(0))
    p_emp = np.bincount(x, minlength=1 << spec.n) / len(x)
    p0 = sampling.ExactSampler(spec).base_distribution()
    assert exact.tv(p_emp, p0) < 0.02
    m1 = learn.empirical_singletons(x, spec.n)
    c = learn.base_singletons(spec)
    assert np.max(np.abs(m1 - c)) < 0.03  # base singletons are c_j at q = 0


def test_ibm_backend_inputs_direct_and_postprocessed_agree():
    spec = circuit.f_pi8(graphs.square(2, 3))
    n = spec.n
    q = np.full(n, 0.15)
    rng = np.random.default_rng(3)
    y = (rng.random((40000, n)) < q).astype(np.int64)
    # all inputs as circuits
    be_direct = _ideal_backend(spec, max_distinct_circuits=1 << n)
    x_direct = be_direct.run(spec, len(y), inputs_y=y, rng=np.random.default_rng(1))
    assert be_direct.last_split[1] == 0
    # only 4 circuits, the rest post-processed from a base run
    be_post = _ideal_backend(spec, max_distinct_circuits=4)
    x_post = be_post.run(spec, len(y), inputs_y=y, rng=np.random.default_rng(2))
    assert be_post.last_split[1] > 0
    pq = sampling.ExactSampler(spec).distribution(q)
    for x in (x_direct, x_post):
        p_emp = np.bincount(x, minlength=1 << n) / len(x)
        assert exact.tv(p_emp, pq) < 0.03


def test_physical_subgraph_is_connected_induced():
    hh = graphs.heavy_hex()  # 27-qubit map
    phys, g = physical_subgraph(hh.edges, 12, max_degree=3)
    assert len(phys) == 12 and len(set(phys)) == 12
    assert g.n == 12 and max(g.degree()) <= 3
    # connectivity by BFS
    adj = {v: set() for v in range(12)}
    for a, b in g.edges:
        adj[a].add(b); adj[b].add(a)
    seen, stack = {0}, [0]
    while stack:
        v = stack.pop()
        for w in adj[v]:
            if w not in seen:
                seen.add(w); stack.append(w)
    assert len(seen) == 12
    # induced: every device edge among the chosen qubits is present
    idx = {p: i for i, p in enumerate(phys)}
    dev = {(idx[a], idx[b]) for a, b in hh.edges if a in idx and b in idx}
    dev = {(min(a, b), max(a, b)) for a, b in dev}
    assert dev == set(g.edges)


def test_build_circuit_gate_identities():
    spec = circuit.f_pi8(graphs.square(2, 2))
    qc = build_circuit(spec, [1, 0, 0, 1])
    ops = qc.count_ops()
    assert ops["x"] == 2 and ops["rzz"] == len(spec.edges) and ops["rz"] == spec.n
