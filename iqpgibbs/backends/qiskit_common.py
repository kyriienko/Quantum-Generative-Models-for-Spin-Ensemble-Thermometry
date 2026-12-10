"""Shared Qiskit helpers for the Aer and IBM backends.

* :func:`build_circuit` -- the ``X^y . H^n . D . H^n . measure`` circuit for one input
  string ``y``.  Exact gate identities: ``exp(i theta ZZ) = RZZ(-2 theta)`` and
  ``exp(i phi Z) = RZ(-2 phi)``.
* :func:`bitstrings_to_samples` -- Qiskit little-endian bitstrings -> packed integers
  (bit ``j`` of the integer is qubit ``j``, the package convention).
* :func:`physical_subgraph` -- choose a connected ``n``-qubit induced subgraph of a device
  coupling map (BFS growth from a seed qubit) and return the physical qubit list together
  with the logical :class:`~iqpgibbs.graphs.Graph` on ``0..n-1``.
"""

from __future__ import annotations

import numpy as np

from ..circuit import IQPSpec
from ..graphs import Graph, _mk


def build_circuit(spec: IQPSpec, y=None, zz_offsets=None):
    from qiskit import QuantumCircuit

    n = spec.n
    qc = QuantumCircuit(n)
    if y is not None:
        for i in np.where(np.asarray(y, dtype=np.int64))[0]:
            qc.x(int(i))
    qc.h(range(n))
    off = np.zeros(len(spec.edges)) if zz_offsets is None else np.asarray(zz_offsets, float)
    for e, ((a, b), t) in enumerate(zip(spec.edges, spec.theta)):
        qc.rzz(-2.0 * (float(t) + off[e]), a, b)
    for j, phi in enumerate(spec.phi):
        if phi:
            qc.rz(-2.0 * float(phi), j)
    qc.h(range(n))
    qc.measure_all()
    return qc


def build_parameterized_circuit(spec: IQPSpec):
    """The circuit of :func:`build_circuit` with the input string as parameters.

    Qubit ``j`` starts with ``RX(pi * y[j])``, which is the identity for ``y[j] = 0`` and
    ``X`` up to a global phase for ``y[j] = 1``.  One transpiled circuit then runs any number
    of input strings as a parameter sweep (one PUB), instead of one circuit per string.
    Returns ``(circuit, parameter_vector)``.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    n = spec.n
    y = ParameterVector("y", n)
    qc = QuantumCircuit(n)
    for j in range(n):
        qc.rx(np.pi * y[j], j)
    qc.h(range(n))
    for (a, b), t in zip(spec.edges, spec.theta):
        qc.rzz(-2.0 * float(t), a, b)
    for j, phi in enumerate(spec.phi):
        if phi:
            qc.rz(-2.0 * float(phi), j)
    qc.h(range(n))
    qc.measure_all()
    return qc, y


def bitstrings_to_samples(bitstrings) -> np.ndarray:
    """Qiskit bitstrings (little-endian: rightmost char is qubit 0) -> packed ints."""
    return np.array([int(s.replace(" ", ""), 2) for s in bitstrings], dtype=np.int64)


def counts_to_samples(counts, shots) -> np.ndarray:
    out = np.empty(shots, dtype=np.int64)
    pos = 0
    for k, v in counts.items():
        v = int(v)
        out[pos:pos + v] = int(k.replace(" ", ""), 2)
        pos += v
    return out[:pos]


def physical_subgraph(coupling_edges, n: int, seed_qubit=None, max_degree=None, exclude=()):
    """Grow a connected induced subgraph with ``n`` qubits on the device graph.

    ``coupling_edges``: iterable of physical pairs.  BFS from ``seed_qubit`` (default: the
    qubit of smallest index with degree <= ``max_degree`` if given).  Returns
    ``(physical, graph)`` where ``physical[i]`` is the device qubit carrying logical qubit
    ``i`` and ``graph`` is the induced logical graph.
    """
    adj = {}
    for a, b in coupling_edges:
        a, b = int(a), int(b)
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    excl = set(int(v) for v in exclude)
    cand = [v for v in sorted(adj) if v not in excl and (max_degree is None or len(adj[v]) <= max_degree)]
    if seed_qubit is None:
        seed_qubit = cand[0]
    order = [int(seed_qubit)]
    seen = {int(seed_qubit)}
    frontier = sorted(adj[int(seed_qubit)] - excl)
    while len(order) < n and frontier:
        v = frontier.pop(0)
        if v in seen:
            continue
        seen.add(v)
        order.append(v)
        for w in sorted(adj[v] - excl):
            if w not in seen:
                frontier.append(w)
    if len(order) < n:
        raise ValueError(f"could not grow a connected {n}-qubit patch from qubit {seed_qubit}")
    physical = order[:n]
    index = {p: i for i, p in enumerate(physical)}
    edges = [(index[a], index[b]) for a in physical for b in adj[a] if b in index and index[a] < index[b]]
    return physical, _mk(edges, n, f"device_patch_{n}")
