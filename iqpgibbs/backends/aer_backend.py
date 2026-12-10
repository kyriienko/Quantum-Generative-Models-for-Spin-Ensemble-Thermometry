"""Qiskit-Aer backend with calibration-like noise.

Circuit: ``X^y`` (input), ``H^n``, ``D`` (``rzz`` edges + ``rz`` locals), ``H^n``,
measure.  Gate identities (exact): ``exp(i theta ZZ) = RZZ(-2 theta)`` and
``exp(i phi Z) = RZ(-2 phi)``.

Noise model:
  * readout flips      -- Aer ``ReadoutError`` (output bit flips)
  * 2-qubit depolarizing-- Aer ``depolarizing_error`` on ``rzz``
  * 1-qubit depolarizing-- on ``h`` / ``rz``
  * ZZ-angle miscalibration -- fixed coherent offsets added to each ``theta_e``
  * X-prep flips       -- applied classically as an output XOR; exact because
                          ``[U, X_i] = 0`` makes an input bit-flip an output
                          bit-flip (so no extra circuits are needed for it).
"""

from __future__ import annotations

import numpy as np

from ..circuit import IQPSpec
from .base import Backend, normalize_inputs, pack


def _imports():
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
    return QuantumCircuit, transpile, AerSimulator, NoiseModel, ReadoutError, depolarizing_error


def make_noise_model(readout=0.0, twoq_depol=0.0, oneq_depol=0.0):
    """Build an Aer ``NoiseModel`` (returns None if all terms are zero)."""
    _, _, _, NoiseModel, ReadoutError, depolarizing_error = _imports()
    if not (readout or twoq_depol or oneq_depol):
        return None
    nm = NoiseModel()
    if readout:
        nm.add_all_qubit_readout_error(
            ReadoutError([[1 - readout, readout], [readout, 1 - readout]])
        )
    if twoq_depol:
        nm.add_all_qubit_quantum_error(depolarizing_error(twoq_depol, 2), ["rzz"])
    if oneq_depol:
        nm.add_all_qubit_quantum_error(depolarizing_error(oneq_depol, 1), ["h", "rz"])
    return nm


class AerBackend(Backend):
    def __init__(self, readout=0.0, x_prep=0.0, twoq_depol=0.0, oneq_depol=0.0,
                 zz_miscal=0.0, max_distinct_circuits=400, seed=0):
        self.readout = readout
        self.x_prep = x_prep
        self.twoq_depol = twoq_depol
        self.oneq_depol = oneq_depol
        self.zz_miscal = zz_miscal
        self.max_distinct_circuits = max_distinct_circuits
        self.seed = seed
        self._zz_offsets = None
        self.last_split = None  # (n_circuit_shots, n_postprocessed_shots)

    def _ensure_offsets(self, spec):
        if self._zz_offsets is None or len(self._zz_offsets) != len(spec.edges):
            rng = np.random.default_rng(self.seed + 12345)
            self._zz_offsets = (rng.normal(0, self.zz_miscal, len(spec.edges))
                                if self.zz_miscal else np.zeros(len(spec.edges)))
        return self._zz_offsets

    def _build_circuit(self, spec: IQPSpec, y):
        QuantumCircuit, *_ = _imports()
        n = spec.n
        off = self._ensure_offsets(spec)
        qc = QuantumCircuit(n)
        for i in np.where(np.asarray(y, dtype=np.int64))[0]:
            qc.x(int(i))
        qc.h(range(n))
        for e, ((a, b), t) in enumerate(zip(spec.edges, spec.theta)):
            qc.rzz(-2.0 * (t + off[e]), a, b)
        for j, phi in enumerate(spec.phi):
            if phi:
                qc.rz(-2.0 * float(phi), j)
        qc.h(range(n))
        qc.measure_all()
        return qc

    def _simulator(self):
        _, transpile, AerSimulator, *_ = _imports()
        nm = make_noise_model(self.readout, self.twoq_depol, self.oneq_depol)
        return AerSimulator(noise_model=nm), transpile

    def _run_circuit(self, sim, transpile, qc, shots, rng):
        seed = int(rng.integers(0, 2**31 - 1))
        tqc = transpile(qc, sim, optimization_level=0)
        counts = sim.run(tqc, shots=shots, seed_simulator=seed).result().get_counts()
        out = np.empty(shots, dtype=np.int64)
        pos = 0
        for k, v in counts.items():
            val = int(k, 2)  # qiskit little-endian == bit j is qubit j
            out[pos:pos + v] = val
            pos += v
        return out[:pos]

    def run(self, spec: IQPSpec, shots: int, inputs_y=None, rng=None) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        sim, transpile = self._simulator()
        y_rows = normalize_inputs(inputs_y, shots, spec.n)
        keys = pack(y_rows)
        uniq, counts = np.unique(keys, return_counts=True)

        out = np.empty(shots, dtype=np.int64)
        pos = 0
        n_circuit = 0
        n_post = 0
        # cap the number of distinct circuits; overflow realised by post-processing
        order = np.argsort(-counts)
        circuit_set = set(int(uniq[i]) for i in order[: self.max_distinct_circuits])
        base_cache = None
        for u, cnt in zip(uniq, counts):
            cnt = int(cnt)
            if int(u) in circuit_set:
                ybits = (int(u) >> np.arange(spec.n)) & 1
                qc = self._build_circuit(spec, ybits)
                samp = self._run_circuit(sim, transpile, qc, cnt, rng)
                n_circuit += cnt
            else:
                if base_cache is None:
                    qc0 = self._build_circuit(spec, np.zeros(spec.n, dtype=np.int64))
                    base_cache = (qc0,)
                z = self._run_circuit(sim, transpile, base_cache[0], cnt, rng)
                samp = z ^ int(u)
                n_post += cnt
            out[pos:pos + cnt] = samp[:cnt]
            pos += cnt
        self.last_split = (n_circuit, n_post)

        # X-prep flips applied classically (equivalent to input flips by [U,X]=0)
        if self.x_prep:
            f = (rng.random((shots, spec.n)) < self.x_prep).astype(np.int64)
            out = out ^ pack(f)
        # shuffle so order is not grouped by input
        rng.shuffle(out)
        return out
