"""IBM Quantum backend through the SamplerV2 primitive.

``IBMBackend.run(spec, shots, inputs_y, rng)`` has the same contract as the other backends
and returns packed integer samples.  It works with any object exposing the SamplerV2
``run(pubs)`` interface:

* real hardware: ``QiskitRuntimeService(...).backend(name)`` + ``SamplerV2(mode=backend)``;
* a dry run: ``IBMBackend.dry_run(fake_backend)`` builds an Aer ``SamplerV2`` from the fake
  backend's calibration-derived noise model and uses the same transpilation target, so the
  identical code path is exercised before a QPU session.

Distinct input strings ``y`` become distinct circuits (one PUB each); their number is capped by
``max_distinct_circuits`` and the remainder is realised by post-processing a base run with
``x = z XOR y`` (exact, because ``[U, X_i] = 0``).  ``physical_qubits`` gives the initial layout
(logical qubit ``i`` -> device qubit ``physical_qubits[i]``); choose it with
:func:`~iqpgibbs.backends.qiskit_common.physical_subgraph` so that the spec's graph is an induced
subgraph of the device coupling map and no routing is needed.
"""

from __future__ import annotations

import numpy as np

from ..circuit import IQPSpec
from .base import Backend, normalize_inputs, pack
from .qiskit_common import bitstrings_to_samples, build_circuit


class IBMBackend(Backend):
    def __init__(self, sampler=None, backend=None, physical_qubits=None,
                 max_distinct_circuits=300, optimization_level=1, seed=0,
                 service=None, backend_name=None):
        """``sampler``: a SamplerV2-like object.  ``backend``: the transpilation target
        (an IBM backend or fake backend).  If ``sampler`` is None and ``service`` /
        ``backend_name`` are given, a runtime ``SamplerV2`` is created on that backend."""
        if sampler is None and service is not None:
            from qiskit_ibm_runtime import SamplerV2
            backend = service.backend(backend_name) if backend is None else backend
            sampler = SamplerV2(mode=backend)
        self.sampler = sampler
        self.backend = backend
        self.physical_qubits = None if physical_qubits is None else [int(q) for q in physical_qubits]
        self.max_distinct_circuits = max_distinct_circuits
        self.optimization_level = optimization_level
        self.seed = seed
        self.last_split = None
        self.last_job = None
        self._pm = None

    # ------------------------------------------------------------------ factories
    @classmethod
    def dry_run(cls, fake_backend, physical_qubits=None, **kw):
        """Aer SamplerV2 with the fake backend's noise model, same transpile target."""
        from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
        bo = {"seed_simulator": int(kw.get("seed", 0))}
        bo.update(kw.pop("backend_options", None) or {})
        sampler = AerSamplerV2.from_backend(fake_backend, options={"backend_options": bo})
        return cls(sampler=sampler, backend=fake_backend, physical_qubits=physical_qubits, **kw)

    # ------------------------------------------------------------------ helpers
    def _pass_manager(self):
        if self._pm is None:
            from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
            self._pm = generate_preset_pass_manager(
                optimization_level=self.optimization_level, backend=self.backend,
                initial_layout=self.physical_qubits, seed_transpiler=self.seed)
        return self._pm

    def transpile(self, qc):
        return self._pass_manager().run(qc) if self.backend is not None else qc

    def compiled_resources(self, spec: IQPSpec):
        """Two-qubit gate count and depth of the compiled base circuit (report these)."""
        tqc = self.transpile(build_circuit(spec, None))
        ops = tqc.count_ops()
        twoq = sum(v for k, v in ops.items() if k in ("ecr", "cz", "cx", "rzz")) if ops else 0
        return {"depth": tqc.depth(), "two_qubit_gates": int(twoq), "ops": {k: int(v) for k, v in ops.items()}}

    def _run_pubs(self, circuits, shots_list):
        pubs = [(qc, None, int(s)) for qc, s in zip(circuits, shots_list)]
        job = self.sampler.run(pubs)
        self.last_job = job
        res = job.result()
        out = []
        for i in range(len(pubs)):
            data = res[i].data
            reg = getattr(data, "meas", None)
            if reg is None:  # first classical register, whatever its name
                reg = data[list(data.keys())[0]] if hasattr(data, "keys") else next(iter(vars(data).values()))
            out.append(bitstrings_to_samples(reg.get_bitstrings()))
        return out

    # ------------------------------------------------------------------ parameter sweep
    def run_parameterized(self, spec: IQPSpec, y_rows, shots_per_input: int) -> np.ndarray:
        """Run every input string in ``y_rows`` (shape ``(K, n)``, entries 0/1) as a physical
        input, ``shots_per_input`` shots each, through one transpiled parameterized circuit.

        Returns packed samples of shape ``(K, shots_per_input)``; row ``k`` belongs to input
        ``y_rows[k]``.  Unlike :meth:`run`, no input is realised by post-processing.
        """
        from .qiskit_common import build_parameterized_circuit
        y_rows = np.asarray(y_rows, dtype=float)
        qc, yvec = build_parameterized_circuit(spec)
        tqc = self.transpile(qc)
        order = [p.index for p in tqc.parameters]  # parameters as the transpiled circuit lists them
        job = self.sampler.run([(tqc, y_rows[:, order], int(shots_per_input))])
        self.last_job = job
        data = job.result()[0].data
        reg = getattr(data, "meas", None)
        if reg is None:
            reg = data[list(data.keys())[0]]
        out = np.empty((len(y_rows), int(shots_per_input)), dtype=np.int64)
        for k in range(len(y_rows)):
            out[k] = bitstrings_to_samples(reg.get_bitstrings(k))
        return out

    # ------------------------------------------------------------------ run
    def run(self, spec: IQPSpec, shots: int, inputs_y=None, rng=None) -> np.ndarray:
        rng = np.random.default_rng(self.seed) if rng is None else rng
        y_rows = normalize_inputs(inputs_y, shots, spec.n)
        keys = pack(y_rows)
        uniq, counts = np.unique(keys, return_counts=True)
        order = np.argsort(-counts)
        circuit_keys = [int(uniq[i]) for i in order[: self.max_distinct_circuits]]
        post_keys = [int(uniq[i]) for i in order[self.max_distinct_circuits:]]
        cnt = {int(u): int(c) for u, c in zip(uniq, counts)}

        circuits, shots_list, tags = [], [], []
        for u in circuit_keys:
            ybits = (u >> np.arange(spec.n)) & 1
            circuits.append(self.transpile(build_circuit(spec, ybits)))
            shots_list.append(cnt[u])
            tags.append(("direct", u))
        n_post = sum(cnt[u] for u in post_keys)
        if n_post:
            circuits.append(self.transpile(build_circuit(spec, None)))
            shots_list.append(n_post)
            tags.append(("base", 0))
        samples = self._run_pubs(circuits, shots_list)

        out = np.empty(shots, dtype=np.int64)
        pos = 0
        for (kind, u), samp in zip(tags, samples):
            if kind == "direct":
                out[pos:pos + len(samp)] = samp
                pos += len(samp)
            else:
                z = samp
                zpos = 0
                for v in post_keys:
                    c = cnt[v]
                    out[pos:pos + c] = z[zpos:zpos + c] ^ v
                    pos += c
                    zpos += c
        self.last_split = (shots - n_post, n_post)
        out = out[:pos]
        rng.shuffle(out)
        return out
