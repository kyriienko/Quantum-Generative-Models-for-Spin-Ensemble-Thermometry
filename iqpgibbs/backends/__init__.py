"""Execution backends.

``Backend.run(spec, shots, inputs_y=None)`` returns packed integer samples.
``inputs_y`` is None (base run, y=0), a length-n vector (one input for all shots),
or an [shots, n] array (per-shot inputs, the quantum-prepared Gibbs mixture).
"""

from .base import Backend
from .numpy_backend import NumpyBackend

__all__ = ["Backend", "NumpyBackend"]

try:  # Aer is optional (installed for M4/E6)
    from .aer_backend import AerBackend, make_noise_model  # noqa: F401
    __all__ += ["AerBackend", "make_noise_model"]
except Exception:  # pragma: no cover
    pass

try:  # qiskit is optional; the IBM backend only needs qiskit (+ qiskit-ibm-runtime for hardware)
    from .ibm_backend import IBMBackend  # noqa: F401
    from .qiskit_common import physical_subgraph  # noqa: F401
    __all__ += ["IBMBackend", "physical_subgraph"]
except Exception:  # pragma: no cover
    pass
