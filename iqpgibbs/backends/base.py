"""Backend protocol and shared input-handling."""

from __future__ import annotations

import numpy as np

from ..circuit import IQPSpec


def normalize_inputs(inputs_y, shots, n):
    """Return an [shots, n] uint8 array of input strings.

    ``inputs_y`` is None (all-zero inputs), a length-n vector (broadcast to all
    shots), or an [M, n] array (used as-is; must have M == shots)."""
    if inputs_y is None:
        return np.zeros((shots, n), dtype=np.int64)
    a = np.asarray(inputs_y, dtype=np.int64)
    if a.ndim == 1:
        if len(a) != n:
            raise ValueError("inputs_y vector must have length n")
        return np.broadcast_to(a, (shots, n)).copy()
    if a.shape != (shots, n):
        raise ValueError(f"inputs_y array must be [shots, n] = [{shots}, {n}]")
    return a


def pack(bits):
    bits = np.asarray(bits, dtype=np.int64)
    n = bits.shape[-1]
    return (bits * (1 << np.arange(n))).sum(axis=-1)


class Backend:
    """Abstract backend. Subclasses implement :meth:`run`."""

    def run(self, spec: IQPSpec, shots: int, inputs_y=None, rng=None) -> np.ndarray:
        raise NotImplementedError
