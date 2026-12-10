"""Ideal numpy backend: samples exactly from the model.

``run`` draws base samples ``z ~ p_0`` (via the exact sampler) and applies the
post-processed deployment ``x = z XOR y``.  By ``[U, X] = 0`` this is exactly the
quantum-prepared distribution, so the numpy backend equals the exact model
distribution (checked by a chi-square test).
"""

from __future__ import annotations

import numpy as np

from ..circuit import IQPSpec
from ..sampling import ExactSampler
from .base import Backend, normalize_inputs, pack


class NumpyBackend(Backend):
    def __init__(self):
        self._cache = {}

    def _sampler(self, spec: IQPSpec) -> ExactSampler:
        key = spec.spec_hash
        if key not in self._cache:
            self._cache[key] = ExactSampler(spec)
        return self._cache[key]

    def run(self, spec: IQPSpec, shots: int, inputs_y=None, rng=None) -> np.ndarray:
        rng = np.random.default_rng() if rng is None else rng
        smp = self._sampler(spec)
        z = smp.sample_base(shots, rng)
        y = normalize_inputs(inputs_y, shots, spec.n)
        return z ^ pack(y)
