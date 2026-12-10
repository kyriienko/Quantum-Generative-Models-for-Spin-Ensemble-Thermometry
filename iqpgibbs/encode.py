"""Flag (repetition) encoding, decoder A*, and p_fail.

Each logical site gets ``r`` physical qubits: a leader (index 0) and ``r-1``
flags, fanned out by CNOT so all ``r`` carry the logical value.  Under X-type
physical noise (each physical qubit flipped independently with prob ``p``) the
decoder ``A*`` majority-votes the ``r`` copies back to the logical bit.

Two uses: (i) noise-robust decoding with failure probability
``p_fail`` bounded by the RW repetition bound; (ii) a rigorous learnability
channel -- same-site flag *pairs* expose physical attenuations because the
logical value cancels in the parity:

    E[(-1)^{f_a xor f_b}] = (1-2p_a)(1-2p_b) = rho_a rho_b.
"""

from __future__ import annotations

import numpy as np
from math import comb

from .sampling import unpack_signs


class FlagCode:
    def __init__(self, n_logical: int, r: int):
        if r < 1:
            raise ValueError("r must be >= 1")
        self.n_logical = n_logical
        self.r = r
        self.n_physical = n_logical * r

    def physical_index(self, site: int, k: int) -> int:
        """Physical qubit ``k`` (0=leader) of logical ``site``."""
        return site * self.r + k

    def encode(self, logical_bits) -> np.ndarray:
        """Repetition fan-out: ``[..., n_logical] -> [..., n_physical]``."""
        a = np.asarray(logical_bits, dtype=np.int64)
        return np.repeat(a, self.r, axis=-1)

    def decode(self, physical_bits) -> np.ndarray:
        """Majority-vote decoder A*: ``[..., n_physical] -> [..., n_logical]``.
        Ties (even r) break to the leader."""
        a = np.asarray(physical_bits, dtype=np.int64)
        shape = a.shape[:-1] + (self.n_logical, self.r)
        blocks = a.reshape(shape)
        ones = blocks.sum(axis=-1)
        leader = blocks[..., 0]
        maj = (ones * 2 > self.r).astype(np.int64)
        tie = (ones * 2 == self.r)
        return np.where(tie, leader, maj)


def p_fail_exact(r: int, p: float) -> float:
    """Exact majority-vote failure probability for ``r`` copies, flip prob ``p``
    (ties broken by the leader)."""
    tot = 0.0
    for k in range(r + 1):
        pk = comb(r, k) * (p ** k) * ((1 - p) ** (r - k))
        if 2 * k > r:
            tot += pk
        elif 2 * k == r:
            tot += 0.5 * pk  # leader tiebreak flips with prob 1/2
    return float(tot)


def rw_bound(r: int, p: float) -> float:
    """Repetition-code upper bound ``p_fail <= (2 sqrt(p(1-p)))^r``."""
    return float((2.0 * np.sqrt(p * (1 - p))) ** r)


def flag_pair_product(physical_samples, code: FlagCode, site: int, ka: int, kb: int):
    """Estimate ``rho_a rho_b`` from the same-site flag pair parity
    ``E[(-1)^{f_a xor f_b}]`` (logical value cancels)."""
    s = unpack_signs(physical_samples, code.n_physical)
    a = code.physical_index(site, ka)
    b = code.physical_index(site, kb)
    return float((s[:, a] * s[:, b]).mean())


def estimate_physical_rho(physical_samples, code: FlagCode):
    """Per-physical-qubit ``rho`` from same-site flag pairs (needs r >= 3).

    For a site with physical qubits 0..r-1, the pairwise products
    ``m_ij = rho_i rho_j`` give ``rho_i = sqrt(m_ij m_ik / m_jk)`` for distinct
    j, k.  Returns an ``[n_logical, r]`` array of estimated rho (NaN if r < 3).
    """
    r = code.r
    out = np.full((code.n_logical, r), np.nan)
    if r < 3:
        return out
    s = unpack_signs(physical_samples, code.n_physical)
    for site in range(code.n_logical):
        idx = [code.physical_index(site, k) for k in range(r)]
        M = np.ones((r, r))
        for i in range(r):
            for j in range(i + 1, r):
                mij = float((s[:, idx[i]] * s[:, idx[j]]).mean())
                M[i, j] = M[j, i] = mij
        for i in range(r):
            j, k = [q for q in range(r) if q != i][:2]
            val = M[i, j] * M[i, k] / M[j, k]
            out[site, i] = np.sqrt(val) if val > 0 else np.nan
    return out


def apply_physical_noise(physical_bits, p, rng):
    """Flip each physical bit independently with probability ``p`` (scalar or
    per-qubit array)."""
    a = np.asarray(physical_bits, dtype=np.int64)
    p = np.broadcast_to(np.asarray(p, float), a.shape[-1:])
    flips = (rng.random(a.shape) < p).astype(np.int64)
    return a ^ flips
