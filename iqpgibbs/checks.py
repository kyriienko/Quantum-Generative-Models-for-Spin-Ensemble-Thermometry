"""Flip symmetries, checks and encoded one-layer circuits.

A circuit is ``U = H^n D H^n`` with ``D = exp(i f(z))`` and

    f(z) = sum_T angle_T chi_T(z),   chi_T(z) = (-1)^{popcount(z & T)},

where a term ``T`` is a bit mask of any weight (bit ``j`` = qubit ``j``, as in
:mod:`iqpgibbs.conventions`).  ``terms`` is a list of ``(mask, angle)``.

The symmetry space ``K`` is the set of masks ``S`` whose joint flip leaves
``exp(i f)`` unchanged.  For ``S`` in ``K`` the ideal output has even parity on
``S`` with certainty.
"""

from __future__ import annotations

import numpy as np

from .circuit import IQPSpec
from .hardness import fwht_inplace, spectrum, thermal_factor

__all__ = [
    "terms_from_spec", "phase", "base_distribution", "symmetry_basis", "span",
    "unit_parities", "repetition_terms", "parity_block_terms", "global_parity_terms",
    "repetition_layout", "parity_block_layout", "decode", "thermal", "direct_thermal",
    "flip_statistics",
]


# ---------------------------------------------------------------------------
# Phase functions with terms of any weight
# ---------------------------------------------------------------------------
def terms_from_spec(spec: IQPSpec):
    t = [((1 << i) | (1 << j), float(a)) for (i, j), a in zip(spec.edges, spec.theta)]
    t += [(1 << j, float(f)) for j, f in enumerate(spec.phi) if f != 0]
    return t


def _chi(mask, n):
    x = np.arange(1 << n, dtype=np.int64) & mask
    par = np.zeros(1 << n, dtype=np.int8)
    while mask:
        b = mask & -mask
        par ^= ((x & b) != 0).astype(np.int8)
        mask ^= b
    return 1.0 - 2.0 * par


def phase(terms, n):
    f = np.zeros(1 << n)
    for mask, a in terms:
        f += a * _chi(mask, n)
    return f


def base_distribution(terms, n, z_in=0):
    """Exact output distribution for the input string ``z_in`` (default all 0)."""
    a = np.exp(1j * phase(terms, n))
    if z_in:
        a = a * _chi(z_in, n)
    fwht_inplace(a)
    return (a.real ** 2 + a.imag ** 2) / float(1 << n) ** 2


# ---------------------------------------------------------------------------
# Symmetry space
# ---------------------------------------------------------------------------
def symmetry_basis(terms, n, tol=1e-12):
    """Basis (list of masks) of ``{S : |S & T| even for every term T}``.

    This is the symmetry space for angles that are not multiples of pi/2.  A
    term with angle in (pi/2) Z acts as a Pauli operator and is ignored here;
    with such terms the true space can be larger (see :func:`unit_parities`).
    """
    rows = [m for m, a in terms if abs(np.sin(2 * a)) > tol]
    # null space over F_2 of the matrix whose rows are the term masks
    pivots = {}  # pivot bit -> reduced row
    for r in rows:
        for p, pr in pivots.items():
            if (r >> p) & 1:
                r ^= pr
        if r:
            p = r.bit_length() - 1
            for k in list(pivots):
                if (pivots[k] >> p) & 1:
                    pivots[k] ^= r
            pivots[p] = r
    free = [j for j in range(n) if j not in pivots]
    basis = []
    for fbit in free:
        v = 1 << fbit
        for p, pr in pivots.items():
            if (pr >> fbit) & 1:
                v |= 1 << p
        basis.append(v)
    return basis


def span(basis):
    out = [0]
    for b in basis:
        out += [x ^ b for x in out]
    return sorted(out)


def unit_parities(p0, tol=1e-9):
    """All masks with ``|c_S| = 1``, read from the exact distribution."""
    c = spectrum(p0)
    return sorted(int(k) for k in np.where(np.abs(np.abs(c) - 1.0) < tol)[0])


# ---------------------------------------------------------------------------
# Encoded circuits
# ---------------------------------------------------------------------------
def repetition_layout(n_logical, r):
    return [list(range(a * r, (a + 1) * r)) for a in range(n_logical)]


def _mask(qubits):
    m = 0
    for j in qubits:
        m |= 1 << int(j)
    return m


def repetition_terms(spec: IQPSpec, r):
    """Each logical ``Z_a`` becomes the product of ``Z`` over block ``a``."""
    blocks = [_mask(b) for b in repetition_layout(spec.n, r)]
    t = [(blocks[i] | blocks[j], float(a)) for (i, j), a in zip(spec.edges, spec.theta)]
    t += [(blocks[j], float(f)) for j, f in enumerate(spec.phi) if f != 0]
    return t, spec.n * r


def parity_block_layout(n_blocks, m):
    return [list(range(a * m, (a + 1) * m)) for a in range(n_blocks)]


def parity_block_terms(n_blocks, m, rng, theta_in=(0.2, 0.6), theta_x=(0.2, 0.6), cross=None):
    """Blocks of ``m`` qubits with even output parity in each block.

    Inside a block: two-body terms on all pairs.  Between blocks ``a`` and ``b``
    (default: a ring of blocks, two terms per link): four-body terms on two
    qubits of each.  Angles uniform in the given ranges with random signs.
    """
    lay = parity_block_layout(n_blocks, m)

    def ang(rng_, lohi):
        return float(rng_.uniform(*lohi) * rng_.choice([-1, 1]))

    t = []
    for b in lay:
        for x in range(m):
            for y in range(x + 1, m):
                t.append((_mask([b[x], b[y]]), ang(rng, theta_in)))
    if cross is None:
        cross = [(a, (a + 1) % n_blocks) for a in range(n_blocks)] if n_blocks > 2 else [(0, 1)]
        cross = cross * 2
    for a, b in cross:
        pa = rng.choice(lay[a], 2, replace=False)
        pb = rng.choice(lay[b], 2, replace=False)
        t.append((_mask(pa) | _mask(pb), ang(rng, theta_x)))
    return t, n_blocks * m


def global_parity_terms(spec: IQPSpec):
    """Two-body circuit without vertex phases on ``n + 1`` qubits: the vertex
    phase of logical qubit ``j`` becomes an edge to the reference qubit ``n``."""
    ref = spec.n
    t = [((1 << i) | (1 << j), float(a)) for (i, j), a in zip(spec.edges, spec.theta)]
    t += [((1 << j) | (1 << ref), float(f)) for j, f in enumerate(spec.phi) if f != 0]
    return t, spec.n + 1


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------
def decode(P, n, layout, kind, mode="detect"):
    """Map a distribution on ``n`` physical bits to logical bits.

    kind = "repetition": one logical bit per block; ``mode`` "detect" keeps a
    string only if all bits of every block agree, "majority" keeps everything.
    kind = "parity": ``m - 1`` logical bits per block (its first ``m - 1`` bits;
    the last bit is the check); kept only if every block is even.

    Returns ``(kept_fraction, logical_distribution_normalised)``.
    """
    x = np.arange(1 << n, dtype=np.int64)
    ok = np.ones(1 << n, dtype=bool)
    logical = np.zeros(1 << n, dtype=np.int64)
    pos = 0
    for b in layout:
        bits = np.array([(x >> j) & 1 for j in b])
        s = bits.sum(axis=0)
        if kind == "repetition":
            if mode == "detect":
                ok &= (s == 0) | (s == len(b))
                logical |= bits[0] << pos
            else:
                logical |= (2 * s > len(b)).astype(np.int64) << pos
            pos += 1
        elif kind == "parity":
            ok &= (s % 2 == 0)
            for k in range(len(b) - 1):
                logical |= bits[k] << (pos + k)
            pos += len(b) - 1
        else:
            raise ValueError(kind)
    w = np.where(ok, P, 0.0)
    kept = float(w.sum())
    out = np.bincount(logical, weights=w, minlength=1 << pos)
    return kept, out / kept


# ---------------------------------------------------------------------------
# Thermal input
# ---------------------------------------------------------------------------
def thermal(p0, q, n):
    """``p_0`` convolved with independent flips of rates ``q`` (Fourier side)."""
    m = spectrum(p0) * thermal_factor(q, n)
    fwht_inplace(m)
    return m / float(1 << n)


def direct_thermal(terms, n, q):
    """Thermal output by explicit mixture over all ``2^n`` input strings.
    Independent of the convolution identity; use for small ``n`` only."""
    q = np.broadcast_to(np.asarray(q, float), (n,))
    a = np.exp(1j * phase(terms, n))
    out = np.zeros(1 << n)
    for z in range(1 << n):
        w = np.prod([q[j] if (z >> j) & 1 else 1 - q[j] for j in range(n)])
        b = a * _chi(z, n)
        fwht_inplace(b)
        out += w * (b.real ** 2 + b.imag ** 2)
    return out / float(1 << n) ** 2


def flip_statistics(q, layout, kind):
    """Independent flips: probability that all checks pass, and probability of
    a non-zero flip pattern given that they pass (per circuit, not per block)."""
    q = np.asarray(q, float)
    keep, clean = 1.0, 1.0
    for b in layout:
        qb = q[b]
        none = np.prod(1 - qb)
        if kind == "repetition":
            acc = none + np.prod(qb)
        else:
            acc = 0.5 * (1 + np.prod(1 - 2 * qb))
        keep *= acc
        clean *= none
    return float(keep), float(1 - clean / keep)
