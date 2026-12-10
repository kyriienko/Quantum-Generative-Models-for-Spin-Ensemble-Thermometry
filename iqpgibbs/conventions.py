"""Fixed conventions for the whole package.

Bit order
---------
A computational-basis string ``x`` on ``n`` qubits is the integer with bit ``j``
(``(x >> j) & 1``) equal to the value of qubit ``j``.  Packed storage uses the
same convention (``uint8`` per qubit optional; here we keep integer indices for
the exact ``n <= 26`` objects).

Walsh / Fourier
---------------
A subset ``S`` of qubits is encoded as an integer *mask* with bit ``j`` set iff
``j in S``.  The Walsh character is ``chi_S(x) = (-1)^{popcount(x & S)}`` and

    p_hat(S) = sum_x p(x) (-1)^{popcount(x & S)} = (FWHT(p))[S],

so the FWHT index *is* the subset mask (see :mod:`iqpgibbs.exact`).

Angles
------
The dressing is ``D = prod_e exp(i theta_e Z_j Z_k) prod_j exp(i phi_j Z_j)``.

* A Clifford (CZ-type) entangler has ``theta_e = pi/4`` (mod ``pi/2``).
* The headline ``F_pi/8`` family uses ``theta_e = pi/8`` on every edge and
  ``phi_j = pi/8`` on every vertex; its singleton coefficient is
  ``c_j = cos(2 phi_j) prod_{k~j} cos(2 theta_jk) = 2^{-(d_j+1)/2}``.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Angle constants
# ---------------------------------------------------------------------------
CZ_ANGLE = np.pi / 4  # Clifford entangler angle (exp(i pi/4 ZZ) ~ CZ . local)
T_ANGLE = np.pi / 8  # T-type angle used by the F_pi/8 family


# ---------------------------------------------------------------------------
# Subset <-> Walsh-index helpers
# ---------------------------------------------------------------------------
def subset_to_index(S, n=None) -> int:
    """Map a subset of qubit indices to its Walsh index (bitmask integer)."""
    mask = 0
    for j in S:
        j = int(j)
        if j < 0 or (n is not None and j >= n):
            raise ValueError(f"qubit index {j} out of range for n={n}")
        mask |= 1 << j
    return mask


def index_to_subset(mask: int) -> tuple:
    """Inverse of :func:`subset_to_index`: Walsh index -> sorted qubit tuple."""
    mask = int(mask)
    if mask < 0:
        raise ValueError("Walsh index must be non-negative")
    out = []
    j = 0
    while mask:
        if mask & 1:
            out.append(j)
        mask >>= 1
        j += 1
    return tuple(out)


def walsh_parity(x, S) -> np.ndarray:
    """Parity ``popcount(x & mask) mod 2`` where ``S`` is a subset or mask."""
    mask = S if isinstance(S, (int, np.integer)) else subset_to_index(S)
    v = np.asarray(x, dtype=np.int64) & int(mask)
    return _popcount64(v) & 1


def sign_table(S, n: int) -> np.ndarray:
    """Return the length-``2**n`` vector ``chi_S(x) = (-1)^{popcount(x & S)}``."""
    mask = S if isinstance(S, (int, np.integer)) else subset_to_index(S, n)
    x = np.arange(1 << n, dtype=np.int64)
    return 1 - 2 * (_popcount64(x & int(mask)) & 1)


def _popcount64(v: np.ndarray) -> np.ndarray:
    """Bitwise population count on a non-negative int64 array (SWAR)."""
    v = np.asarray(v, dtype=np.uint64).copy()
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    h01 = np.uint64(0x0101010101010101)
    one = np.uint64(1)
    two = np.uint64(2)
    four = np.uint64(4)
    v = v - ((v >> one) & m1)
    v = (v & m2) + ((v >> two) & m2)
    v = (v + (v >> four)) & m4
    return ((v * h01) >> np.uint64(56)).astype(np.int64)


# keep a clean public name
popcount = _popcount64


# ---------------------------------------------------------------------------
# Small single/two-qubit matrices and the RW adapter
# ---------------------------------------------------------------------------
_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
_I = np.eye(2, dtype=complex)


def rz_phase_matrix(phi: float) -> np.ndarray:
    """``exp(i phi Z) = diag(e^{i phi}, e^{-i phi})``."""
    return np.array([[np.exp(1j * phi), 0.0], [0.0, np.exp(-1j * phi)]], dtype=complex)


def zz_matrix(theta: float) -> np.ndarray:
    """``exp(i theta Z_j Z_k)`` as a 4x4 matrix (qubit j is the low bit)."""
    zz = np.diag([1.0, -1.0, -1.0, 1.0])
    return _expm_diag(1j * theta * zz)


def cz_matrix() -> np.ndarray:
    """Controlled-Z, ``diag(1, 1, 1, -1)``."""
    return np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)


def _expm_diag(a: np.ndarray) -> np.ndarray:
    d = np.diag(a)
    return np.diag(np.exp(d))


def cz_as_zz_angle() -> float:
    """RW adapter: the Z-diagonal gate ``exp(i Z Z pi/4)`` has entangler angle
    ``theta = pi/4`` in this package's convention."""
    return CZ_ANGLE


def is_proportional(A: np.ndarray, B: np.ndarray, atol: float = 1e-12) -> bool:
    """True iff ``A == g B`` for a unit-modulus scalar ``g`` (both nonzero)."""
    A = np.asarray(A, dtype=complex)
    B = np.asarray(B, dtype=complex)
    fa = A.flat
    fb = B.flat
    # pick the largest-magnitude entry of B as the pivot
    k = int(np.argmax(np.abs(fb)))
    if abs(fb[k]) < atol:
        return False
    g = fa[k] / fb[k]
    return bool(np.allclose(A, g * B, atol=atol))


def cz_local_identity_residual() -> float:
    """Numerical residual of ``exp(i pi/4 ZZ) proportional to CZ . (local phases)``.

    Uses ``exp(i pi/4 ZZ) = e^{-i pi/4} CZ (exp(i pi/4 Z) ⊗ exp(i pi/4 Z))``.
    Returns ``max|LHS - g*RHS|`` after fixing the global phase ``g``; ~0 when the
    identity holds.
    """
    lhs = zz_matrix(CZ_ANGLE)
    local = np.kron(rz_phase_matrix(CZ_ANGLE), rz_phase_matrix(CZ_ANGLE))
    rhs = cz_matrix() @ local
    # proportionality residual
    k = int(np.argmax(np.abs(rhs.flat)))
    g = lhs.flat[k] / rhs.flat[k]
    return float(np.max(np.abs(lhs - g * rhs)))
