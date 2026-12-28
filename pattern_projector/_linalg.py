"""Pure-Python linear algebra primitives with optional NumPy bridge."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

Vector = List[float]
Matrix = List[Vector]

try:  # Optional accelerator; core toolkit never requires NumPy.
    import numpy as _np  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - depends on environment
    _np = None


def has_numpy() -> bool:
    """Return True when NumPy is importable in the current environment."""
    return _np is not None


def as_finite_float(value: object, name: str = "value") -> float:
    """Validate and coerce a non-boolean real scalar to a finite float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def validate_vector(vec: Sequence[float], name: str = "vector") -> Vector:
    """Return a validated copy of a non-empty finite float vector."""
    if isinstance(vec, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of real numbers")
    out = [as_finite_float(v, f"{name}[{i}]") for i, v in enumerate(vec)]
    if not out:
        raise ValueError(f"{name} must be non-empty")
    return out


def validate_matrix(mat: Sequence[Sequence[float]], name: str = "matrix") -> Matrix:
    """Return a validated rectangular copy of a non-empty finite matrix."""
    if isinstance(mat, (str, bytes)):
        raise ValueError(f"{name} must be a 2D sequence of real numbers")
    rows = [validate_vector(r, f"{name}[{i}]") for i, r in enumerate(mat)]
    if not rows:
        raise ValueError(f"{name} must have at least one row")
    ncols = len(rows[0])
    for i, row in enumerate(rows[1:], start=1):
        if len(row) != ncols:
            raise ValueError(
                f"{name} must be rectangular: row 0 has {ncols} cols, row {i} has {len(row)}"
            )
    return rows


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Exact inner product between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} != {len(b)}")
    return math.fsum(float(x) * float(y) for x, y in zip(a, b))


def norm2(v: Sequence[float]) -> float:
    """Euclidean L2 norm with overflow/underflow safety via math.hypot."""
    if not v:
        return 0.0
    return math.hypot(*(float(x) for x in v))


def normalize(v: Sequence[float], tol: float = 1e-12) -> Vector:
    """Return unit-norm copy of vector v; raises ValueError if ||v|| <= tol."""
    vec = validate_vector(v, "vector")
    n = norm2(vec)
    if n <= tol:
        raise ValueError(f"Cannot normalize near-zero vector (norm={n:.3e} <= tol={tol:.3e})")
    return [x / n for x in vec]


def matvec(mat: Sequence[Sequence[float]], vec: Sequence[float]) -> Vector:
    """Matrix-vector product mat @ vec."""
    if not mat:
        raise ValueError("Matrix must be non-empty")
    return [dot(row, vec) for row in mat]


def transpose(mat: Sequence[Sequence[float]]) -> Matrix:
    """Transpose a validated rectangular matrix."""
    m = validate_matrix(mat, "matrix")
    nrows = len(m)
    ncols = len(m[0])
    return [[m[r][c] for r in range(nrows)] for c in range(ncols)]


def matmul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Matrix:
    """Matrix-matrix product a @ b."""
    ma = validate_matrix(a, "a")
    mb = validate_matrix(b, "b")
    k_a = len(ma[0])
    k_b = len(mb)
    if k_a != k_b:
        raise ValueError(f"Matrix shape mismatch for matmul: ({len(ma)}, {k_a}) @ ({k_b}, {len(mb[0])})")
    bt = transpose(mb)
    return [[dot(row, col) for col in bt] for row in ma]


def jacobi_eigenvalues_symmetric(
    mat: Sequence[Sequence[float]],
    max_sweeps: int = 100,
    tol: float = 1e-12,
) -> List[float]:
    """Compute eigenvalues of a real symmetric matrix using cyclic Jacobi rotations.

    Pure Python, bounded iterations, deterministic output sorted descending.
    """
    a = validate_matrix(mat, "symmetric_matrix")
    n = len(a)
    if len(a[0]) != n:
        raise ValueError(f"Expected square matrix, got {n}x{len(a[0])}")
    for i in range(n):
        for j in range(i + 1, n):
            avg = 0.5 * (a[i][j] + a[j][i])
            if abs(a[i][j] - a[j][i]) > 1e-6 * max(1.0, abs(avg)):
                raise ValueError(f"Matrix is not symmetric at ({i}, {j}): {a[i][j]} vs {a[j][i]}")
            a[i][j] = avg
            a[j][i] = avg

    if n == 1:
        return [a[0][0]]

    for _ in range(max(1, max_sweeps)):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= tol:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.hypot(1.0, tau))
                else:
                    t = -1.0 / (-tau + math.hypot(1.0, tau))
                c = 1.0 / math.hypot(1.0, t)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = 0.0
                a[q][p] = 0.0
                for k in range(n):
                    if k == p or k == q:
                        continue
                    akp = a[k][p]
                    akq = a[k][q]
                    a[k][p] = c * akp - s * akq
                    a[p][k] = a[k][p]
                    a[k][q] = s * akp + c * akq
                    a[q][k] = a[k][q]
        if max_off <= tol:
            break

    return sorted((a[i][i] for i in range(n)), reverse=True)


def try_numpy_matvec_sq(
    rows: Sequence[Sequence[float]],
    vec: Sequence[float],
    dtype: str = "float64",
) -> Optional[Tuple[str, List[float]]]:
    """Compute (P @ s)**2 with NumPy if installed, else return None."""
    if _np is None:
        return None
    dt = _np.float32 if dtype == "float32" else _np.float64
    arr_p = _np.asarray(rows, dtype=dt)
    arr_s = _np.asarray(vec, dtype=dt)
    scores = (arr_p @ arr_s) ** 2
    return (f"numpy-{dtype}", [float(x) for x in scores.tolist()])
