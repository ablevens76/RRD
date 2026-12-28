"""Orthogonal spatial mask generation, crosstalk diagnostics, and SVG heatmap.

Matrix convention:
- In JSON/API storage, a mask bank `rows` has shape (m, K): `rows[i]` is the i-th
  spatial mask over K receivers (backward-compatible with legacy PPBB masks.json).
- In linear-algebra notation, let M = rows^T have shape (K, m) (columns are masks).
  Then the exact Gram / crosstalk matrix is G = M^T M = rows @ rows^T in R^{m x m}.
"""

from __future__ import annotations

import html
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ._linalg import (
    Matrix,
    dot,
    jacobi_eigenvalues_symmetric,
    norm2,
    normalize,
    validate_matrix,
)

MAX_MASK_ORDER = 512


@dataclass(frozen=True)
class CrosstalkReport:
    """Diagnostics of a spatial mask bank's Gram / crosstalk matrix G = M^T M."""

    num_masks: int
    num_receivers: int
    gram_matrix: Matrix
    max_abs_offdiag: float
    offdiag_frobenius_norm: float
    identity_frobenius_error: float
    max_norm_error: float
    mutual_coherence: float
    welch_bound: float
    crosstalk_db: float
    min_eigenvalue: float
    max_eigenvalue: float
    condition_number: float
    is_orthogonal: bool
    is_orthonormal: bool

    def to_dict(self) -> Dict[str, object]:
        """Serialize diagnostics to JSON-safe primitives."""
        return {
            "num_masks": self.num_masks,
            "num_receivers": self.num_receivers,
            "gram_matrix": [[round(v, 12) for v in row] for row in self.gram_matrix],
            "max_abs_offdiag": self.max_abs_offdiag,
            "offdiag_frobenius_norm": self.offdiag_frobenius_norm,
            "identity_frobenius_error": self.identity_frobenius_error,
            "max_norm_error": self.max_norm_error,
            "mutual_coherence": self.mutual_coherence,
            "welch_bound": self.welch_bound,
            "crosstalk_db": None if math.isinf(self.crosstalk_db) else self.crosstalk_db,
            "min_eigenvalue": self.min_eigenvalue,
            "max_eigenvalue": self.max_eigenvalue,
            "condition_number": (
                None if math.isinf(self.condition_number) else self.condition_number
            ),
            "is_orthogonal": self.is_orthogonal,
            "is_orthonormal": self.is_orthonormal,
        }


def is_power_of_two(n: int) -> bool:
    """Return True if n is a positive integer power of two."""
    return isinstance(n, int) and not isinstance(n, bool) and n > 0 and (n & (n - 1)) == 0


def hadamard_matrix(order: int, normalized: bool = False, sequency_ordered: bool = False) -> Matrix:
    """Generate a Sylvester Hadamard matrix H_n (n = 2^k).

    Unnormalized H_n has entries in {-1, +1} and satisfies H_n^T H_n = n I_n.
    Normalized H_n / sqrt(n) satisfies H_n^T H_n = I_n.
    When sequency_ordered=True, rows are ordered by increasing sign changes
    (Walsh-Hadamard sequency ordering).
    """
    if not is_power_of_two(order):
        raise ValueError(f"Hadamard order must be a positive power of two (2^k), got {order!r}")
    if order > MAX_MASK_ORDER:
        raise ValueError(f"Hadamard order {order} exceeds safety cap MAX_MASK_ORDER={MAX_MASK_ORDER}")

    h: Matrix = [[1.0]]
    size = 1
    while size < order:
        top = [row + row for row in h]
        bottom = [row + [-x for x in row] for row in h]
        h = top + bottom
        size *= 2

    if sequency_ordered and order > 1:
        def _sign_changes(row: Sequence[float]) -> int:
            return sum(1 for a, b in zip(row[:-1], row[1:]) if (a > 0) != (b > 0))

        h = sorted(h, key=_sign_changes)

    if normalized:
        scale = 1.0 / math.sqrt(float(order))
        h = [[v * scale for v in row] for row in h]

    return h


def classical_gram_schmidt(vectors: Sequence[Sequence[float]], tol: float = 1e-12) -> Matrix:
    """Classical Gram-Schmidt (CGS), provided solely for educational comparison vs MGS2."""
    rows = validate_matrix(vectors, "vectors")
    m = len(rows)
    k = len(rows[0])
    if m > k:
        raise ValueError(f"Cannot produce {m} linearly independent vectors in R^{k}")
    out: Matrix = []
    for idx, v in enumerate(rows):
        w = list(v)
        for u in out:
            proj = dot(v, u)
            w = [wi - proj * ui for wi, ui in zip(w, u)]
        n = norm2(w)
        if n <= tol:
            raise ValueError(f"Linear dependence detected at vector {idx} (residual norm={n:.3e})")
        out.append([wi / n for wi in w])
    return out


def modified_gram_schmidt(
    vectors: Sequence[Sequence[float]],
    reorthogonalize: bool = True,
    tol: float = 1e-12,
    drop_dependent: bool = False,
) -> Matrix:
    """Modified Gram-Schmidt (optionally with DGKS second pass, MGS2).

    Produces orthonormal row vectors Q (m x K) with Q Q^T = I_m. With
    reorthogonalize=True ("twice is enough"), orthogonality error remains near
    IEEE-754 float64 machine precision even on severely ill-conditioned inputs.
    """
    rows = validate_matrix(vectors, "vectors")
    m = len(rows)
    k = len(rows[0])
    if m > MAX_MASK_ORDER or k > MAX_MASK_ORDER:
        raise ValueError(f"Dimensions ({m}x{k}) exceed safety cap MAX_MASK_ORDER={MAX_MASK_ORDER}")
    if m > k and not drop_dependent:
        raise ValueError(
            f"Cannot orthogonalize {m} masks in R^{k} (overcomplete: M > K). "
            f"Use M <= K or pass drop_dependent=True."
        )

    passes = 2 if reorthogonalize else 1
    basis: Matrix = []
    for idx, v in enumerate(rows):
        v_norm = norm2(v)
        if v_norm <= tol:
            if drop_dependent:
                continue
            raise ValueError(f"Vector {idx} is zero/near-zero (norm={v_norm:.3e} <= tol={tol:.3e})")

        w = list(v)
        for _ in range(passes):
            for u in basis:
                proj = dot(w, u)
                w = [wi - proj * ui for wi, ui in zip(w, u)]

        w_norm = norm2(w)
        if w_norm <= tol * max(1.0, v_norm):
            if drop_dependent:
                continue
            raise ValueError(
                f"Rank deficiency detected at vector {idx}: residual norm {w_norm:.3e} "
                f"(relative to ||v||={v_norm:.3e})"
            )
        basis.append([wi / w_norm for wi in w])

    if not basis:
        raise ValueError("All input vectors were linearly dependent or zero")
    return basis


def generate_random_masks(
    num_masks: int,
    num_receivers: int,
    seed: int = 42,
    reorthogonalize: bool = True,
) -> Matrix:
    """Deterministically generate M orthonormal spatial masks in R^K via MGS2."""
    if isinstance(num_masks, bool) or not isinstance(num_masks, int) or num_masks < 1:
        raise ValueError(f"num_masks must be a positive int, got {num_masks!r}")
    if isinstance(num_receivers, bool) or not isinstance(num_receivers, int) or num_receivers < 1:
        raise ValueError(f"num_receivers must be a positive int, got {num_receivers!r}")
    if num_masks > num_receivers:
        raise ValueError(
            f"Cannot construct {num_masks} orthonormal masks in R^{num_receivers} (require M <= K)"
        )
    if num_receivers > MAX_MASK_ORDER:
        raise ValueError(f"num_receivers={num_receivers} exceeds safety cap {MAX_MASK_ORDER}")

    rng = random.Random(seed)
    # Retry bounded times in the astronomically unlikely event of a singular draw.
    for attempt in range(8):
        raw = [
            [rng.gauss(0.0, 1.0) for _ in range(num_receivers)]
            for _ in range(num_masks)
        ]
        try:
            return modified_gram_schmidt(raw, reorthogonalize=reorthogonalize)
        except ValueError:
            rng.seed(seed + 1009 * (attempt + 1))
    raise RuntimeError("Failed to draw a full-rank random mask bank after 8 attempts")


def generate_masks(
    method: str = "hadamard",
    num_receivers: int = 8,
    num_masks: Optional[int] = None,
    seed: int = 42,
    normalized: bool = True,
    sequency_ordered: bool = True,
) -> Matrix:
    """Unified mask bank constructor supporting 'hadamard' and 'mgs2'."""
    key = method.strip().lower()
    if key == "hadamard":
        h = hadamard_matrix(
            num_receivers,
            normalized=normalized,
            sequency_ordered=sequency_ordered,
        )
        m = num_receivers if num_masks is None else num_masks
        if isinstance(m, bool) or not isinstance(m, int) or m < 1 or m > num_receivers:
            raise ValueError(f"num_masks must be in [1, {num_receivers}] for Hadamard, got {m!r}")
        return h[:m]
    if key in ("mgs2", "gram_schmidt", "gs"):
        m = num_receivers if num_masks is None else num_masks
        return generate_random_masks(m, num_receivers, seed=seed, reorthogonalize=True)
    raise ValueError(f"Unknown mask generation method {method!r}; choose 'hadamard' or 'mgs2'")


def gram_matrix(masks: Sequence[Sequence[float]]) -> Matrix:
    """Compute the exact Gram / crosstalk matrix G = M^T M = rows @ rows^T."""
    rows = validate_matrix(masks, "masks")
    m = len(rows)
    g: Matrix = [[0.0] * m for _ in range(m)]
    for i in range(m):
        for j in range(i, m):
            val = dot(rows[i], rows[j])
            g[i][j] = val
            g[j][i] = val
    return g


def welch_bound(num_masks: int, num_receivers: int) -> float:
    """Theoretical Welch lower bound on mutual coherence for unit-norm frames.

    For m <= K, orthogonal frames achieve 0.0. For overcomplete dictionaries (m > K),
    mu >= sqrt((m - K) / (K * (m - 1))).
    """
    if num_masks <= 1 or num_masks <= num_receivers:
        return 0.0
    return math.sqrt((num_masks - num_receivers) / float(num_receivers * (num_masks - 1)))


def analyze_masks(
    masks: Sequence[Sequence[float]],
    ortho_tol: float = 1e-9,
) -> CrosstalkReport:
    """Compute exact crosstalk, coherence, Welch bound, and spectral diagnostics."""
    rows = validate_matrix(masks, "masks")
    m = len(rows)
    k = len(rows[0])
    g = gram_matrix(rows)

    max_offdiag = 0.0
    offdiag_sq = 0.0
    ident_err_sq = 0.0
    max_norm_err = 0.0
    max_coherence = 0.0
    min_diag = math.inf

    diag_norms = [math.sqrt(max(0.0, g[i][i])) for i in range(m)]
    for i in range(m):
        min_diag = min(min_diag, abs(g[i][i]))
        max_norm_err = max(max_norm_err, abs(diag_norms[i] - 1.0))
        for j in range(m):
            err_id = g[i][j] - (1.0 if i == j else 0.0)
            ident_err_sq += err_id * err_id
            if i != j:
                val = abs(g[i][j])
                offdiag_sq += val * val
                if val > max_offdiag:
                    max_offdiag = val
                denom = diag_norms[i] * diag_norms[j]
                if denom > 0.0:
                    coh = val / denom
                    if coh > max_coherence:
                        max_coherence = coh

    offdiag_frob = math.sqrt(offdiag_sq)
    ident_frob = math.sqrt(ident_err_sq)
    if max_coherence <= 0.0:
        crosstalk_db = -math.inf
    else:
        crosstalk_db = 20.0 * math.log10(max_coherence)

    if m <= 64:
        evals = jacobi_eigenvalues_symmetric(g)
        max_ev = evals[0]
        min_ev = evals[-1]
        if min_ev <= 1e-15 * max(1.0, max_ev):
            cond = math.inf
        else:
            cond = math.sqrt(max(0.0, max_ev) / min_ev)
    else:  # Avoid slow Jacobi on very large matrices
        max_ev = max(g[i][i] for i in range(m))
        min_ev = min(g[i][i] for i in range(m))
        cond = math.inf if min_ev <= 0.0 else math.sqrt(max_ev / min_ev)

    return CrosstalkReport(
        num_masks=m,
        num_receivers=k,
        gram_matrix=g,
        max_abs_offdiag=max_offdiag,
        offdiag_frobenius_norm=offdiag_frob,
        identity_frobenius_error=ident_frob,
        max_norm_error=max_norm_err,
        mutual_coherence=max_coherence,
        welch_bound=welch_bound(m, k),
        crosstalk_db=crosstalk_db,
        min_eigenvalue=min_ev,
        max_eigenvalue=max_ev,
        condition_number=cond,
        is_orthogonal=max_offdiag <= ortho_tol * max(1.0, max_ev),
        is_orthonormal=max_offdiag <= ortho_tol and max_norm_err <= ortho_tol,
    )


def _diverging_color(value: float, vmax: float) -> str:
    """Map [-vmax, +vmax] to a colorblind-safe diverging dark-slate palette."""
    if vmax <= 0.0:
        t = 0.0
    else:
        t = max(-1.0, min(1.0, value / vmax))
    # Neutral #0f172a -> positive #38bdf8 (cyan) / negative #fb7185 (rose)
    nr, ng, nb = 15, 23, 42
    if t >= 0.0:
        tr, tg, tb = 56, 189, 248
        u = t
    else:
        tr, tg, tb = 251, 113, 133
        u = -t
    r = int(round(nr + (tr - nr) * u))
    g = int(round(ng + (tg - ng) * u))
    b = int(round(nb + (tb - nb) * u))
    return f"#{r:02x}{g:02x}{b:02x}"


def render_crosstalk_svg(
    report: CrosstalkReport,
    title: str = "Gram / Crosstalk Matrix G = MᵀM",
    labels: Optional[Sequence[str]] = None,
    size: int = 380,
) -> str:
    """Render an inline zero-dependency SVG heatmap of the Gram / crosstalk matrix."""
    m = report.num_masks
    g = report.gram_matrix
    vmax = max(1.0, max((abs(v) for row in g for v in row), default=1.0))

    margin_left = 54
    margin_top = 48
    margin_right = 68
    margin_bottom = 42
    grid_px = max(120, size - margin_left - margin_right)
    cell = grid_px / float(m)
    width = margin_left + grid_px + margin_right
    height = margin_top + grid_px + margin_bottom

    tick_labels = [
        html.escape(str(labels[i])[:8], quote=True) if labels and i < len(labels) else f"M{i}"
        for i in range(m)
    ]
    safe_title = html.escape(title, quote=True)
    show_values = m <= 12
    show_ticks = m <= 24
    grad_id = f"ppbb_gram_cb_{abs(hash((title, m, round(report.max_abs_offdiag, 6)))) % 1000000}"

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'width="100%" role="img" aria-label="{safe_title}" '
        f'style="background:#0b1120;border-radius:10px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;">',
        "<defs>",
        f'<linearGradient id="{grad_id}" x1="0" y1="1" x2="0" y2="0">'
        '<stop offset="0%" stop-color="#fb7185"/>'
        '<stop offset="50%" stop-color="#0f172a"/>'
        '<stop offset="100%" stop-color="#38bdf8"/>'
        "</linearGradient>",
        "</defs>",
        f'<text x="{margin_left}" y="26" fill="#f1f5f9" font-size="13" font-weight="600">{safe_title}</text>',
        f'<text x="{margin_left}" y="{height - 12}" fill="#94a3b8" font-size="10">'
        f'max|offdiag|={report.max_abs_offdiag:.2e}  ||G-diag(G)||_F={report.offdiag_frobenius_norm:.2e}  '
        f'mu={report.mutual_coherence:.2e}</text>',
    ]

    for i in range(m):
        for j in range(m):
            val = g[i][j]
            x = margin_left + j * cell
            y = margin_top + i * cell
            fill = _diverging_color(val, vmax)
            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell:.2f}" height="{cell:.2f}" '
                f'fill="{fill}" stroke="#1e293b" stroke-width="0.6">'
                f"<title>G[{i},{j}] = {val:.6g}</title></rect>"
            )
            if show_values:
                text_color = "#0b1120" if abs(val) / vmax > 0.55 else "#cbd5e1"
                fsize = max(7.0, min(11.0, cell * 0.28))
                disp = f"{val:.1f}" if abs(val) >= 0.05 or val == 0.0 else "0"
                parts.append(
                    f'<text x="{x + cell / 2:.2f}" y="{y + cell / 2 + fsize * 0.35:.2f}" '
                    f'text-anchor="middle" fill="{text_color}" font-size="{fsize:.1f}">{disp}</text>'
                )

    if show_ticks:
        fsize = max(7.0, min(10.0, cell * 0.34))
        for i in range(m):
            cy = margin_top + (i + 0.5) * cell + fsize * 0.35
            cx = margin_left + (i + 0.5) * cell
            parts.append(
                f'<text x="{margin_left - 6}" y="{cy:.2f}" text-anchor="end" '
                f'fill="#94a3b8" font-size="{fsize:.1f}">{tick_labels[i]}</text>'
            )
            parts.append(
                f'<text x="{cx:.2f}" y="{margin_top - 6}" text-anchor="middle" '
                f'fill="#94a3b8" font-size="{fsize:.1f}">{tick_labels[i]}</text>'
            )

    cb_x = margin_left + grid_px + 14
    parts.extend(
        [
            f'<rect x="{cb_x:.1f}" y="{margin_top}" width="12" height="{grid_px}" '
            f'fill="url(#{grad_id})" stroke="#334155" stroke-width="0.8"/>',
            f'<text x="{cb_x + 17:.1f}" y="{margin_top + 8}" fill="#94a3b8" font-size="9">+{vmax:.1f}</text>',
            f'<text x="{cb_x + 17:.1f}" y="{margin_top + grid_px / 2 + 3:.1f}" fill="#94a3b8" font-size="9">0</text>',
            f'<text x="{cb_x + 17:.1f}" y="{margin_top + grid_px}" fill="#94a3b8" font-size="9">-{vmax:.1f}</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts)
