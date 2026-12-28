"""Tie-safe ROC/AUC, confusion matrix, SNR/RMSE/MAE, and deterministic parity engine."""

from __future__ import annotations

import html
import math
import random
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ._linalg import as_finite_float, dot, norm2, try_numpy_matvec_sq, validate_matrix, validate_vector
from .masks import generate_masks


@dataclass(frozen=True)
class ROCResult:
    """Exact tie-safe ROC curve, AUC, and Youden-J optimal operating point."""

    fpr: Tuple[float, ...]
    tpr: Tuple[float, ...]
    thresholds: Tuple[Optional[float], ...]
    auc: float
    n_pos: int
    n_neg: int
    best_threshold: float
    best_fpr: float
    best_tpr: float
    youden_j: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "auc": self.auc,
            "n_pos": self.n_pos,
            "n_neg": self.n_neg,
            "best_threshold": self.best_threshold,
            "best_fpr": self.best_fpr,
            "best_tpr": self.best_tpr,
            "youden_j": self.youden_j,
            "points": len(self.fpr),
        }


@dataclass(frozen=True)
class ConfusionMatrix:
    """Binary confusion matrix and derived diagnostic statistics."""

    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    specificity: float
    fpr: float
    f1: float
    balanced_accuracy: float
    mcc: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "specificity": self.specificity,
            "fpr": self.fpr,
            "f1": self.f1,
            "balanced_accuracy": self.balanced_accuracy,
            "mcc": self.mcc,
        }


@dataclass(frozen=True)
class ParityBackendResult:
    """Numerical parity verification result for one implementation backend."""

    backend: str
    status: str  # "passed" | "failed" | "skipped"
    max_abs_error: Optional[float]
    rmse: Optional[float]
    mae: Optional[float]
    snr_db: Optional[float]
    tolerance: float
    note: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "backend": self.backend,
            "status": self.status,
            "max_abs_error": self.max_abs_error,
            "rmse": self.rmse,
            "mae": self.mae,
            "snr_db": None if (self.snr_db is not None and math.isinf(self.snr_db)) else self.snr_db,
            "tolerance": self.tolerance,
            "note": self.note,
        }


def roc_curve(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> ROCResult:
    """Compute exact tie-safe ROC curve (Fawcett 2006 Algorithm 1) and trapezoidal AUC.

    Guarantees explicit (0, 0) and (1, 1) endpoints, handles arbitrary score ties so
    that AUC matches the exact mid-rank Mann-Whitney U statistic, and runs in O(n log n).
    """
    pos = [as_finite_float(s, f"pos_scores[{i}]") for i, s in enumerate(pos_scores)]
    neg = [as_finite_float(s, f"neg_scores[{i}]") for i, s in enumerate(neg_scores)]
    if not pos or not neg:
        raise ValueError(
            f"ROC/AUC requires at least one positive and one negative sample "
            f"(got n_pos={len(pos)}, n_neg={len(neg)})"
        )

    tagged: List[Tuple[float, int]] = [(s, 1) for s in pos] + [(s, 0) for s in neg]
    tagged.sort(key=lambda item: item[0], reverse=True)

    n_pos = len(pos)
    n_neg = len(neg)
    tp = 0
    fp = 0

    fprs: List[float] = [0.0]
    tprs: List[float] = [0.0]
    thresholds: List[Optional[float]] = [None]  # +inf anchor

    idx = 0
    total = len(tagged)
    while idx < total:
        thr = tagged[idx][0]
        # Consume ALL samples tied at this exact score before emitting a vertex.
        while idx < total and tagged[idx][0] == thr:
            if tagged[idx][1] == 1:
                tp += 1
            else:
                fp += 1
            idx += 1
        fprs.append(fp / float(n_neg))
        tprs.append(tp / float(n_pos))
        thresholds.append(thr)

    auc = math.fsum(
        (x2 - x1) * (y1 + y2) * 0.5
        for (x1, y1), (x2, y2) in zip(zip(fprs[:-1], tprs[:-1]), zip(fprs[1:], tprs[1:]))
    )
    # Clamp tiny floating rounding drift to [0, 1].
    auc = max(0.0, min(1.0, auc))

    best_j = -math.inf
    best_thr = tagged[0][0]
    best_fpr = 0.0
    best_tpr = 0.0
    for fx, ty, th in zip(fprs[1:], tprs[1:], thresholds[1:]):
        j = ty - fx
        if j > best_j:
            best_j = j
            best_fpr = fx
            best_tpr = ty
            best_thr = float(th) if th is not None else tagged[0][0]

    return ROCResult(
        fpr=tuple(fprs),
        tpr=tuple(tprs),
        thresholds=tuple(thresholds),
        auc=auc,
        n_pos=n_pos,
        n_neg=n_neg,
        best_threshold=best_thr,
        best_fpr=best_fpr,
        best_tpr=best_tpr,
        youden_j=best_j,
    )


def roc_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Convenience wrapper returning exact tie-safe trapezoidal ROC AUC in [0, 1]."""
    return roc_curve(pos_scores, neg_scores).auc


def mann_whitney_auc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Independent O(n log n) mid-rank Mann-Whitney U equivalence check for AUC."""
    pos = [as_finite_float(s, f"pos_scores[{i}]") for i, s in enumerate(pos_scores)]
    neg = [as_finite_float(s, f"neg_scores[{i}]") for i, s in enumerate(neg_scores)]
    if not pos or not neg:
        raise ValueError("Both pos_scores and neg_scores must be non-empty")

    combined = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg], key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(combined)
    while i < n:
        j = i
        while j < n and combined[j][0] == combined[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-based average rank for ties
        pos_in_group = sum(1 for k in range(i, j) if combined[k][1] == 1)
        rank_sum_pos += pos_in_group * avg_rank
        i = j

    n_p = float(len(pos))
    n_n = float(len(neg))
    u = rank_sum_pos - (n_p * (n_p + 1.0) * 0.5)
    return max(0.0, min(1.0, u / (n_p * n_n)))


def confusion_matrix(
    y_true: Sequence[int],
    y_scores: Sequence[float],
    threshold: float,
) -> ConfusionMatrix:
    """Compute binary confusion matrix for rule: predict positive iff score >= threshold."""
    thr = as_finite_float(threshold, "threshold")
    if len(y_true) != len(y_scores):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_true)} != len(y_scores)={len(y_scores)}")
    if not y_true:
        raise ValueError("Cannot compute confusion matrix on empty inputs")

    tp = fp = tn = fn = 0
    for idx, (yt, ys) in enumerate(zip(y_true, y_scores)):
        if isinstance(yt, bool):
            label = 1 if yt else 0
        elif yt in (0, 1):
            label = int(yt)
        else:
            raise ValueError(f"y_true[{idx}] must be 0 or 1 (or bool), got {yt!r}")
        pred = 1 if as_finite_float(ys, f"y_scores[{idx}]") >= thr else 0
        if label == 1 and pred == 1:
            tp += 1
        elif label == 0 and pred == 1:
            fp += 1
        elif label == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    total = float(tp + fp + tn + fn)
    accuracy = (tp + tn) / total
    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / float(tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / float(fp + tn) if (fp + tn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)
    mcc_den = math.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn) - (fp * fn)) / mcc_den if mcc_den > 0.0 else 0.0

    return ConfusionMatrix(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        specificity=specificity,
        fpr=fpr,
        f1=f1,
        balanced_accuracy=balanced_accuracy,
        mcc=mcc,
    )


def rmse(reference: Sequence[float], estimate: Sequence[float]) -> float:
    """Root-mean-square error between two equal-length finite sequences."""
    a = validate_vector(reference, "reference")
    b = validate_vector(estimate, "estimate")
    if len(a) != len(b):
        raise ValueError(f"Length mismatch: {len(a)} != {len(b)}")
    return math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(a, b)) / float(len(a)))


def mae(reference: Sequence[float], estimate: Sequence[float]) -> float:
    """Mean absolute error between two equal-length finite sequences."""
    a = validate_vector(reference, "reference")
    b = validate_vector(estimate, "estimate")
    if len(a) != len(b):
        raise ValueError(f"Length mismatch: {len(a)} != {len(b)}")
    return math.fsum(abs(x - y) for x, y in zip(a, b)) / float(len(a))


def max_abs_error(reference: Sequence[float], estimate: Sequence[float]) -> float:
    """Maximum absolute pointwise error."""
    a = validate_vector(reference, "reference")
    b = validate_vector(estimate, "estimate")
    if len(a) != len(b):
        raise ValueError(f"Length mismatch: {len(a)} != {len(b)}")
    return max(abs(x - y) for x, y in zip(a, b))


def snr_db(signal: Sequence[float], noise: Sequence[float]) -> float:
    """Signal-to-Noise Ratio in dB: 10 log10(sum(s^2) / sum(n^2))."""
    s = validate_vector(signal, "signal")
    n = validate_vector(noise, "noise")
    if len(s) != len(n):
        raise ValueError(f"Length mismatch: {len(s)} != {len(n)}")
    ps = math.fsum(x * x for x in s)
    pn = math.fsum(x * x for x in n)
    if ps == 0.0 and pn == 0.0:
        return 0.0
    if pn == 0.0:
        return math.inf
    if ps == 0.0:
        return -math.inf
    return 10.0 * math.log10(ps / pn)


def snr_from_reference(reference: Sequence[float], estimate: Sequence[float]) -> float:
    """SNR (dB) treating (estimate - reference) as quantization/model error noise."""
    ref = validate_vector(reference, "reference")
    est = validate_vector(estimate, "estimate")
    if len(ref) != len(est):
        raise ValueError(f"Length mismatch: {len(ref)} != {len(est)}")
    noise = [e - r for r, e in zip(ref, est)]
    return snr_db(ref, noise)


def _to_f32(x: float) -> float:
    """Exact IEEE-754 binary32 rounding using Python stdlib struct."""
    return float(struct.unpack("<f", struct.pack("<f", float(x)))[0])


def _q15_quantize(x: float) -> int:
    """Saturating Q1.15 signed 16-bit quantization for [-1, 1)."""
    scaled = int(round(max(-1.0, min(32767.0 / 32768.0, x)) * 32768.0))
    return max(-32768, min(32767, scaled))


def _evaluate_backend(
    backend: str,
    ref: Sequence[float],
    est: Sequence[float],
    tolerance: float,
    note: str = "",
) -> ParityBackendResult:
    err_max = max_abs_error(ref, est)
    err_rmse = rmse(ref, est)
    err_mae = mae(ref, est)
    snr = snr_from_reference(ref, est)
    return ParityBackendResult(
        backend=backend,
        status="passed" if err_max <= tolerance else "failed",
        max_abs_error=err_max,
        rmse=err_rmse,
        mae=err_mae,
        snr_db=snr,
        tolerance=tolerance,
        note=note,
    )


def run_parity_check(
    num_receivers: int = 8,
    num_masks: int = 8,
    seed: int = 42,
    method: str = "hadamard",
    include_c: bool = False,
) -> Dict[str, object]:
    """Verify matched-filter projection S_i = (p_i . s)^2 across numeric backends.

    Pure-Python float64 is the reference. Always tests IEEE-754 float32 and embedded
    DSP Q15 fixed-point. Automatically tests NumPy if installed, and optionally compiles
    a C99 reference if include_c=True and gcc is available on PATH.
    """
    masks = generate_masks(method=method, num_receivers=num_receivers, num_masks=num_masks, seed=seed)
    masks = validate_matrix(masks, "masks")
    rng = random.Random(seed + 17)
    raw_s = [rng.uniform(-1.0, 1.0) for _ in range(num_receivers)]
    s_norm = norm2(raw_s)
    vec = [x / s_norm for x in raw_s]

    # Reference: pure-Python IEEE-754 float64
    ref_scores = [dot(row, vec) ** 2 for row in masks]

    results: List[ParityBackendResult] = []

    # 1. Pure-Python emulated binary32
    f32_scores: List[float] = []
    vec_f32 = [_to_f32(x) for x in vec]
    for row in masks:
        acc = 0.0
        for p_val, s_val in zip(row, vec_f32):
            acc = _to_f32(acc + _to_f32(_to_f32(p_val) * s_val))
        f32_scores.append(_to_f32(acc * acc))
    results.append(
        _evaluate_backend("python-float32", ref_scores, f32_scores, tolerance=1e-5, note="IEEE-754 binary32 MAC")
    )

    # 2. Embedded Q15 fixed-point DSP emulation (16-bit signed, 32-bit accumulator)
    vec_q15 = [_q15_quantize(x) for x in vec]
    q15_scores: List[float] = []
    for row in masks:
        acc_q30 = 0
        for p_val, s_q in zip(row, vec_q15):
            acc_q30 += _q15_quantize(p_val) * s_q
        dot_est = acc_q30 / float(1 << 30)
        q15_scores.append(dot_est * dot_est)
    results.append(
        _evaluate_backend("dsp-q15-fixed", ref_scores, q15_scores, tolerance=5e-3, note="Saturating Q1.15 MAC")
    )

    # 3. Optional NumPy backends
    for dt, tol in (("float64", 1e-12), ("float32", 1e-5)):
        np_res = try_numpy_matvec_sq(masks, vec, dtype=dt)
        if np_res is not None:
            name, np_scores = np_res
            results.append(_evaluate_backend(name, ref_scores, np_scores, tolerance=tol, note="Optional NumPy"))
        else:
            results.append(
                ParityBackendResult(
                    backend=f"numpy-{dt}",
                    status="skipped",
                    max_abs_error=None,
                    rmse=None,
                    mae=None,
                    snr_db=None,
                    tolerance=tol,
                    note="numpy not installed",
                )
            )

    # 4. Optional C99 reference via gcc
    if include_c:
        gcc = shutil.which("gcc")
        if gcc is None:
            results.append(
                ParityBackendResult(
                    backend="c99-gcc",
                    status="skipped",
                    max_abs_error=None,
                    rmse=None,
                    mae=None,
                    snr_db=None,
                    tolerance=1e-5,
                    note="gcc not found on PATH",
                )
            )
        else:
            flat_p = ",".join(f"{val:.10f}f" for row in masks for val in row)
            flat_s = ",".join(f"{val:.10f}f" for val in vec)
            c_code = (
                "#include <stdio.h>\n"
                "double dot(const float *a, const float *b, int n) {\n"
                "  double s = 0.0; for (int i = 0; i < n; i++) s += (double)a[i] * (double)b[i]; return s;\n"
                "}\n"
                "int main(void) {\n"
                f"  const int K = {num_receivers}, M = {num_masks};\n"
                f"  float P[{num_masks * num_receivers}] = {{ {flat_p} }};\n"
                f"  float s[{num_receivers}] = {{ {flat_s} }};\n"
                "  for (int i = 0; i < M; i++) { double d = dot(&P[i * K], s, K); printf(\"%.10f\\n\", d * d); }\n"
                "  return 0;\n"
                "}\n"
            )
            with tempfile.TemporaryDirectory() as td:
                c_path = Path(td) / "parity_ref.c"
                exe_path = Path(td) / "parity_ref"
                c_path.write_text(c_code, encoding="utf-8")
                subprocess.check_call([gcc, "-O2", "-std=c99", str(c_path), "-o", str(exe_path)])
                out = subprocess.check_output([str(exe_path)], text=True).strip().splitlines()
                c_scores = [float(line) for line in out]
            results.append(
                _evaluate_backend("c99-gcc", ref_scores, c_scores, tolerance=1e-5, note="Compiled C99 reference")
            )

    all_passed = all(r.status != "failed" for r in results)
    return {
        "method": method,
        "num_receivers": num_receivers,
        "num_masks": num_masks,
        "seed": seed,
        "reference": "python-float64",
        "reference_scores": ref_scores,
        "all_passed": all_passed,
        "backends": [r.to_dict() for r in results],
    }


def render_roc_svg(
    curves: Sequence[Tuple[str, ROCResult]],
    title: str = "ROC Curve (Exact Tie-Safe Trapezoidal AUC)",
    width: int = 440,
    height: int = 330,
) -> str:
    """Render inline SVG ROC plot supporting one or multiple mask curves."""
    ml, mr, mt, mb = 54, 24, 42, 48
    pw = width - ml - mr
    ph = height - mt - mb
    palette = ["#38bdf8", "#34d399", "#fbbf24", "#fb7185", "#a78bfa", "#22d3ee", "#f472b6", "#facc15"]

    def _x(v: float) -> float:
        return ml + v * pw

    def _y(v: float) -> float:
        return mt + (1.0 - v) * ph

    safe_title = html.escape(title, quote=True)
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="{safe_title}" '
        f'style="background:#0b1120;border-radius:10px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;">',
        f'<text x="{ml}" y="24" fill="#f1f5f9" font-size="13" font-weight="600">{safe_title}</text>',
    ]

    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = _x(tick)
        py = _y(tick)
        parts.append(f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(
            f'<text x="{px:.1f}" y="{mt + ph + 15}" text-anchor="middle" fill="#94a3b8" font-size="9.5">{tick:.2f}</text>'
        )
        parts.append(
            f'<text x="{ml - 7}" y="{py + 3:.1f}" text-anchor="end" fill="#94a3b8" font-size="9.5">{tick:.2f}</text>'
        )

    # Chance diagonal (AUC = 0.5)
    parts.append(
        f'<line x1="{_x(0):.1f}" y1="{_y(0):.1f}" x2="{_x(1):.1f}" y2="{_y(1):.1f}" '
        f'stroke="#475569" stroke-width="1.2" stroke-dasharray="5,4"/>'
    )

    if not curves:
        parts.append(
            f'<text x="{ml + pw / 2:.1f}" y="{mt + ph / 2:.1f}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11">No ROC data (requires positive &amp; negative classes)</text>'
        )
    else:
        for idx, (name, roc) in enumerate(curves):
            color = palette[idx % len(palette)]
            pts = " ".join(f"{_x(fx):.1f},{_y(ty):.1f}" for fx, ty in zip(roc.fpr, roc.tpr))
            if idx == 0 and len(curves) == 1:
                poly = f"{_x(0):.1f},{_y(0):.1f} {pts} {_x(1):.1f},{_y(0):.1f}"
                parts.append(f'<polygon points="{poly}" fill="{color}" fill-opacity="0.14"/>')
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.1" points="{pts}"/>')
            if len(curves) <= 3:
                parts.append(
                    f'<circle cx="{_x(roc.best_fpr):.1f}" cy="{_y(roc.best_tpr):.1f}" r="4" '
                    f'fill="{color}" stroke="#0b1120" stroke-width="1.2">'
                    f"<title>{html.escape(name, quote=True)} best J={roc.youden_j:.3f} @ T={roc.best_threshold:.4g}</title></circle>"
                )

        # Compact legend (up to 6 entries bottom-right)
        shown = list(curves[:6])
        extra = len(curves) - len(shown)
        rows_leg = len(shown) + (1 if extra > 0 else 0)
        lx = ml + pw - 132
        ly_start = mt + ph - 12 - 14 * rows_leg
        parts.append(
            f'<rect x="{lx - 6:.1f}" y="{ly_start - 10:.1f}" width="134" '
            f'height="{14 * rows_leg + 12}" rx="4" fill="#0f172a" fill-opacity="0.88" stroke="#334155" stroke-width="0.8"/>'
        )
        for idx, (name, roc) in enumerate(shown):
            color = palette[idx % len(palette)]
            ly = ly_start + idx * 14 + 2
            safe_name = html.escape(str(name)[:10], quote=True)
            parts.append(f'<line x1="{lx}" y1="{ly - 3}" x2="{lx + 12}" y2="{ly - 3}" stroke="{color}" stroke-width="2.2"/>')
            parts.append(
                f'<text x="{lx + 17}" y="{ly}" fill="#e2e8f0" font-size="9.5">{safe_name} {roc.auc:.3f}</text>'
            )
        if extra > 0:
            ly = ly_start + len(shown) * 14 + 2
            parts.append(f'<text x="{lx}" y="{ly}" fill="#94a3b8" font-size="9">+{extra} more in table</text>')

    parts.extend(
        [
            f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>',
            f'<text x="{ml + pw / 2:.1f}" y="{height - 10}" text-anchor="middle" fill="#cbd5e1" font-size="10">False Positive Rate (FPR)</text>',
            f'<text x="15" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="10" '
            f'transform="rotate(-90 15 {mt + ph / 2:.1f})">True Positive Rate (TPR)</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts)
