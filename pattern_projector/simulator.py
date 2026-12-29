"""Deterministic bounded matched-filter spatial projection simulator.

Replaces the unbounded `while True` loops and required `mido`/`pynput`/`matplotlib`
imports from legacy PPBB/e2e_demo/run_realtime*.py with a reproducible, headless,
pure-Python simulation producing CSV traces, mock MIDI/HID hit events, and ROC/AUC.
"""

from __future__ import annotations

import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from ._linalg import as_finite_float, dot, norm2, validate_matrix
from .masks import generate_masks
from .metrics import ROCResult, roc_curve

DEFAULT_MIDI_NOTES = (36, 38, 42, 45, 47, 48, 50, 52, 55, 57, 59, 60)
DEFAULT_KEYMAP = {
    "0": "UP",
    "1": "DOWN",
    "2": "LEFT",
    "3": "RIGHT",
    "4": "A",
    "5": "B",
    "6": "X",
    "7": "Y",
    "8": "ENTER",
}


@dataclass(frozen=True)
class ScoreRow:
    """Single matched-filter channel observation at time t."""

    t: float
    active: int  # -1 when no mask is active
    mask_index: int
    score: float


@dataclass(frozen=True)
class HitEvent:
    """Debounced detection event emitted after sustained dwell above threshold."""

    t: float
    mask_index: int
    score: float
    midi_note: int
    velocity: int
    hid_key: str
    ground_truth_active: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "t": round(self.t, 6),
            "mask_index": self.mask_index,
            "score": round(self.score, 6),
            "midi_note": self.midi_note,
            "velocity": self.velocity,
            "hid_key": self.hid_key,
            "ground_truth_active": self.ground_truth_active,
        }


@dataclass(frozen=True)
class SimulationResult:
    """Complete output of a bounded simulation run."""

    masks: List[List[float]]
    method: str
    steps: int
    rate_hz: float
    noise_std: float
    threshold_db: float
    dwell_samples: int
    seed: int
    rows: List[ScoreRow]
    hits: List[HitEvent]
    per_mask_roc: Dict[int, Optional[ROCResult]]
    mean_auc: Optional[float]

    def to_summary_dict(self) -> Dict[str, object]:
        roc_summary: Dict[str, Optional[Dict[str, object]]] = {}
        for idx, res in sorted(self.per_mask_roc.items()):
            roc_summary[str(idx)] = res.to_dict() if res is not None else None
        true_hits = sum(1 for h in self.hits if h.mask_index == h.ground_truth_active)
        false_hits = len(self.hits) - true_hits
        return {
            "method": self.method,
            "num_masks": len(self.masks),
            "num_receivers": len(self.masks[0]),
            "steps": self.steps,
            "rate_hz": self.rate_hz,
            "noise_std": self.noise_std,
            "threshold_db": self.threshold_db,
            "dwell_samples": self.dwell_samples,
            "seed": self.seed,
            "total_rows": len(self.rows),
            "total_hits": len(self.hits),
            "true_hits": true_hits,
            "false_hits": false_hits,
            "mean_auc": self.mean_auc,
            "per_mask_roc": roc_summary,
            "sample_hits": [h.to_dict() for h in self.hits[:25]],
        }


def evaluate_score_rows(rows: Sequence[ScoreRow], num_masks: Optional[int] = None) -> Tuple[Dict[int, Optional[ROCResult]], Optional[float]]:
    """Compute per-mask tie-safe ROC/AUC from score rows (handles empty/single-class)."""
    if not rows:
        return ({}, None)
    m = num_masks if num_masks is not None else (1 + max(r.mask_index for r in rows))
    results: Dict[int, Optional[ROCResult]] = {}
    aucs: List[float] = []
    for i in range(m):
        pos = [r.score for r in rows if r.mask_index == i and r.active == i]
        neg = [r.score for r in rows if r.mask_index == i and r.active != i]
        if pos and neg:
            res = roc_curve(pos, neg)
            results[i] = res
            aucs.append(res.auc)
        else:
            results[i] = None
    mean_auc = (sum(aucs) / float(len(aucs))) if aucs else None
    return (results, mean_auc)


def run_simulation(
    masks: Optional[Sequence[Sequence[float]]] = None,
    method: str = "hadamard",
    num_receivers: int = 8,
    num_masks: int = 8,
    steps: int = 240,
    rate_hz: float = 100.0,
    noise_std: float = 0.08,
    ambient_amp: float = 0.10,
    threshold_db: float = -3.0,
    dwell_ms: int = 30,
    seed: int = 42,
    keymap: Optional[Dict[str, str]] = None,
) -> SimulationResult:
    """Run a bounded deterministic matched-filter projection simulation."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > 100_000:
        raise ValueError(f"steps must be an int in [1, 100000], got {steps!r}")
    rate = as_finite_float(rate_hz, "rate_hz")
    if rate <= 0.0:
        raise ValueError(f"rate_hz must be strictly positive, got {rate}")
    noise = as_finite_float(noise_std, "noise_std")
    if noise < 0.0:
        raise ValueError(f"noise_std must be non-negative, got {noise}")
    ambient = as_finite_float(ambient_amp, "ambient_amp")
    if ambient < 0.0:
        raise ValueError(f"ambient_amp must be non-negative, got {ambient}")
    thr_db = as_finite_float(threshold_db, "threshold_db")
    if isinstance(dwell_ms, bool) or not isinstance(dwell_ms, int) or dwell_ms < 0:
        raise ValueError(f"dwell_ms must be a non-negative int, got {dwell_ms!r}")

    if masks is None:
        bank = generate_masks(
            method=method,
            num_receivers=num_receivers,
            num_masks=num_masks,
            seed=seed,
            normalized=True,
        )
        used_method = method
    else:
        bank = validate_matrix(masks, "masks")
        used_method = "custom"

    m = len(bank)
    k = len(bank[0])
    dwell_n = max(1, int(dwell_ms * rate / 1000.0))
    thr = 10.0 ** (thr_db / 10.0)
    dt = 1.0 / rate
    kmap = dict(DEFAULT_KEYMAP)
    if keymap:
        for key, val in keymap.items():
            if isinstance(key, str) and isinstance(val, str) and val.strip():
                kmap[key] = val.strip()[:16]

    rng = random.Random(seed + 101)
    rows: List[ScoreRow] = []
    hits: List[HitEvent] = []
    dwell_acc = [0] * m

    active: Optional[int] = None
    next_switch = 0

    for step in range(steps):
        if step >= next_switch:
            if rng.random() < 0.65:
                active = rng.randrange(m)
                next_switch = step + rng.randint(max(2, dwell_n + 2), max(4, dwell_n + 10))
            else:
                active = None
                next_switch = step + rng.randint(max(2, dwell_n), max(4, dwell_n + 6))

        # Construct receiver signal vector s in R^K
        s = [0.0] * k
        if active is not None:
            src = bank[active]
            for j in range(k):
                s[j] += src[j]
        if ambient > 0.0:
            amb = [rng.uniform(-1.0, 1.0) for _ in range(k)]
            an = norm2(amb)
            if an > 0.0:
                for j in range(k):
                    s[j] += ambient * (amb[j] / an)
        if noise > 0.0:
            for j in range(k):
                s[j] += rng.gauss(0.0, noise)

        t = step * dt
        gt = -1 if active is None else active
        for i in range(m):
            a = dot(bank[i], s)
            score = a * a
            rows.append(ScoreRow(t=t, active=gt, mask_index=i, score=score))
            if score >= thr:
                dwell_acc[i] += 1
                if dwell_acc[i] >= dwell_n:
                    dwell_acc[i] = 0
                    vel = min(127, max(1, int(round(40.0 + 60.0 * min(score, 1.45)))))
                    hits.append(
                        HitEvent(
                            t=t,
                            mask_index=i,
                            score=score,
                            midi_note=DEFAULT_MIDI_NOTES[i % len(DEFAULT_MIDI_NOTES)],
                            velocity=vel,
                            hid_key=kmap.get(str(i), f"M{i}"),
                            ground_truth_active=gt,
                        )
                    )
            else:
                dwell_acc[i] = 0

    per_mask_roc, mean_auc = evaluate_score_rows(rows, num_masks=m)
    return SimulationResult(
        masks=bank,
        method=used_method,
        steps=steps,
        rate_hz=rate,
        noise_std=noise,
        threshold_db=thr_db,
        dwell_samples=dwell_n,
        seed=seed,
        rows=rows,
        hits=hits,
        per_mask_roc=per_mask_roc,
        mean_auc=mean_auc,
    )


def write_scores_csv(rows: Sequence[ScoreRow], path: Union[str, Path]) -> Path:
    """Write legacy-compatible UTF-8 CSV (`t,active,i,S`)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["t", "active", "i", "S"])
        for r in rows:
            wr.writerow([f"{r.t:.6f}", r.active, r.mask_index, f"{r.score:.8f}"])
    return p


def load_scores_csv(path: Union[str, Path], max_rows: int = 500_000) -> List[ScoreRow]:
    """Safely load legacy-compatible CSV (`t,active,i,S`) with strict validation."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"CSV file not found: {p}")
    if p.stat().st_size > 50 * 1024 * 1024:
        raise ValueError(f"CSV file exceeds 50 MB safety limit: {p}")
    rows: List[ScoreRow] = []
    with p.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        required = {"t", "active", "i", "S"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"CSV must contain columns {sorted(required)}, got {reader.fieldnames!r}")
        for line_no, rec in enumerate(reader, start=2):
            if len(rows) >= max_rows:
                raise ValueError(f"CSV exceeds safety limit of {max_rows} rows")
            try:
                t = float(rec["t"])
                active = int(rec["active"])
                idx = int(rec["i"])
                score = float(rec["S"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid CSV row at line {line_no}: {exc}") from exc
            if not (math.isfinite(t) and math.isfinite(score)):
                raise ValueError(f"Non-finite numeric value at CSV line {line_no}")
            if idx < 0:
                raise ValueError(f"Negative mask index {idx} at CSV line {line_no}")
            rows.append(ScoreRow(t=t, active=active, mask_index=idx, score=score))
    return rows
