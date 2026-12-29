"""Acoustic SPL, propagation, array summing, NIOSH/OSHA dose, and safety interlocks.

Scientific caveats:
- Sound Pressure Level is unweighted (dB SPL re 20 uPa): L_p = 20 log10(p_rms / 20e-6).
- NIOSH REL (Pub. 98-126) and OSHA PEL (29 CFR 1910.95) formally apply to A-weighted
  audible exposure (dBA). Software estimates below DO NOT replace a calibrated Class 1/2
  sound level meter or ultrasonic microphone. Treat uncalibrated array outputs conservatively.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ._linalg import as_finite_float

P_REF_PA = 20e-6  # 20 microPascals — standard air reference (0 dB SPL)

# Regulatory constants
NIOSH_CRITERION_DBA = 85.0
NIOSH_EXCHANGE_DB = 3.0
NIOSH_REF_HOURS = 8.0

OSHA_CRITERION_DBA = 90.0
OSHA_EXCHANGE_DB = 5.0
OSHA_REF_HOURS = 8.0
OSHA_HCP_THRESHOLD_DBA = 80.0
OSHA_PEL_THRESHOLD_DBA = 90.0

CONTINUOUS_LOCKOUT_DB = 115.0
PEAK_IMPULSE_CEILING_DB = 140.0

INTERLOCK_RANK = {
    "OK": 0,
    "CAUTION": 1,
    "WARNING": 2,
    "CRITICAL": 3,
    "LOCKOUT": 4,
}


@dataclass(frozen=True)
class ExposureAssessment:
    """Comprehensive acoustic exposure & regulatory safety assessment."""

    p_rms_pa: float
    p_eq_rms_pa: float
    spl_on_db: float
    leq_db: float
    estimated_peak_db: float
    duty_cycle: float
    distance_m: float
    n_elements: int
    coherent: bool
    duration_hours: float
    niosh_allowed_hours: float
    niosh_dose_pct: float
    niosh_twa_db: float
    osha_allowed_hours: float
    osha_dose_pct: float
    osha_twa_db: float
    interlock_level: str
    warnings: Tuple[str, ...]
    model_disclaimer: str

    def to_dict(self) -> Dict[str, object]:
        def _num(x: float) -> Optional[float]:
            return x if math.isfinite(x) else None

        return {
            "p_rms_pa": self.p_rms_pa,
            "p_eq_rms_pa": self.p_eq_rms_pa,
            "spl_on_db": _num(self.spl_on_db),
            "leq_db": _num(self.leq_db),
            "estimated_peak_db": _num(self.estimated_peak_db),
            "duty_cycle": self.duty_cycle,
            "distance_m": self.distance_m,
            "n_elements": self.n_elements,
            "coherent": self.coherent,
            "duration_hours": self.duration_hours,
            "niosh_allowed_hours": _num(self.niosh_allowed_hours),
            "niosh_dose_pct": self.niosh_dose_pct,
            "niosh_twa_db": _num(self.niosh_twa_db),
            "osha_allowed_hours": _num(self.osha_allowed_hours),
            "osha_dose_pct": self.osha_dose_pct,
            "osha_twa_db": _num(self.osha_twa_db),
            "interlock_level": self.interlock_level,
            "warnings": list(self.warnings),
            "model_disclaimer": self.model_disclaimer,
        }


def spl_from_pressure(p_rms_pa: float) -> float:
    """Exact unweighted SPL: L_p = 20 log10(p_rms / 20 uPa).

    Returns -inf for exact silence (p_rms_pa == 0.0). Raises ValueError on < 0 or NaN/Inf.
    """
    p = as_finite_float(p_rms_pa, "p_rms_pa")
    if p < 0.0:
        raise ValueError(f"RMS pressure must be non-negative, got {p}")
    if p == 0.0:
        return -math.inf
    return 20.0 * math.log10(p / P_REF_PA)


def pressure_from_spl(spl_db: float) -> float:
    """Inverse SPL conversion: p_rms = 20e-6 * 10^(L_p / 20)."""
    level = as_finite_float(spl_db, "spl_db")
    return P_REF_PA * (10.0 ** (level / 20.0))


def vpp_to_vrms(vpp: float, crest_factor: float = math.sqrt(2.0)) -> float:
    """Convert peak-to-peak voltage to RMS voltage (sine default: V_pp / (2 sqrt(2)))."""
    v = as_finite_float(vpp, "vpp")
    cf = as_finite_float(crest_factor, "crest_factor")
    if v < 0.0:
        raise ValueError(f"vpp must be non-negative, got {v}")
    if cf <= 0.0:
        raise ValueError(f"crest_factor must be positive, got {cf}")
    return (0.5 * v) / cf


def sum_spl_incoherent(levels_db: Sequence[float]) -> float:
    """Energy (uncorrelated / random-phase) SPL sum: 10 log10(sum 10^(L_i / 10))."""
    if not levels_db:
        return -math.inf
    vals = []
    for i, lv in enumerate(levels_db):
        if isinstance(lv, bool) or not isinstance(lv, (int, float)) or math.isnan(lv):
            raise ValueError(f"levels_db[{i}] must be a real number, got {lv!r}")
        if math.isinf(lv) and lv > 0:
            return math.inf
        if math.isfinite(lv):
            vals.append(float(lv))
    if not vals:
        return -math.inf
    m = max(vals)
    # Log-sum-exp stabilization avoids overflow at extreme levels.
    total = math.fsum(10.0 ** ((lv - m) / 10.0) for lv in vals)
    return m + 10.0 * math.log10(total)


def sum_spl_coherent(levels_db: Sequence[float]) -> float:
    """Pressure (in-phase coherent) SPL sum: 20 log10(sum 10^(L_i / 20))."""
    if not levels_db:
        return -math.inf
    vals = []
    for i, lv in enumerate(levels_db):
        if isinstance(lv, bool) or not isinstance(lv, (int, float)) or math.isnan(lv):
            raise ValueError(f"levels_db[{i}] must be a real number, got {lv!r}")
        if math.isinf(lv) and lv > 0:
            return math.inf
        if math.isfinite(lv):
            vals.append(float(lv))
    if not vals:
        return -math.inf
    m = max(vals)
    total = math.fsum(10.0 ** ((lv - m) / 20.0) for lv in vals)
    return m + 20.0 * math.log10(total)


def sum_phasors_spl(amplitudes_pa: Sequence[float], phases_rad: Sequence[float]) -> float:
    """Exact complex phasor acoustic pressure sum converted to dB SPL."""
    if len(amplitudes_pa) != len(phases_rad):
        raise ValueError("amplitudes_pa and phases_rad must have equal length")
    if not amplitudes_pa:
        return -math.inf
    re = 0.0
    im = 0.0
    total_amp = 0.0
    for i, (amp, phi) in enumerate(zip(amplitudes_pa, phases_rad)):
        a = as_finite_float(amp, f"amplitudes_pa[{i}]")
        p = as_finite_float(phi, f"phases_rad[{i}]")
        if a < 0.0:
            raise ValueError(f"amplitudes_pa[{i}] must be non-negative, got {a}")
        total_amp += a
        re += a * math.cos(p)
        im += a * math.sin(p)
    mag = math.hypot(re, im)
    # Suppress IEEE-754 sin(pi) ~ 1.22e-16 residual noise on exact destructive cancellation.
    if total_amp > 0.0 and mag <= 1e-14 * total_amp:
        return -math.inf
    return spl_from_pressure(mag)


def inverse_square_attenuation(
    spl_ref_db: float,
    distance_m: float,
    ref_distance_m: float = 1.0,
    air_absorption_db_per_m: float = 0.0,
) -> float:
    """Free-field spherical spreading: L(r) = L(r0) - 20 log10(r/r0) - alpha*(r - r0)."""
    r = as_finite_float(distance_m, "distance_m")
    r0 = as_finite_float(ref_distance_m, "ref_distance_m")
    alpha = as_finite_float(air_absorption_db_per_m, "air_absorption_db_per_m")
    if r <= 0.0 or r0 <= 0.0:
        raise ValueError("distance_m and ref_distance_m must be strictly positive")
    if alpha < 0.0:
        raise ValueError("air_absorption_db_per_m must be non-negative")
    if isinstance(spl_ref_db, float) and math.isinf(spl_ref_db) and spl_ref_db < 0:
        return -math.inf
    l0 = as_finite_float(spl_ref_db, "spl_ref_db")
    return l0 - 20.0 * math.log10(r / r0) - alpha * (r - r0)


def duty_cycle_leq(spl_on_db: float, duty_cycle: float) -> float:
    """Time-averaged equivalent SPL for pulsed drive: L_eq = L_on + 10 log10(D)."""
    d = as_finite_float(duty_cycle, "duty_cycle")
    if d <= 0.0 or d > 1.0:
        raise ValueError(f"duty_cycle must be in (0, 1], got {d}")
    if isinstance(spl_on_db, float) and math.isinf(spl_on_db) and spl_on_db < 0:
        return -math.inf
    l_on = as_finite_float(spl_on_db, "spl_on_db")
    return l_on + 10.0 * math.log10(d)


def estimate_array_pressure_pa(
    n_elements: int,
    vpp: float,
    distance_m: float,
    sensitivity_pa_per_vrms_at_1m: float = 0.02,
    coherent: bool = True,
    crest_factor: float = math.sqrt(2.0),
    air_absorption_db_per_m: float = 0.0,
) -> float:
    """Parametric free-field RMS pressure estimator for an N-element transducer array.

    Replaces the legacy ungrounded magic constant `0.1 * N * Vpp / R` with explicit
    transducer sensitivity (Pa/V_rms at 1 m), waveform crest factor, coherent (N) vs
    incoherent (sqrt(N)) array gain, spherical 1/r spreading, and optional air absorption.
    """
    if isinstance(n_elements, bool) or not isinstance(n_elements, int) or n_elements < 1:
        raise ValueError(f"n_elements must be a positive int, got {n_elements!r}")
    sens = as_finite_float(sensitivity_pa_per_vrms_at_1m, "sensitivity_pa_per_vrms_at_1m")
    if sens < 0.0:
        raise ValueError("sensitivity_pa_per_vrms_at_1m must be non-negative")
    r = as_finite_float(distance_m, "distance_m")
    alpha = as_finite_float(air_absorption_db_per_m, "air_absorption_db_per_m")
    if r <= 0.0:
        raise ValueError(f"distance_m must be strictly positive, got {r}")
    if alpha < 0.0:
        raise ValueError(f"air_absorption_db_per_m must be non-negative, got {alpha}")

    v_rms = vpp_to_vrms(vpp, crest_factor=crest_factor)
    p_single_1m = sens * v_rms
    array_gain = float(n_elements) if coherent else math.sqrt(float(n_elements))
    p_dist = (p_single_1m * array_gain) / r
    if alpha > 0.0 and p_dist > 0.0:
        # Attenuate relative to 1 m reference for distances beyond 1 m (never amplify).
        attn_db = alpha * max(0.0, r - 1.0)
        p_dist *= 10.0 ** (-attn_db / 20.0)
    return p_dist


def allowed_exposure_hours(
    level_dba: float,
    criterion_db: float,
    exchange_db: float,
    ref_hours: float = 8.0,
    threshold_db: Optional[float] = None,
) -> float:
    """Compute permissible exposure duration T = ref_hours / 2^((L - L_c) / q)."""
    if isinstance(level_dba, float) and math.isinf(level_dba) and level_dba < 0:
        return math.inf
    lv = as_finite_float(level_dba, "level_dba")
    if exchange_db <= 0.0 or ref_hours <= 0.0:
        raise ValueError("exchange_db and ref_hours must be strictly positive")
    if threshold_db is not None and lv < threshold_db:
        return math.inf
    return ref_hours / (2.0 ** ((lv - criterion_db) / exchange_db))


def niosh_allowed_hours(level_dba: float, threshold_db: Optional[float] = None) -> float:
    """NIOSH REL (85 dBA / 3 dB exchange): T = 8 / 2^((L - 85) / 3) hours."""
    return allowed_exposure_hours(
        level_dba,
        criterion_db=NIOSH_CRITERION_DBA,
        exchange_db=NIOSH_EXCHANGE_DB,
        ref_hours=NIOSH_REF_HOURS,
        threshold_db=threshold_db,
    )


def osha_allowed_hours(
    level_dba: float,
    threshold_db: Optional[float] = OSHA_HCP_THRESHOLD_DBA,
) -> float:
    """OSHA 29 CFR 1910.95 (90 dBA / 5 dB exchange): T = 8 / 2^((L - 90) / 5) hours.

    Default threshold_db=80.0 matches the OSHA Hearing Conservation Action Level
    integrator. Pass threshold_db=90.0 for PEL-only integration or None for the raw curve.
    """
    return allowed_exposure_hours(
        level_dba,
        criterion_db=OSHA_CRITERION_DBA,
        exchange_db=OSHA_EXCHANGE_DB,
        ref_hours=OSHA_REF_HOURS,
        threshold_db=threshold_db,
    )


def compute_noise_dose(
    events: Sequence[Tuple[float, float]],
    criterion_db: float,
    exchange_db: float,
    ref_hours: float = 8.0,
    threshold_db: Optional[float] = None,
) -> Tuple[float, float]:
    """Compute cumulative noise dose (%) and 8-hour TWA (dBA) from (level, hours) pairs."""
    if not events:
        return (0.0, -math.inf)
    dose_frac = 0.0
    for i, (lv, hrs) in enumerate(events):
        h = as_finite_float(hrs, f"events[{i}].hours")
        if h < 0.0:
            raise ValueError(f"Exposure duration must be non-negative, got {h}")
        if h == 0.0:
            continue
        t_allow = allowed_exposure_hours(
            lv,
            criterion_db=criterion_db,
            exchange_db=exchange_db,
            ref_hours=ref_hours,
            threshold_db=threshold_db,
        )
        if math.isfinite(t_allow) and t_allow > 0.0:
            dose_frac += h / t_allow
        elif t_allow == 0.0:
            dose_frac = math.inf

    dose_pct = 100.0 * dose_frac
    if dose_pct <= 0.0:
        return (0.0, -math.inf)
    if math.isinf(dose_pct):
        return (math.inf, math.inf)
    twa = criterion_db + (exchange_db / math.log10(2.0)) * math.log10(dose_pct / 100.0)
    return (dose_pct, twa)


def assess_exposure(
    n_elements: int = 16,
    vpp: float = 20.0,
    distance_m: float = 0.5,
    sensitivity_pa_per_vrms_at_1m: float = 0.02,
    coherent: bool = True,
    duty_cycle: float = 1.0,
    duration_hours: float = 1.0,
    crest_factor: float = math.sqrt(2.0),
    air_absorption_db_per_m: float = 0.0,
    osha_threshold_db: Optional[float] = OSHA_HCP_THRESHOLD_DBA,
) -> ExposureAssessment:
    """Run complete acoustic SPL + NIOSH/OSHA dose + interlock analysis."""
    dur = as_finite_float(duration_hours, "duration_hours")
    if dur < 0.0:
        raise ValueError(f"duration_hours must be non-negative, got {dur}")

    p_on = estimate_array_pressure_pa(
        n_elements=n_elements,
        vpp=vpp,
        distance_m=distance_m,
        sensitivity_pa_per_vrms_at_1m=sensitivity_pa_per_vrms_at_1m,
        coherent=coherent,
        crest_factor=crest_factor,
        air_absorption_db_per_m=air_absorption_db_per_m,
    )
    spl_on = spl_from_pressure(p_on)
    leq = duty_cycle_leq(spl_on, duty_cycle)
    peak_db = spl_on + 20.0 * math.log10(crest_factor) if math.isfinite(spl_on) else -math.inf

    t_niosh = niosh_allowed_hours(leq)
    d_niosh, twa_niosh = compute_noise_dose(
        [(leq, dur)],
        criterion_db=NIOSH_CRITERION_DBA,
        exchange_db=NIOSH_EXCHANGE_DB,
        ref_hours=NIOSH_REF_HOURS,
        threshold_db=None,
    )

    t_osha = osha_allowed_hours(leq, threshold_db=osha_threshold_db)
    d_osha, twa_osha = compute_noise_dose(
        [(leq, dur)],
        criterion_db=OSHA_CRITERION_DBA,
        exchange_db=OSHA_EXCHANGE_DB,
        ref_hours=OSHA_REF_HOURS,
        threshold_db=osha_threshold_db,
    )

    warnings: List[str] = []
    level = "OK"

    def _bump(new_level: str, msg: str) -> None:
        nonlocal level
        if INTERLOCK_RANK[new_level] > INTERLOCK_RANK[level]:
            level = new_level
        warnings.append(msg)

    if peak_db >= PEAK_IMPULSE_CEILING_DB:
        _bump(
            "LOCKOUT",
            f"Peak pressure {peak_db:.1f} dB SPL >= {PEAK_IMPULSE_CEILING_DB:.0f} dB impulse ceiling. "
            "HARD INTERLOCK: do not energize unprotected.",
        )
    if leq >= CONTINUOUS_LOCKOUT_DB:
        _bump(
            "LOCKOUT",
            f"Continuous L_eq {leq:.1f} dB >= {CONTINUOUS_LOCKOUT_DB:.0f} dB ceiling. "
            "HARD INTERLOCK: mandatory attenuation/enclosure and hearing protection.",
        )
    if leq >= OSHA_CRITERION_DBA or d_osha >= 100.0:
        _bump(
            "CRITICAL",
            f"Exceeds OSHA PEL baseline (L_eq={leq:.1f} dB, {dur:g}h dose={d_osha:.1f}%). "
            "Reduce drive, duty cycle, or exposure time.",
        )
    elif leq >= NIOSH_CRITERION_DBA or d_niosh >= 100.0:
        _bump(
            "WARNING",
            f"Exceeds NIOSH REL baseline (L_eq={leq:.1f} dB, {dur:g}h dose={d_niosh:.1f}%). "
            "Hearing protection / exposure limit advised.",
        )
    elif leq >= OSHA_HCP_THRESHOLD_DBA or d_osha >= 50.0 or d_niosh >= 50.0:
        _bump(
            "CAUTION",
            f"Approaching exposure action threshold (L_eq={leq:.1f} dB, NIOSH dose={d_niosh:.1f}%).",
        )

    if duty_cycle < 1.0 and spl_on >= CONTINUOUS_LOCKOUT_DB and leq < CONTINUOUS_LOCKOUT_DB:
        warnings.append(
            f"Duty cycling lowers L_eq to {leq:.1f} dB, but instantaneous on-level remains "
            f"{spl_on:.1f} dB SPL (peak risk is NOT eliminated)."
        )

    disclaimer = (
        "Unweighted free-field estimate (dB SPL re 20 uPa) using parametric sensitivity. "
        "NIOSH/OSHA limits assume A-weighted audible noise (dBA); ultrasonic (>20 kHz) hazards "
        "require calibrated ultrasonic instrumentation."
    )

    return ExposureAssessment(
        p_rms_pa=p_on,
        p_eq_rms_pa=p_on * math.sqrt(duty_cycle),
        spl_on_db=spl_on,
        leq_db=leq,
        estimated_peak_db=peak_db,
        duty_cycle=duty_cycle,
        distance_m=distance_m,
        n_elements=n_elements,
        coherent=coherent,
        duration_hours=dur,
        niosh_allowed_hours=t_niosh,
        niosh_dose_pct=d_niosh,
        niosh_twa_db=twa_niosh,
        osha_allowed_hours=t_osha,
        osha_dose_pct=d_osha,
        osha_twa_db=twa_osha,
        interlock_level=level,
        warnings=tuple(warnings),
        model_disclaimer=disclaimer,
    )


def render_exposure_svg(
    spl_on_db: float,
    active_duty: float = 1.0,
    title: str = "Equivalent SPL vs Duty Cycle (NIOSH / OSHA)",
    width: int = 480,
    height: int = 290,
) -> str:
    """Render inline SVG curve of L_eq vs duty cycle with NIOSH/OSHA/Lockout thresholds."""
    ml, mr, mt, mb = 56, 24, 42, 46
    pw = width - ml - mr
    ph = height - mt - mb

    duties = [i / 100.0 for i in range(5, 101, 5)]
    if math.isfinite(spl_on_db):
        ys = [duty_cycle_leq(spl_on_db, d) for d in duties]
    else:
        ys = [0.0 for _ in duties]

    y_min = min(55.0, min(ys) - 5.0)
    y_max = max(122.0, max(ys) + 5.0)
    if y_max <= y_min:
        y_max = y_min + 10.0

    def _x(d: float) -> float:
        return ml + (d / 1.0) * pw

    def _y(lv: float) -> float:
        return mt + (1.0 - (lv - y_min) / (y_max - y_min)) * ph

    safe_title = html.escape(title, quote=True)
    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="{safe_title}" '
        f'style="background:#0b1120;border-radius:10px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;">',
        f'<text x="{ml}" y="24" fill="#f1f5f9" font-size="13" font-weight="600">{safe_title}</text>',
    ]

    # Risk shading band above 115 dB
    if y_max > CONTINUOUS_LOCKOUT_DB:
        yb = _y(y_max)
        ye = _y(max(y_min, CONTINUOUS_LOCKOUT_DB))
        parts.append(
            f'<rect x="{ml}" y="{yb:.1f}" width="{pw}" height="{max(0.0, ye - yb):.1f}" '
            f'fill="#fb7185" fill-opacity="0.12"/>'
        )
    # Warning band 85-90 dB
    y90 = _y(min(y_max, max(y_min, OSHA_CRITERION_DBA)))
    y85 = _y(min(y_max, max(y_min, NIOSH_CRITERION_DBA)))
    parts.append(
        f'<rect x="{ml}" y="{y90:.1f}" width="{pw}" height="{max(0.0, y85 - y90):.1f}" '
        f'fill="#fbbf24" fill-opacity="0.10"/>'
    )

    # Axes grid
    for d in (0.0, 0.25, 0.5, 0.75, 1.0):
        px = _x(d)
        parts.append(
            f'<line x1="{px:.1f}" y1="{mt}" x2="{px:.1f}" y2="{mt + ph}" stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{px:.1f}" y="{mt + ph + 16}" text-anchor="middle" fill="#94a3b8" font-size="9.5">'
            f'{int(d * 100)}%</text>'
        )

    span = y_max - y_min
    step_db = 10 if span <= 100 else (20 if span <= 200 else 40)
    for lv in range(int(math.ceil(y_min / float(step_db)) * step_db), int(y_max) + 1, step_db):
        py = _y(float(lv))
        parts.append(
            f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#1e293b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ml - 7}" y="{py + 3:.1f}" text-anchor="end" fill="#94a3b8" font-size="9.5">{lv}</text>'
        )

    # Regulatory threshold lines
    for thresh, label, color in (
        (NIOSH_CRITERION_DBA, "NIOSH 85", "#fbbf24"),
        (OSHA_CRITERION_DBA, "OSHA 90", "#fb923c"),
        (CONTINUOUS_LOCKOUT_DB, "LOCK 115", "#fb7185"),
    ):
        if y_min <= thresh <= y_max:
            py = _y(thresh)
            parts.append(
                f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" '
                f'stroke="{color}" stroke-width="1.2" stroke-dasharray="5,4"/>'
            )
            parts.append(
                f'<text x="{ml + pw - 3}" y="{py - 4:.1f}" text-anchor="end" '
                f'fill="{color}" font-size="9" font-weight="600">{label}</text>'
            )

    if math.isfinite(spl_on_db):
        pts = " ".join(f"{_x(d):.1f},{_y(lv):.1f}" for d, lv in zip(duties, ys))
        parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.4" points="{pts}"/>')
        ad = max(0.05, min(1.0, active_duty))
        alv = duty_cycle_leq(spl_on_db, ad)
        parts.append(
            f'<circle cx="{_x(ad):.1f}" cy="{_y(alv):.1f}" r="5" fill="#34d399" stroke="#0b1120" stroke-width="1.5">'
            f"<title>Operating point: duty={ad:.0%}, L_eq={alv:.1f} dB SPL</title></circle>"
        )
    else:
        parts.append(
            f'<text x="{ml + pw / 2:.1f}" y="{mt + ph / 2:.1f}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11">Zero acoustic output (-inf dB SPL)</text>'
        )

    parts.extend(
        [
            f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>',
            f'<text x="{ml + pw / 2:.1f}" y="{height - 10}" text-anchor="middle" fill="#cbd5e1" font-size="10">Duty Cycle (%)</text>',
            f'<text x="15" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#cbd5e1" font-size="10" '
            f'transform="rotate(-90 15 {mt + ph / 2:.1f})">L_eq (dB SPL re 20 uPa)</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts)
