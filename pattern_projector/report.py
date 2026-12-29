"""Single-file, zero-CDN, XSS-safe HTML5 forensic report generator.

Includes strict Content-Security-Policy header (`default-src 'none'; style-src 'unsafe-inline';`),
complete HTML/attribute escaping, inline SVG plots (crosstalk matrix, SPL/NIOSH/OSHA curve,
ROC curve, optional score trace), and a print-friendly lab-notebook stylesheet.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from .masks import CrosstalkReport, analyze_masks, generate_masks, render_crosstalk_svg
from .metrics import ROCResult, render_roc_svg, run_parity_check
from .safety import ExposureAssessment, assess_exposure, render_exposure_svg
from .simulator import ScoreRow, evaluate_score_rows, run_simulation

_INTERLOCK_COLORS = {
    "OK": "#34d399",
    "CAUTION": "#fbbf24",
    "WARNING": "#fb923c",
    "CRITICAL": "#f97316",
    "LOCKOUT": "#fb7185",
}


def render_score_trace_svg(
    rows: Sequence[ScoreRow],
    title: str = "Matched-Filter Score Traces S_i(t)",
    max_masks: int = 4,
    max_points_per_mask: int = 160,
    width: int = 860,
    height: int = 230,
) -> str:
    """Render inline SVG time-series trace of up to `max_masks` channels."""
    ml, mr, mt, mb = 54, 24, 38, 40
    pw = width - ml - mr
    ph = height - mt - mb
    palette = ["#38bdf8", "#34d399", "#fbbf24", "#fb7185"]
    safe_title = html.escape(title, quote=True)

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" role="img" aria-label="{safe_title}" '
        f'style="background:#0b1120;border-radius:10px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;">',
        f'<text x="{ml}" y="22" fill="#f1f5f9" font-size="13" font-weight="600">{safe_title}</text>',
    ]

    if not rows:
        parts.append(
            f'<text x="{ml + pw / 2:.1f}" y="{mt + ph / 2:.1f}" text-anchor="middle" '
            f'fill="#94a3b8" font-size="11">No score trace rows available</text></svg>'
        )
        return "\n".join(parts)

    by_mask: Dict[int, List[Tuple[float, float]]] = {}
    t_min = math.inf
    t_max = -math.inf
    s_max = 1.0
    for r in rows:
        t_min = min(t_min, r.t)
        t_max = max(t_max, r.t)
        s_max = max(s_max, r.score)
        by_mask.setdefault(r.mask_index, []).append((r.t, r.score))

    if t_max <= t_min:
        t_max = t_min + 1.0

    def _x(t: float) -> float:
        return ml + ((t - t_min) / (t_max - t_min)) * pw

    def _y(s: float) -> float:
        return mt + (1.0 - (s / s_max)) * ph

    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        py = mt + (1.0 - frac) * ph
        parts.append(f'<line x1="{ml}" y1="{py:.1f}" x2="{ml + pw}" y2="{py:.1f}" stroke="#1e293b" stroke-width="1"/>')
        parts.append(
            f'<text x="{ml - 7}" y="{py + 3:.1f}" text-anchor="end" fill="#94a3b8" font-size="9">'
            f'{s_max * frac:.2f}</text>'
        )

    mask_ids = sorted(by_mask.keys())[:max_masks]
    hidden_count = max(0, len(by_mask) - len(mask_ids))
    for idx, mid in enumerate(mask_ids):
        pts = by_mask[mid]
        stride = max(1, len(pts) // max_points_per_mask)
        sampled = pts[::stride]
        poly = " ".join(f"{_x(t):.1f},{_y(s):.1f}" for t, s in sampled)
        color = palette[idx % len(palette)]
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.6" stroke-opacity="0.9" points="{poly}"/>')
        lx = ml + idx * 78
        parts.append(f'<rect x="{lx}" y="{height - 16}" width="12" height="3" fill="{color}"/>')
        parts.append(f'<text x="{lx + 16}" y="{height - 11}" fill="#cbd5e1" font-size="9.5">S[{mid}]</text>')
    if hidden_count > 0:
        lx = ml + len(mask_ids) * 78
        parts.append(f'<text x="{lx}" y="{height - 11}" fill="#94a3b8" font-size="9.5">(+{hidden_count} more channels)</text>')

    parts.extend(
        [
            f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1"/>',
            f'<text x="{ml + pw:.1f}" y="{height - 11}" text-anchor="end" fill="#94a3b8" font-size="9.5">'
            f't in [{t_min:.2f}s, {t_max:.2f}s]</text>',
            "</svg>",
        ]
    )
    return "\n".join(parts)


def generate_html_report(
    title: str = "Pattern Projector Blackbox — Forensic Report",
    crosstalk: Optional[CrosstalkReport] = None,
    exposure: Optional[ExposureAssessment] = None,
    roc_curves: Optional[Sequence[Tuple[str, ROCResult]]] = None,
    score_rows: Optional[Sequence[ScoreRow]] = None,
    parity_report: Optional[Dict[str, object]] = None,
    notes: Optional[Sequence[str]] = None,
    out_path: Optional[Union[str, Path]] = None,
) -> str:
    """Build a self-contained, zero-CDN, XSS-safe HTML5 forensic report.

    When sections are omitted, generates a deterministic default Hadamard/safety/ROC demo
    so callers can immediately produce a rich standalone bench report offline.
    """
    if crosstalk is None:
        crosstalk = analyze_masks(generate_masks("hadamard", num_receivers=8, num_masks=8, normalized=True))
    if exposure is None:
        exposure = assess_exposure(
            n_elements=16,
            vpp=20.0,
            distance_m=0.5,
            sensitivity_pa_per_vrms_at_1m=0.02,
            coherent=True,
            duty_cycle=0.25,
            duration_hours=1.0,
        )
    if roc_curves is None and score_rows is None:
        sim = run_simulation(method="hadamard", num_receivers=8, num_masks=8, steps=200, seed=42)
        score_rows = sim.rows
        roc_curves = [
            (f"Mask {i}", res) for i, res in sorted(sim.per_mask_roc.items()) if res is not None
        ]
    elif roc_curves is None and score_rows is not None:
        pmr, _ = evaluate_score_rows(score_rows)
        roc_curves = [(f"Mask {i}", res) for i, res in sorted(pmr.items()) if res is not None]

    if parity_report is None:
        parity_report = run_parity_check(num_receivers=8, num_masks=8, seed=42, include_c=False)

    safe_title = html.escape(title, quote=True)
    svg_gram = render_crosstalk_svg(crosstalk, title=f"Gram / Crosstalk Matrix ({crosstalk.num_masks}×{crosstalk.num_receivers})")
    svg_spl = render_exposure_svg(exposure.spl_on_db, active_duty=exposure.duty_cycle)
    svg_roc = render_roc_svg(roc_curves or [])
    svg_trace = render_score_trace_svg(score_rows or [])

    interlock_color = _INTERLOCK_COLORS.get(exposure.interlock_level, "#94a3b8")
    safe_interlock = html.escape(exposure.interlock_level, quote=True)

    mean_auc = (
        sum(r.auc for _, r in roc_curves) / float(len(roc_curves))
        if roc_curves
        else float("nan")
    )
    mean_auc_str = "n/a" if math.isnan(mean_auc) else f"{mean_auc:.4f}"
    leq_str = "-inf" if not math.isfinite(exposure.leq_db) else f"{exposure.leq_db:.1f} dB"
    cond_str = "inf" if math.isinf(crosstalk.condition_number) else f"{crosstalk.condition_number:.3f}"
    niosh_t = "inf" if math.isinf(exposure.niosh_allowed_hours) else f"{exposure.niosh_allowed_hours:.2f} h"
    osha_t = "inf" if math.isinf(exposure.osha_allowed_hours) else f"{exposure.osha_allowed_hours:.2f} h"

    # Build warnings block
    if exposure.warnings:
        warn_items = "".join(f"<li>{html.escape(w, quote=True)}</li>" for w in exposure.warnings)
        warnings_html = f'<div class="callout" style="border-color:{interlock_color};"><strong>Safety Interlock ({safe_interlock})</strong><ul>{warn_items}</ul></div>'
    else:
        warnings_html = f'<div class="callout" style="border-color:#34d399;"><strong>Safety Interlock (OK)</strong><p>Within nominal continuous exposure baseline for modeled distance and duty cycle.</p></div>'

    # ROC table rows
    roc_rows_html: List[str] = []
    for name, res in (roc_curves or []):
        roc_rows_html.append(
            "<tr>"
            f"<td>{html.escape(str(name), quote=True)}</td>"
            f"<td>{res.auc:.4f}</td>"
            f"<td>{res.n_pos}</td>"
            f"<td>{res.n_neg}</td>"
            f"<td>{res.youden_j:.3f}</td>"
            f"<td>{res.best_threshold:.4f}</td>"
            "</tr>"
        )
    if not roc_rows_html:
        roc_rows_html.append('<tr><td colspan="6" class="muted">No dual-class ROC data available.</td></tr>')

    # Parity table rows
    parity_rows_html: List[str] = []
    backends = parity_report.get("backends", [])
    if isinstance(backends, list):
        for b in backends:
            if not isinstance(b, dict):
                continue
            status = str(b.get("status", "unknown"))
            st_color = "#34d399" if status == "passed" else ("#fbbf24" if status == "skipped" else "#fb7185")
            max_e = b.get("max_abs_error")
            rmse_v = b.get("rmse")
            snr_v = b.get("snr_db")
            max_e_s = "—" if max_e is None else f"{float(max_e):.3e}"
            rmse_s = "—" if rmse_v is None else f"{float(rmse_v):.3e}"
            snr_s = "inf / —" if snr_v is None else f"{float(snr_v):.1f} dB"
            parity_rows_html.append(
                "<tr>"
                f"<td>{html.escape(str(b.get('backend', '')), quote=True)}</td>"
                f'<td style="color:{st_color};font-weight:600;">{html.escape(status.upper(), quote=True)}</td>'
                f"<td>{max_e_s}</td>"
                f"<td>{rmse_s}</td>"
                f"<td>{snr_s}</td>"
                f'<td class="muted">{html.escape(str(b.get("note", "")), quote=True)}</td>'
                "</tr>"
            )

    notes_html = ""
    if notes:
        items = "".join(f"<li>{html.escape(str(n), quote=True)}</li>" for n in notes)
        notes_html = f'<section class="card"><h2>Run Notes</h2><ul>{items}</ul></section>'

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:;">
  <title>{safe_title}</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #090d16;
      --card: #0f172a;
      --border: #1e293b;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; padding: 28px 20px 48px;
      background: var(--bg); color: var(--text);
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; }}
    header {{
      border: 1px solid var(--border); background: linear-gradient(135deg,#0f172a,#0b1324);
      border-radius: 14px; padding: 22px 26px; margin-bottom: 18px;
    }}
    h1 {{ margin: 0 0 6px; font-size: 1.45rem; letter-spacing: -0.02em; }}
    h2 {{ margin: 0 0 12px; font-size: 1.05rem; color: #f1f5f9; }}
    .sub {{ color: var(--muted); font-size: 0.9rem; margin: 0; }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px; margin-bottom: 18px;
    }}
    .kpi {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
    }}
    .kpi-label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi-val {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 1.3rem; font-weight: 700; margin-top: 4px; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 16px; margin-bottom: 16px; }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 12px;
      padding: 16px; margin-bottom: 16px; overflow-x: auto;
    }}
    .callout {{
      background: #0b1120; border: 1px solid var(--border); border-left-width: 4px;
      border-radius: 10px; padding: 12px 16px; margin-bottom: 18px; font-size: 0.9rem;
    }}
    .callout ul {{ margin: 6px 0 0 18px; padding: 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; }}
    th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }}
    th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
    .muted {{ color: var(--muted); }}
    footer {{ color: var(--muted); font-size: 0.8rem; margin-top: 20px; border-top: 1px solid var(--border); padding-top: 12px; }}
    @media print {{
      body {{ background: #fff; color: #111; padding: 0; }}
      header, .card, .kpi, .callout {{ background: #fff; border-color: #cbd5e1; color: #111; break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <h1>{safe_title}</h1>
      <p class="sub">Single-file offline forensic report · Zero CDN · Strict CSP · All plots inline SVG · pattern-projector v1.0.0</p>
    </header>

    {warnings_html}

    <section class="kpis">
      <div class="kpi"><div class="kpi-label">Mask Crosstalk (max |offdiag|)</div><div class="kpi-val">{crosstalk.max_abs_offdiag:.2e}</div></div>
      <div class="kpi"><div class="kpi-label">Condition Number κ(M)</div><div class="kpi-val">{cond_str}</div></div>
      <div class="kpi"><div class="kpi-label">Modeled L_eq ({exposure.duty_cycle:.0%} duty)</div><div class="kpi-val">{leq_str}</div></div>
      <div class="kpi"><div class="kpi-label">NIOSH / OSHA Allowed</div><div class="kpi-val" style="font-size:1.02rem;">{niosh_t} / {osha_t}</div></div>
      <div class="kpi"><div class="kpi-label">Mean ROC AUC</div><div class="kpi-val" style="color:#38bdf8;">{mean_auc_str}</div></div>
    </section>

    <div class="grid-2">
      <section class="card"><h2>Orthogonal Mask Crosstalk Matrix</h2>{svg_gram}</section>
      <section class="card"><h2>Acoustic SPL &amp; Regulatory Limits</h2>{svg_spl}</section>
    </div>

    <div class="grid-2">
      <section class="card"><h2>ROC Performance (Tie-Safe Trapezoidal)</h2>{svg_roc}</section>
      <section class="card">
        <h2>Per-Mask ROC / AUC Summary</h2>
        <table>
          <thead><tr><th>Mask</th><th>AUC</th><th>Pos</th><th>Neg</th><th>Youden J</th><th>Best Thr</th></tr></thead>
          <tbody>{"".join(roc_rows_html)}</tbody>
        </table>
      </section>
    </div>

    <section class="card"><h2>Matched-Filter Score Traces S_i(t)</h2>{svg_trace}</section>

    <section class="card">
      <h2>Numerical Parity Verification ({html.escape(str(parity_report.get("method", "")), quote=True)}, ref=python-float64)</h2>
      <table>
        <thead><tr><th>Backend</th><th>Status</th><th>Max Abs Err</th><th>RMSE</th><th>SNR</th><th>Note</th></tr></thead>
        <tbody>{"".join(parity_rows_html)}</tbody>
      </table>
    </section>

    {notes_html}

    <footer>
      <strong>Safety Disclaimer:</strong> {html.escape(exposure.model_disclaimer, quote=True)}<br>
      Generated offline by <code>pattern_projector.report</code> · Author: Aaron Blevens (ablevens76) · MIT License.
    </footer>
  </div>
</body>
</html>
"""
    if out_path is not None:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html_doc, encoding="utf-8")
    return html_doc
