"""Command-line interface for the Pattern Projector Blackbox scientific toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from . import __version__
from .blender_io import (
    build_mask_bundle,
    dump_json_strict,
    generate_blender_script,
    load_json_strict,
    profile_geometry_summary,
    validate_mask_bundle,
    validate_profile,
)
from .masks import analyze_masks, generate_masks, render_crosstalk_svg
from .metrics import run_parity_check
from .report import generate_html_report
from .safety import assess_exposure, render_exposure_svg
from .simulator import evaluate_score_rows, load_scores_csv, run_simulation, write_scores_csv


def _print_json(obj: object) -> None:
    print(json.dumps(obj, indent=2, allow_nan=False))


def _cmd_masks(args: argparse.Namespace) -> int:
    masks = generate_masks(
        method=args.method,
        num_receivers=args.k,
        num_masks=args.m,
        seed=args.seed,
        normalized=not args.unnormalized,
        sequency_ordered=not args.natural_order,
    )
    rep = analyze_masks(masks)
    if args.out_json:
        bundle = build_mask_bundle(
            masks,
            profile_name=args.profile_name,
            method=args.method,
            normalized=not args.unnormalized,
            metadata={"seed": args.seed, "crosstalk": rep.to_dict()},
        )
        dump_json_strict(bundle, args.out_json)
    if args.out_svg:
        out_p = Path(args.out_svg)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(render_crosstalk_svg(rep), encoding="utf-8")
    _print_json(
        {
            "method": args.method,
            "normalized": not args.unnormalized,
            **rep.to_dict(),
        }
    )
    return 0


def _cmd_safety(args: argparse.Namespace) -> int:
    res = assess_exposure(
        n_elements=args.n,
        vpp=args.vpp,
        distance_m=args.distance,
        sensitivity_pa_per_vrms_at_1m=args.sensitivity,
        coherent=args.coherent,
        duty_cycle=args.duty,
        duration_hours=args.hours,
        air_absorption_db_per_m=args.air_abs,
    )
    if args.out_json:
        dump_json_strict(res.to_dict(), args.out_json)
    if args.out_svg:
        out_p = Path(args.out_svg)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(render_exposure_svg(res.spl_on_db, active_duty=args.duty), encoding="utf-8")
    _print_json(res.to_dict())
    return 0


def _cmd_simulate(args: argparse.Namespace) -> int:
    masks = None
    if args.masks_json:
        bundle = validate_mask_bundle(load_json_strict(args.masks_json))
        masks = bundle["masks"]
    sim = run_simulation(
        masks=masks,
        method=args.method,
        num_receivers=args.k,
        num_masks=args.m,
        steps=args.steps,
        rate_hz=args.rate,
        noise_std=args.noise,
        threshold_db=args.threshold_db,
        dwell_ms=args.dwell_ms,
        seed=args.seed,
    )
    if args.out_csv:
        write_scores_csv(sim.rows, args.out_csv)
    summary = sim.to_summary_dict()
    if args.out_json:
        dump_json_strict(summary, args.out_json)
    _print_json(summary)
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    rows = load_scores_csv(args.csv)
    per_mask, mean_auc = evaluate_score_rows(rows)
    payload = {
        "csv": str(args.csv),
        "row_count": len(rows),
        "mean_auc": mean_auc,
        "per_mask_roc": {
            str(k): (v.to_dict() if v is not None else None) for k, v in sorted(per_mask.items())
        },
    }
    if args.out_json:
        dump_json_strict(payload, args.out_json)
    _print_json(payload)
    return 0


def _cmd_parity(args: argparse.Namespace) -> int:
    rep = run_parity_check(
        num_receivers=args.k,
        num_masks=args.m,
        seed=args.seed,
        method=args.method,
        include_c=args.include_c,
    )
    if args.out_json:
        dump_json_strict(rep, args.out_json)
    _print_json(rep)
    return 0 if rep["all_passed"] else 1


def _cmd_blender(args: argparse.Namespace) -> int:
    result = {}
    if args.profile:
        prof = validate_profile(load_json_strict(args.profile))
        result["profile_summary"] = profile_geometry_summary(prof)
    if args.masks_json:
        mb = validate_mask_bundle(load_json_strict(args.masks_json))
        result["masks_valid"] = True
        result["mask_shape"] = [mb["M"], mb["K"]]
        result["crosstalk"] = analyze_masks(mb["masks"]).to_dict()
    if args.out_script:
        script = generate_blender_script(
            profile_path=args.profile or "examples/daw_9pad_profile.json",
            masks_out=args.out_masks,
            num_receivers=args.k,
            num_masks=args.m,
            seed=args.seed,
        )
        out_p = Path(args.out_script)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(script, encoding="utf-8")
        result["wrote_script"] = str(out_p)
    _print_json(result)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    masks = generate_masks(method=args.method, num_receivers=args.k, num_masks=args.m, seed=args.seed)
    ct = analyze_masks(masks)
    exp = assess_exposure(
        n_elements=args.n,
        vpp=args.vpp,
        distance_m=args.distance,
        sensitivity_pa_per_vrms_at_1m=args.sensitivity,
        coherent=args.coherent,
        duty_cycle=args.duty,
        duration_hours=args.hours,
    )
    rows = load_scores_csv(args.csv) if args.csv else None
    notes: List[str] = []
    if args.profile:
        summary = profile_geometry_summary(load_json_strict(args.profile))
        notes.append(
            f"Validated spatial profile '{summary['name']}' with {summary['node_count']} nodes "
            f"(span {summary['span_m'][0]:.3f}m × {summary['span_m'][1]:.3f}m × {summary['span_m'][2]:.3f}m)."
        )
    generate_html_report(
        title=args.title,
        crosstalk=ct,
        exposure=exp,
        score_rows=rows,
        notes=notes or None,
        out_path=args.out,
    )
    _print_json({"wrote_report": str(args.out), "interlock_level": exp.interlock_level})
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="pattern_projector",
        description="Pattern Projector Blackbox (PPBB) — Pure-Python scientific toolkit.",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    # masks
    p_m = sub.add_parser("masks", help="Generate orthogonal Hadamard or MGS2 spatial masks.")
    p_m.add_argument("--method", choices=["hadamard", "mgs2"], default="hadamard")
    p_m.add_argument("--k", type=int, default=8, help="Number of receiver channels (K).")
    p_m.add_argument("--m", type=int, default=None, help="Number of masks (M <= K).")
    p_m.add_argument("--seed", type=int, default=42)
    p_m.add_argument("--unnormalized", action="store_true", help="Keep Hadamard entries in {-1, +1}.")
    p_m.add_argument("--natural-order", action="store_true", help="Skip Walsh sequency ordering.")
    p_m.add_argument("--profile-name", default=None)
    p_m.add_argument("--out-json", default=None)
    p_m.add_argument("--out-svg", default=None)
    p_m.set_defaults(func=_cmd_masks)

    # safety
    p_s = sub.add_parser("safety", help="Exact SPL, propagation, NIOSH/OSHA dose, and interlocks.")
    p_s.add_argument("--n", type=int, default=16, help="Transducer element count.")
    p_s.add_argument("--vpp", type=float, default=20.0, help="Drive voltage peak-to-peak (Vpp).")
    p_s.add_argument("--distance", type=float, default=0.5, help="Listener/receiver distance (m).")
    p_s.add_argument("--sensitivity", type=float, default=0.02, help="Sensitivity Pa/Vrms at 1 m.")
    p_s.add_argument("--coherent", action="store_true", help="Assume in-phase coherent sum N (default: incoherent sqrt(N)).")
    p_s.add_argument("--duty", type=float, default=0.25, help="Duty cycle in (0, 1].")
    p_s.add_argument("--hours", type=float, default=1.0, help="Exposure duration (hours).")
    p_s.add_argument("--air-abs", type=float, default=0.0, help="Atmospheric absorption (dB/m).")
    p_s.add_argument("--out-json", default=None)
    p_s.add_argument("--out-svg", default=None)
    p_s.set_defaults(func=_cmd_safety)

    # simulate
    p_sim = sub.add_parser("simulate", help="Deterministic bounded matched-filter simulation.")
    p_sim.add_argument("--masks-json", default=None)
    p_sim.add_argument("--method", choices=["hadamard", "mgs2"], default="hadamard")
    p_sim.add_argument("--k", type=int, default=8)
    p_sim.add_argument("--m", type=int, default=8)
    p_sim.add_argument("--steps", type=int, default=240)
    p_sim.add_argument("--rate", type=float, default=100.0)
    p_sim.add_argument("--noise", type=float, default=0.08)
    p_sim.add_argument("--threshold-db", type=float, default=-3.0)
    p_sim.add_argument("--dwell-ms", type=int, default=30)
    p_sim.add_argument("--seed", type=int, default=42)
    p_sim.add_argument("--out-csv", default=None)
    p_sim.add_argument("--out-json", default=None)
    p_sim.set_defaults(func=_cmd_simulate)

    # evaluate
    p_e = sub.add_parser("evaluate", help="Compute exact tie-safe ROC/AUC from a simulation CSV.")
    p_e.add_argument("--csv", required=True)
    p_e.add_argument("--out-json", default=None)
    p_e.set_defaults(func=_cmd_evaluate)

    # parity
    p_p = sub.add_parser("parity", help="Verify numerical parity across float64/float32/Q15/NumPy/C99.")
    p_p.add_argument("--method", choices=["hadamard", "mgs2"], default="hadamard")
    p_p.add_argument("--k", type=int, default=8)
    p_p.add_argument("--m", type=int, default=8)
    p_p.add_argument("--seed", type=int, default=42)
    p_p.add_argument("--include-c", action="store_true", help="Compile & run C99 reference if gcc is installed.")
    p_p.add_argument("--out-json", default=None)
    p_p.set_defaults(func=_cmd_parity)

    # blender
    p_b = sub.add_parser("blender", help="Validate profile/mask schemas and emit Blender roundtrip script.")
    p_b.add_argument("--profile", default=None)
    p_b.add_argument("--masks-json", default=None)
    p_b.add_argument("--out-script", default=None)
    p_b.add_argument("--out-masks", default="masks/masks.json")
    p_b.add_argument("--k", type=int, default=8)
    p_b.add_argument("--m", type=int, default=8)
    p_b.add_argument("--seed", type=int, default=42)
    p_b.set_defaults(func=_cmd_blender)

    # report
    p_r = sub.add_parser("report", help="Generate single-file zero-CDN XSS-safe HTML forensic report.")
    p_r.add_argument("--csv", default=None)
    p_r.add_argument("--profile", default=None)
    p_r.add_argument("--method", choices=["hadamard", "mgs2"], default="hadamard")
    p_r.add_argument("--k", type=int, default=8)
    p_r.add_argument("--m", type=int, default=8)
    p_r.add_argument("--seed", type=int, default=42)
    p_r.add_argument("--n", type=int, default=16)
    p_r.add_argument("--vpp", type=float, default=20.0)
    p_r.add_argument("--distance", type=float, default=0.5)
    p_r.add_argument("--sensitivity", type=float, default=0.02)
    p_r.add_argument("--coherent", action="store_true")
    p_r.add_argument("--duty", type=float, default=0.25)
    p_r.add_argument("--hours", type=float, default=1.0)
    p_r.add_argument("--title", default="Pattern Projector Blackbox — Forensic Report")
    p_r.add_argument("--out", required=True)
    p_r.set_defaults(func=_cmd_report)

    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
