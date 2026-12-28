# Upgrade Audit — `RRD` (`Pattern Projector Blackbox`)

**Portfolio Owner:** Aaron Blevens (`ablevens76`)  
**Target Package:** `pattern_projector` v1.0.0  
**Runtime Baseline:** Python 3.9.6+ pure stdlib (zero required third-party dependencies; graceful optional `numpy`)

---

## 1. Forensic Deep-Dive (Pre-Upgrade Inventory)

All 12 original files were read in full prior to editing:

1. `README.md` — 5 bytes (`# RRD`).
2. `PPBB/pattern-projector-blackbox-addons-2/ppb-addons-2/MERGE_README.md`
3. `PPBB/pattern-projector-blackbox-addons-2/ppb-addons-2/blender/roundtrip.py`
4. `PPBB/pattern-projector-blackbox-addons-2/ppb-addons-2/e2e_demo/keymap.json`
5. `PPBB/pattern-projector-blackbox-addons-2/ppb-addons-2/e2e_demo/run_realtime_enhanced.py`
6. `PPBB/pattern-projector-blackbox-addons-2/ppb-addons-2/mask_studio/gui_mask_studio_signed.py`
7. `PPBB/pattern-projector-blackbox-advanced-pack/ppb-advanced/README.md`
8. `PPBB/pattern-projector-blackbox-advanced-pack/ppb-advanced/e2e_demo/run_realtime.py`
9. `PPBB/pattern-projector-blackbox-advanced-pack/ppb-advanced/mask_studio/gui_mask_studio.py`
10. `PPBB/pattern-projector-blackbox-advanced-pack/ppb-advanced/reports/html_report.py`
11. `PPBB/pattern-projector-blackbox-advanced-pack/ppb-advanced/safety/spl_calc.py`
12. `PPBB/pattern-projector-blackbox-advanced-pack/ppb-advanced/tests/parity/parity_test.py`

### Key Pre-Upgrade Defects Identified
- **Numerical / Mathematical Bugs:**
  - Classical Gram–Schmidt (CGS) duplicated 6 times across `roundtrip.py`, `run_realtime*.py`, `gui_mask_studio*.py`, and `parity_test.py` — loses orthogonality under ill-conditioning and divides by zero on dependent vectors or `M > K`.
  - Both GUIs allow `M > K` (`QSpinBox` 2..64), causing degenerate outputs, and `gui_mask_studio.py` line 57 conflates diagonal norm error with off-diagonal crosstalk.
  - `reports/html_report.py` lines 12–22 omit the `(0, 0)` ROC endpoint (`T > max(scores)`), returning `AUC = 0.0` on all-tied scores (`[0.5]` vs `[0.5]`) and `0.5` instead of `0.75` on partial ties (`[0.8, 0.8]` vs `[0.5, 0.8]`).
  - `safety/spl_calc.py` line 5 uses an ungrounded magic constant `0.1 * N * Vpp / max(0.05, R)`, confuses peak-to-peak voltage with RMS acoustic pressure, omits incoherent summing, and lacks NIOSH/OSHA limits, A-weighting/ultrasonic caveats, and safety interlocks.
  - `e2e_demo/run_realtime_enhanced.py` defaults to `threshold_db = 6.0` (`thr = 3.98`), exceeding the peak matched-filter score `1.0` of a unit-norm signal on unit-norm masks.
- **Security & Reliability Defects:**
  - `gui_mask_studio_signed.py` lines 80 & 90 invoke non-existent `../../tools/sign_profile.py` & `verify_profile.py` while passing **raw secret key file contents as CLI argv strings** (visible in process listings).
  - Unescaped HTML construction and no CSP header in `html_report.py`.
  - Leaked file handles (bare `open(...)`) without `encoding="utf-8"` across 8 files (Windows CP1252 hazard on `µPa`, `→`, `×`).
  - `roundtrip.py` references missing `profiles/DAW-9Pad.json` and calls `os.makedirs(os.path.dirname("masks.json"))` (fails on empty dir name).
  - `run_realtime*.py` run unbounded `while True` loops without `--steps`.
  - `parity_test.py` hard-requires `gcc` on PATH (crashes on hosts without a C compiler).
- **Packaging / Hygiene Defects:**
  - No `LICENSE`, `pyproject.toml`, automated tests, CI workflow, or documentation.

---

## 2. Round 1 Transformation

Built the consolidated pure-Python 3.9+ `pattern_projector/` toolkit (zero required dependencies, graceful optional `numpy`) while archiving original `PPBB/` untouched with `PPBB/LEGACY_ARCHIVE.md`:

- `_linalg.py` — strict finite/non-bool validation, `math.fsum` dot products, `math.hypot` norms, bounded cyclic Jacobi symmetric eigenvalue solver, optional NumPy bridge.
- `masks.py` — Sylvester Hadamard (`2^k`, normalized/unnormalized, Walsh sequency-ordered), MGS2 (two-pass DGKS), educational CGS, Gram matrix `G = M^T M`, mutual coherence, Welch lower bound, condition number, diverging inline SVG heatmap.
- `safety.py` — exact `20 log10(p_rms / 20 uPa)`, inverse SPL, `Vpp -> Vrms`, log-sum-exp incoherent/coherent summing, complex phasor interference, inverse-square attenuation with optional air absorption, duty-cycle `L_eq`, parametric transducer array estimator, NIOSH (85 dBA / 3 dB) & OSHA (90 dBA / 5 dB, configurable 80/90 dBA threshold) multi-event dose/TWA, escalating interlocks (`OK` → `LOCKOUT`), inline SVG exposure curve.
- `metrics.py` — exact $O(n \log n)$ Fawcett (2006) tie-safe ROC/AUC with `(0,0)` & `(1,1)` anchors, independent mid-rank Mann–Whitney $U$ check, Youden $J$, confusion matrix (`TP/FP/TN/FN/F1/MCC/BA`), SNR (dB), RMSE/MAE/max-abs-error, deterministic parity engine (`python-float64`, emulated IEEE-754 `binary32`, embedded `Q1.15` fixed-point, optional `NumPy`, optional `gcc` C99), inline multi-curve SVG ROC plot.
- `blender_io.py` — strict JSON loader (`parse_constant` rejects `NaN`/`Infinity`, 10 MB cap), schema validators for node profiles and mask bundles (rejects booleans, duplicates, rank violations, bad units/roles, ragged rows, crosstalk tolerance violations), geometry summary, `ast.parse`-verified Blender 3.x/4.x roundtrip script generator.
- `simulator.py` — bounded deterministic seeded matched-filter simulator producing `ScoreRow` traces, debounced `HitEvent` logs (mock MIDI/HID), CSV export/import with validation, per-mask ROC summaries.
- `report.py` — single-file zero-CDN HTML5 forensic report with strict CSP (`default-src 'none'; style-src 'unsafe-inline'; img-src data:`), complete `html.escape(..., quote=True)` escaping, 4 inline SVG charts, dark-mode UI + `@media print` stylesheet.
- `cli.py` + `__main__.py` — 7-subcommand CLI (`masks`, `safety`, `simulate`, `evaluate`, `parity`, `blender`, `report`).
- Added `examples/daw_9pad_profile.json`, `docs/assets/banner.svg`, `docs/assets/icon.svg`, `LICENSE` (MIT), `pyproject.toml`, `.gitignore`, `.github/workflows/ci.yml` (Python 3.9 & 3.12), `README.md`, and comprehensive `unittest` suite (46 tests initially).

---

## 3. Critique 1 Findings (Initial Test Run + Adversarial Review)

Running Round 1 `python -m unittest discover -s tests -v` returned **2 failures + 3 errors** (41 passed), and adversarial review surfaced 8 additional refinements:

1. **Bug (`metrics.py:194`)**: `mann_whitney_auc` attempted `+` on two generator expressions (`TypeError`).
2. **Numerical precision (`safety.py:sum_phasors_spl`)**: `sin(math.pi) ≈ 1.22e-16` left `-230.28 dB` residual noise on exact destructive cancellation instead of `-inf`.
3. **Test assertion (`tests/test_report.py`)**: `assertNotIn("http://", lower)` flagged the mandatory inline SVG namespace URI `xmlns="http://www.w3.org/2000/svg"`.
4. **Domain PhD (`masks.py:analyze_masks`)**: `crosstalk_db` divided `max_offdiag / min_diag`, which conflates amplitude inner product with squared energy on unnormalized matrices; should use `20 * log10(mutual_coherence)`.
5. **SVG ID collision (`masks.py:render_crosstalk_svg`)**: static gradient ID `ppbb_gram_cb` could collide when multiple heatmaps are embedded in one HTML page.
6. **Domain PhD (`safety.py:ExposureAssessment`)**: exposed `p_rms_pa` (on-time burst RMS) without explicitly exposing `p_eq_rms_pa` (time-averaged RMS `p_on * sqrt(duty_cycle)`).
7. **SVG polish (`safety.py`, `metrics.py`, `report.py`)**: dynamic dB tick spacing for extreme SPL ranges, removed redundant `min(y_max, y_max)`, added `+N more` legend/channel indicators when curves/traces are capped.
8. **Defense-in-depth (`simulator.py`, `cli.py`)**: added 50 MB CSV file-size ceiling before row parsing and clarified `--coherent` CLI help (`default: incoherent sqrt(N)`).

---

## 4. Round 2 Hardening & Resolution

Every finding above was fixed:
- Fixed `mann_whitney_auc` list concatenation in `pattern_projector/metrics.py`.
- Added relative destructive-cancellation suppression (`<= 1e-14 * total_amp -> -inf`) in `sum_phasors_spl`.
- Switched `crosstalk_db` to exact dimensionless `20 * log10(mutual_coherence)` with regression test for unnormalized norm-2 vectors (`-6.0206 dB`).
- Added deterministic content-hashed gradient IDs in `render_crosstalk_svg`.
- Added `p_eq_rms_pa` to `ExposureAssessment` & `to_dict()`.
- Added dynamic y-axis tick stepping & removed redundant `min()` in `render_exposure_svg`.
- Added `+N more` legend/trace indicators in `render_roc_svg` and `render_score_trace_svg`.
- Added 50 MB size gate in `load_scores_csv` and clarified `--coherent` CLI help text.
- Refined zero-CDN test in `tests/test_report.py` to strip only the SVG XML namespace before asserting zero `http://` / `https://` / `<script` / `<link`.
- Added regulatory milestone test (`8 h @ 85 dBA -> 100% NIOSH, 50% OSHA HCP Action Level, 0% OSHA PEL`).
- Verified **both standard environment AND forced zero-NumPy mode (`sys.modules['numpy'] = None`)**, bytecode compilation (`compileall`), and all 7 CLI subcommands exit `0` with `0` errors and `0` failures.
