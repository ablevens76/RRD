# Legacy Archive (`PPBB/`)

The files inside `PPBB/` are preserved **unmodified for historical provenance** from the original 2025-08-14 drop-in add-on bundles (`ppb-advanced/` and `ppb-addons-2/`). They contain known bugs, duplicated classical Gram-Schmidt code, missing external dependencies, and ungrounded safety constants, and are **superseded by the `pattern_projector/` package**.

| Legacy File | Known Issues | Superseded By |
| --- | --- | --- |
| `pattern-projector-blackbox-advanced-pack/ppb-advanced/safety/spl_calc.py` | Unexplained magic formula `0.1 * N * Vpp / max(0.05, R)`, confuses Vpp with RMS pressure, missing incoherent sum & NIOSH/OSHA limits & interlocks | `pattern_projector/safety.py` |
| `pattern-projector-blackbox-advanced-pack/ppb-advanced/reports/html_report.py` | Missing `(0,0)` ROC endpoint (returns `0.0` on all-tied scores and `0.5` instead of `0.75` on partial ties), no HTML escaping, matplotlib PNG bloat | `pattern_projector/metrics.py` + `pattern_projector/report.py` |
| `pattern-projector-blackbox-advanced-pack/ppb-advanced/tests/parity/parity_test.py` | Hard-requires `gcc` on PATH (crashes on compiler-less hosts), duplicated CGS | `pattern_projector/metrics.py` (`run_parity_check`) |
| `pattern-projector-blackbox-advanced-pack/ppb-advanced/e2e_demo/run_realtime.py` | Unbounded `while True`, non-deterministic RNG, default `threshold_db=6.0` exceeds unit-norm max score `1.0`, leaked file handles | `pattern_projector/simulator.py` |
| `pattern-projector-blackbox-addons-2/ppb-addons-2/e2e_demo/run_realtime_enhanced.py` | Unbounded `while True`, unvalidated mask/keymap JSON, leaked file handles, duplicated CGS | `pattern_projector/simulator.py` |
| `pattern-projector-blackbox-advanced-pack/ppb-advanced/mask_studio/gui_mask_studio.py` | Allows rank violation `M > K`, uses CGS, conflates diagonal & off-diagonal errors | `pattern_projector/masks.py` |
| `pattern-projector-blackbox-addons-2/ppb-addons-2/mask_studio/gui_mask_studio_signed.py` | Invokes missing `../../tools/sign_profile.py` & `verify_profile.py`, **passes secret key contents in CLI argv** | `pattern_projector/masks.py` + `pattern_projector/blender_io.py` |
| `pattern-projector-blackbox-addons-2/ppb-addons-2/blender/roundtrip.py` | Opens missing `profiles/DAW-9Pad.json`, `os.makedirs("")` bug on bare filenames, leaked handles, duplicated CGS | `pattern_projector/blender_io.py` + `examples/daw_9pad_profile.json` |
| `pattern-projector-blackbox-addons-2/ppb-addons-2/e2e_demo/keymap.json` | Reference 9-pad HID keymap | Incorporated as `DEFAULT_KEYMAP` in `pattern_projector/simulator.py` |
| `pattern-projector-blackbox-addons-2/ppb-addons-2/MERGE_README.md` | References absent external `pattern-projector-blackbox/` repo | Superseded by root `README.md` |

Use the upgraded CLI instead:

```bash
python -m pattern_projector --help
```
