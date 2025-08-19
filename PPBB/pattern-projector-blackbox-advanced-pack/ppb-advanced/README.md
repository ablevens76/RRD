# Pattern Projector — Advanced Pack
Date: 2025-08-14

Includes:
- e2e_demo/run_realtime.py — Real-time sim→projector→MIDI + live plots
- mask_studio/gui_mask_studio.py — GUI to generate/orthogonalize masks and visualize cross-talk
- reports/html_report.py — Single-file HTML report with embedded plots and AUC
- tests/parity/parity_test.py — Python vs C parity test (auto compiles small C ref)
- safety/spl_calc.py — Rough SPL vs duty calculator + plot

Quick start:
1) python e2e_demo/run_realtime.py
2) python mask_studio/gui_mask_studio.py
3) python reports/html_report.py --csv <sim.csv> --out bench.html
4) python tests/parity/parity_test.py
5) python safety/spl_calc.py
