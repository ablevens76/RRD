<p align="center">
  <img src="docs/assets/banner.svg" alt="Pattern Projector Blackbox (RRD) — Pure-Python Scientific Toolkit" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-38bdf8.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-34d399.svg" alt="Python 3.9+">
  <img src="https://img.shields.io/badge/dependencies-zero%20required-fbbf24.svg" alt="Zero Required Dependencies">
  <img src="https://img.shields.io/badge/offline-100%25%20local-a78bfa.svg" alt="100% Local Offline">
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI-unittest%203.9%20%26%203.12-22d3ee.svg" alt="CI"></a>
</p>

**Pattern Projector Blackbox (`PPBB` / `RRD`)** is a **pure-Python 3.9+ scientific toolkit** (zero required third-party dependencies; graceful optional `numpy`) for designing orthogonal spatial projection masks, modeling acoustic SPL and occupational hearing-safety exposure limits, running deterministic matched-filter simulations, verifying numerical parity across float64/float32/DSP-Q15/NumPy/C99 backends, validating Blender geometry schemas, and emitting single-file zero-CDN forensic HTML reports.

> **Why this exists:** The original `RRD` repo archived two disconnected add-on bundles under `PPBB/` with duplicated classical Gram–Schmidt routines, missing external scripts, a magic-number SPL formula, a tie-broken ROC/AUC bug, and a C-compiler-only parity script. This v1.0.0 upgrade consolidates everything into one auditable, dependency-free scientific package while preserving `PPBB/` untouched for provenance (see [`PPBB/LEGACY_ARCHIVE.md`](PPBB/LEGACY_ARCHIVE.md)).

---

## Architecture

```mermaid
flowchart LR
    P["Node Profile JSON<br/>(examples/daw_9pad_profile.json)"] --> B["blender_io.py<br/>Strict Schema Validator<br/>&amp; Blender Script Gen"]
    M["masks.py<br/>Hadamard 2^k &amp; MGS2<br/>Gram G = M^T M &amp; Welch Bound"] --> S["simulator.py<br/>Bounded Seeded<br/>Matched Filter S_i = (p_i · s)^2"]
    M --> K["metrics.py<br/>Tie-Safe ROC/AUC<br/>Confusion, SNR, Parity Engine"]
    S --> K
    A["safety.py<br/>SPL 20 log10(p/20uPa)<br/>Coherent/Incoherent &amp; NIOSH/OSHA"] --> R["report.py<br/>Single-File Zero-CDN<br/>XSS-Safe HTML5 + Inline SVG"]
    M --> R
    K --> R
    S --> R
    B --> CLI["python -m pattern_projector<br/>Unified CLI"]
    M --> CLI
    A --> CLI
    S --> CLI
    K --> CLI
    R --> CLI
```

---

## Quickstart (Zero Installs Required)

Requires only **Python 3.9+** standard library.

```bash
# 1. Generate 8x8 Walsh-Hadamard orthogonal masks + JSON + inline SVG heatmap
python -m pattern_projector masks --method hadamard --k 8 --out-json out/masks.json --out-svg out/gram.svg

# 2. Run exact acoustic SPL + NIOSH (85/3) & OSHA (90/5) hearing-safety assessment
python -m pattern_projector safety --n 16 --vpp 20 --distance 0.5 --duty 0.25 --coherent --out-svg out/spl.svg

# 3. Run a deterministic bounded matched-filter simulation & export legacy-compatible CSV
python -m pattern_projector simulate --method hadamard --k 8 --m 8 --steps 240 --seed 42 --out-csv out/sim.csv

# 4. Compute exact tie-safe ROC/AUC from any simulation CSV
python -m pattern_projector evaluate --csv out/sim.csv

# 5. Verify numerical parity across float64, binary32, DSP Q1.15 fixed-point (+ optional NumPy / C99 gcc)
python -m pattern_projector parity --k 8 --m 8 --include-c

# 6. Validate a spatial node profile & generate a hardened Blender 3.x/4.x roundtrip script
python -m pattern_projector blender --profile examples/daw_9pad_profile.json --masks-json out/masks.json --out-script out/roundtrip.py

# 7. Generate a single-file, zero-CDN, strict-CSP, XSS-safe forensic HTML5 report
python -m pattern_projector report --csv out/sim.csv --profile examples/daw_9pad_profile.json --out out/bench_report.html

# 8. Run the complete unit test suite
python -m unittest discover -s tests -v
```

Optional editable install (`pip install -e .` or `pip install -e .[numpy]`) also registers the `pattern-projector` console command.

---

## Scientific Foundations & Exact Equations

### 1. Orthogonal Spatial Masks (`pattern_projector/masks.py`)
- **Matrix convention:** Stored row-major as `rows` $\in \mathbb{R}^{m \times K}$ (legacy `masks.json` compatibility). Defining $M = \text{rows}^T \in \mathbb{R}^{K \times m}$, the exact Gram / crosstalk matrix is:
  $$G = M^T M \in \mathbb{R}^{m \times m}$$
- **Sylvester Hadamard ($n = 2^k$):** Entries strictly in $\{-1, +1\}$ satisfy $H_n^T H_n = n I_n$. Normalized $\hat{H}_n = H_n / \sqrt{n}$ satisfies $\hat{H}_n^T \hat{H}_n = I_n$. Optional **Walsh sequency ordering** sorts rows monotonically by sign-change count.
- **Re-orthogonalized Modified Gram–Schmidt (MGS2 / DGKS):** Replaces five duplicated Classical Gram–Schmidt (CGS) copies from legacy `PPBB/`. Achieves machine-precision orthogonality even on severely ill-conditioned matrices (e.g., Lauchli matrices — tested directly in `tests/test_masks.py`).
- **Diagnostics:** Max off-diagonal $|G_{ij}|$, off-diagonal Frobenius norm $\|G - \operatorname{diag}(G)\|_F$, identity error $\|G - I_m\|_F$, mutual coherence $\mu = \max_{i\neq j} \frac{|G_{ij}|}{\sqrt{G_{ii}G_{jj}}}$, crosstalk ratio $20 \log_{10}(\mu)$ dB, cyclic Jacobi spectral condition number $\kappa_2(M) = \sqrt{\lambda_{\max}/\lambda_{\min}}$, and the theoretical **Welch lower bound** $\mu_{\text{Welch}} = \sqrt{\frac{m - K}{K(m-1)}}$ for overcomplete ($m > K$) frames.

### 2. Acoustic SPL & Occupational Safety (`pattern_projector/safety.py`)
- **Unweighted Sound Pressure Level:** $L_p = 20 \log_{10}(p_{\text{rms}} / 20\,\mu\text{Pa})$ ($1\,\text{Pa} \equiv 93.98\,\text{dB SPL}$; exact $0\,\text{Pa} \to -\infty$).
- **Waveform RMS conversion:** $V_{\text{rms}} = V_{\text{pp}} / (2 \cdot \text{CF})$ (sinusoidal default $\text{CF} = \sqrt{2}$), fixing the legacy bug that fed peak-to-peak voltage directly into pressure.
- **Array summing (log-sum-exp stabilized):**
  - Incoherent (energy, $+3.01\,\text{dB}$/doubling): $L = 10 \log_{10}\sum 10^{L_i/10}$
  - Coherent (in-phase pressure, $+6.02\,\text{dB}$/doubling): $L = 20 \log_{10}\sum 10^{L_i/20}$
  - Exact complex phasor interference: $|\sum p_i e^{j\phi_i}|$ (handles constructive and destructive cancellation).
- **Propagation & pulsed drive:** Free-field spherical inverse-square $L(r) = L(r_0) - 20 \log_{10}(r/r_0) - \alpha(r - r_0)$, and time-averaged duty-cycle $L_{\text{eq}}(D) = L_{\text{on}} + 10 \log_{10}(D)$.
- **Regulatory Dose Models:**
  - **NIOSH REL (Pub. 98-126):** Criterion **85 dBA**, exchange rate **3 dB** $\Rightarrow T = 8 / 2^{(L - 85)/3}\,\text{h}$
  - **OSHA (29 CFR 1910.95):** Criterion **90 dBA**, exchange rate **5 dB** $\Rightarrow T = 8 / 2^{(L - 90)/5}\,\text{h}$ (default 80 dBA HCP integration threshold; 8 h at 85 dBA yields **100% NIOSH** / **50% OSHA HCP** / **0% OSHA PEL**).
- **Safety Interlocks:** Escalating levels `OK → CAUTION → WARNING → CRITICAL → LOCKOUT` (continuous $\ge 115\,\text{dB}$ or peak $\ge 140\,\text{dB}$ impulse ceiling). Pulsed low-duty high on-level bursts emit explicit peak-hazard warnings.

> **Important Measurement Caveat:** NIOSH and OSHA limits formally apply to **A-weighted** audible noise (dBA). Software estimates are unweighted free-field models (dB SPL re $20\,\mu\text{Pa}$) using parametric transducer sensitivity. Ultrasonic ($>20\,\text{kHz}$) arrays and real hardware builds **must** be verified with a calibrated Class 1/2 sound level meter or ultrasonic microphone.

### 3. Tie-Safe ROC/AUC & Parity Engine (`pattern_projector/metrics.py`)
- Exact **Fawcett (2006) Algorithm 1** ROC construction with explicit `(0, 0)` and `(1, 1)` endpoints and simultaneous tie grouping in $O(n \log n)$ — provably identical to the mid-rank **Mann–Whitney $U$** statistic (fixes the legacy `html_report.py` bug that returned `0.0` for all-tied scores and `0.5` instead of `0.75` on partial ties).
- Full binary confusion matrix (`TP/FP/TN/FN`, accuracy, precision, recall, specificity, F1, balanced accuracy, MCC), SNR (dB), RMSE, MAE, max abs error.
- Deterministic parity checker validating matched-filter projection $S_i = (p_i \cdot s)^2$ against IEEE-754 `binary32`, **embedded DSP `Q1.15` fixed-point** (`32-bit` accumulator), optional `NumPy` (`float64`/`float32`), and optional `gcc` C99 reference.

---

## Creative & Hidden High-Leverage Uses

1. **Embedded DSP Quantization Sizing:** Use `parity` to measure the exact Q1.15 fixed-point SNR (~90+ dB on $H_8$!) before porting matched-filter kernels to ARM Cortex-M, ESP32, or STM32 ultrasonic controllers.
2. **Overcomplete Codebook Feasibility Checks:** Evaluate any candidate CDMA / acoustic-tag / structured-light code dictionary against the exact **Welch coherence bound** before building hardware.
3. **Lab-Notebook Forensic Reports:** Attach a single `.html` artifact (zero CDN, strict CSP, print-to-PDF light stylesheet) to hardware bench runs so reviewers can inspect crosstalk, exposure safety, ROC, and parity years later offline.
4. **Safe CI Gate for Blender Geometry Pipelines:** Validate spatial sensor/pad layouts (`--profile`) and enforce crosstalk tolerances in automated CI without installing Blender or `jsonschema`.

---

## Repository Layout

```text
RRD/
├── pattern_projector/      # Upgraded pure-Python 3.9+ scientific toolkit
│   ├── __init__.py         # Clean public API exports (v1.0.0)
│   ├── __main__.py         # `python -m pattern_projector` entry point
│   ├── _linalg.py          # Pure-Python linear algebra, Jacobi solver, optional NumPy bridge
│   ├── masks.py            # Hadamard (2^k), MGS2, Gram/Welch diagnostics, SVG heatmap
│   ├── safety.py           # Exact SPL, phasor sum, inverse-square, NIOSH/OSHA, interlocks, SVG
│   ├── metrics.py          # Tie-safe ROC/AUC, Mann-Whitney U, confusion, SNR/RMSE/MAE, parity, SVG
│   ├── simulator.py        # Bounded deterministic matched-filter simulator + CSV I/O
│   ├── blender_io.py       # Strict JSON schema validator + Blender 3.x/4.x script generator
│   ├── report.py           # Single-file zero-CDN strict-CSP XSS-safe HTML5 report generator
│   └── cli.py              # Unified argparse CLI (7 subcommands)
├── tests/                  # Automated unittest suite (masks, safety, metrics, blender, report, CLI)
├── examples/               # Synthetic 9-pad spatial profile (daw_9pad_profile.json)
├── docs/
│   ├── assets/             # Handcrafted SVG hero banner & icon
│   └── UPGRADE_AUDIT.md    # Complete Round 1 → Critique 1 → Round 2 forensic log
├── PPBB/                   # Archived unmodified legacy bundles + LEGACY_ARCHIVE.md
├── .github/workflows/ci.yml
├── pyproject.toml
└── LICENSE                 # MIT
```

---

## Credits & License

- **Author & Maintainer:** Aaron Blevens ([`ablevens76`](https://github.com/ablevens76))
- **Engineering Collaboration:** Transformed, audited, and hardened with Google Antigravity
- **License:** [MIT License](LICENSE) — © 2025–2026 Aaron Blevens (`ablevens76`)
