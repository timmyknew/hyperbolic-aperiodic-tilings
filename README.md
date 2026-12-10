# Visualizing Aperiodic Tilings of the Hyperbolic Plane

Companion code, interactive HTML5 Canvas prototypes, reproducible vector figure generators, and independent mathematical verification suites for the B.Sc. (Hons.) Mathematics Final Year Project thesis:

> **Visualizing Aperiodic Tilings of the Hyperbolic Plane**  
> Author: **Liu Zhihan** (Xiamen University Malaysia, Department of Mathematics)  
> Supervisor: **Dr. Darren Ong Chung Lee**  
> Primary reference: G. A. Margulis and S. Mozes, *Aperiodic tilings of the hyperbolic plane by convex polygons*, Israel Journal of Mathematics **107** (1998), 319–325.

---

## Repository Structure

The repository follows the architecture documented in Chapter 7 (Table 7.2) of the thesis:

```text
hyperbolic-aperiodic-tilings/
├── web/
│   ├── Theorem 4 Tiling.html          # Interactive HTML5 Canvas lab for Theorem 4 (n = 3, 4, 5, 6)
│   └── Theorem 5 Tiling.html          # Interactive HTML5 Canvas lab for Theorem 5 (n = 5, 6, 7, 8)
├── scripts/
│   ├── plot_style.py                  # Shared 1:1 print-scale style module (6.0 in textwidth)
│   ├── generate_ch2_figures.py        # Static vector PDFs F1–F3  (Chapter 2)
│   ├── generate_ch3_figures.py        # Static vector PDFs F4–F6  (Chapter 3)
│   ├── generate_ch4_figures.py        # Static vector PDFs F7–F13 (Chapter 4)
│   ├── generate_ch5_figures.py        # Static vector PDFs F14–F18 (Chapter 5)
│   ├── generate_ch6_figures.py        # Static vector PDFs F19–F22 (Chapter 6)
│   ├── generate_ch7_figures.py        # Static vector PDF  F23      (Chapter 7)
│   ├── verify_ch2_preliminaries.py    # Chapter 2 checks (V1–V5)
│   ├── verify_ch3_mm_overview.py      # Chapter 3 checks (V1–V6)
│   ├── verify_ch4_thm5_geometry.py    # Chapter 4 checks (V1–V6)
│   ├── verify_ch5_aperiodicity.py     # Chapter 5 checks (V1–V6)
│   ├── verify_ch6_thm4_contrast.py    # Chapter 6 checks (V1–V6)
│   └── verify_ch7_methodology.py      # Chapter 7 checks (V1–V4)
├── figures/                           # All 23 compiled 1:1 vector PDF figures (F1–F23)
├── requirements.txt
└── LICENSE
```

---

## Interactive HTML5 Canvas Prototypes

Both web laboratories are completely self-contained single-file HTML5 Canvas applications (no build step or external dependencies required). Open them directly in any modern desktop browser:

- `web/Theorem 5 Tiling.html` — Eight-stage guided exploration of Margulis–Mozes Theorem 5 (`P_a` vertices, orthogonal arcs, angles, horizontal `S_a` rows, `±1` scaling layers, global panoramas, full tiling, and small-`a` red–blue edge matching), with `n ∈ {5, 6, 7, 8}` selectors, continuous `a`-slider, animated upper half-plane `H ↔ D` Cayley morphing, and point-coverage probes.
- `web/Theorem 4 Tiling.html` — Eight-stage guided exploration of Margulis–Mozes Theorem 4 (tile anatomy, vertex recipe, local star, convex patch growth `Ω_1 → Ω_4`, boundary corner excess, and star-symmetry probing), with `n ∈ {3, 4, 5, 6}` selectors, continuous angle sliders, `D ↔ H` view switching, and Möbius re-centering `μ_p`.

---

## Running the Verification Suites

Tested with Python 3.12 (`numpy 2.1`, `scipy 1.15`, `matplotlib 3.10`). Install dependencies with:

```bash
pip install -r requirements.txt
```

Run all six verification suites from the repository root:

```bash
python -B scripts/verify_ch2_preliminaries.py
python -B scripts/verify_ch3_mm_overview.py
python -B scripts/verify_ch4_thm5_geometry.py
python -B scripts/verify_ch5_aperiodicity.py
python -B scripts/verify_ch6_thm4_contrast.py
python -B scripts/verify_ch7_methodology.py
```

| Chapter | Script | Verified Scope | Max Observed Error |
| :---: | :--- | :--- | :--- |
| 2 | `verify_ch2_preliminaries.py` | `H`/`D` metrics, Cayley pullback, `PSL(2, R)`, Gauss–Bonnet | `1.91e-13` |
| 3 | `verify_ch3_mm_overview.py` | Quotient areas, 3,780 Cor. 3 triples, Thm. 4/5, Thm. 6 LP | `5.86e-14` |
| 4 | `verify_ch4_thm5_geometry.py` | `P_a` convexity, 2D area, `BS(1, k)` / `Γ_a`, 60,000-pt partition | `2.91e-13` |
| 5 | `verify_ch5_aperiodicity.py` | Area, red–blue edges, T-junctions, Thm. 6 LP, `P_2` `M = 8` quotient, odd-`N` edge-to-edge exclusion | `1.31e-14` |
| 6 | `verify_ch6_thm4_contrast.py` | `n = 3, 4`, `Ω_4` (18,481 tiles) excess, `n ≥ 5` linkage, two layers around 1,711 orientation-preserving star pairs | `1.55e-13` (core), `1.19e-10` (`Ω_4` gap), `4.87e-10` (star matches) |
| 7 | `verify_ch7_methodology.py` | Analytic arcs, Cayley culling, `μ_p`, 13-layer Thm. 5, far-edge anchoring | `3.79e-13` (core); `3.40e-53` (13-tile fan) |

For Chapter 6, V4 checks all 1,711 candidate pairs among 88 interior vertices of Ω₃. Each layer adds tiles sharing a vertex with the current patch. Exact directed-edge propagation rules out 1,667 pairs in the first layer. All 44 remaining pairs agree there, with a maximum hyperbolic vertex error below 1e-8 in both directions. In the second layer, every one of those pairs gives an angle-type conflict in both directions inside Ω₄. This excludes these particular matches in any extension of Ω₄. The test does not determine the full symmetry group.

---

## Reproducing All 23 Vector Figures (F1–F23)

All 23 static vector PDFs are pre-generated in `figures/` at exact `1:1` thesis textwidth (`6.0 in`) using the shared `scripts/plot_style.py` base. To regenerate any chapter's figures directly into `figures/`:

```bash
python -B scripts/generate_ch2_figures.py
python -B scripts/generate_ch3_figures.py
python -B scripts/generate_ch4_figures.py
python -B scripts/generate_ch5_figures.py
python -B scripts/generate_ch6_figures.py
python -B scripts/generate_ch7_figures.py
```

Pass `--out <dir>` to redirect output, or `--preview <dir>` to also export high-resolution PNG previews.
