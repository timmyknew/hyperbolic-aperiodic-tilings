"""Generate Chapter 7 vector figure F23 (Dual-Model Rendering Pipeline & Numerical Diagnostics)
at exact 1:1 xmumthesis textwidth = 6.0 in.

All quantitative series in Panels (b) and (c) are computed directly from
verify_ch7_methodology.py (V1--V4 PASS), ensuring complete reproducibility:
  - Panel (a): Planar dual-route generation and dual-model rendering/verification pipeline.
  - Panel (b): Boundary metric amplification 2*eps_mach*cosh^2(R_h/2) vs. measured Euclidean
               and hyperbolic closing gaps of Theorem 4 patches Omega_2..Omega_4 (n=4, 5)
               and Theorem 5 native H zero-drift residual across 13 layers (l in [-6, 6]).
  - Panel (c): Per-vertex fan closing gap along all 84 vertices of partial Omega_2 (n=4,
               Round 3): exponential blow-up of unanchored chaining vs. flat stability of
               far-side anchoring.

Command: python scripts/generate_ch7_figures.py [--preview DIR]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_style as ps  # noqa: E402
import verify_ch7_methodology as v7  # noqa: E402

DEFAULT_OUT_DIR = SCRIPT_DIR.parent / "figures"


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = ps.BG_WHITE,
    edgecolor: str = ps.CHARCOAL,
    lw: float = 0.75,
    rounding: float = 0.055,
    zorder: int = 2,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = ps.CHARCOAL,
    lw: float = 0.90,
    zorder: int = 6,
) -> None:
    ax.add_artist(
        FancyArrowPatch(
            p0,
            p1,
            arrowstyle="-|>,head_length=4.0,head_width=2.3",
            lw=lw,
            color=color,
            zorder=zorder,
            mutation_scale=1.0,
        )
    )


def make_f23_pipeline_diagnostics(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()

    # Run verified diagnostic computations directly
    _, info = v7.verify_v3_workflows_and_diagnostics()
    anch_trace, unanch_trace = v7.omega3_per_vertex_gaps_n4()
    diag_n4 = info["diag_n4"]
    diag_n5 = info["diag_n5"]
    thm5_uhp_err = info["thm5_uhp_max_err"]

    fig_w = ps.TEXTWIDTH_IN
    fig_h = 7.35
    fig = plt.figure(figsize=(fig_w, fig_h))

    # =========================================================================
    # Panel (a): Dual-Route Generation & Dual-Model Rendering Pipeline
    # =========================================================================
    ax_a = fig.add_axes([0.0, 0.680, 1.0, 0.320])
    panel_a_h = fig_h * 0.320  # ~2.352 in
    ps.setup_geometric_axes(ax_a, (0.0, fig_w), (0.0, panel_a_h))

    ax_a.text(
        0.04,
        panel_a_h - 0.11,
        "(a)",
        fontsize=ps.FONT_PANEL,
        fontweight="bold",
        color=ps.BOUNDARY_INK,
        ha="left",
        va="center",
    )
    ax_a.text(
        0.34,
        panel_a_h - 0.11,
        "Tile Generation, Geodesic Formulas, and Numerical Verification",
        fontsize=10.0,
        fontweight="bold",
        color=ps.BOUNDARY_INK,
        ha="left",
        va="center",
    )

    # --- Upper lane: Route II (Theorem 5, H-native) ---
    y_top_lane, h_lane = 1.13, 0.87
    _draw_card(ax_a, 0.04, y_top_lane, 3.26, h_lane, facecolor=ps.FILL_LIGHT_GRAY, edgecolor=ps.RED, lw=0.90, zorder=1)
    ax_a.text(
        0.13,
        y_top_lane + h_lane - 0.115,
        r"Route II: Theorem 5 ($\mathbb{H}$-native, closed-form)",
        fontsize=8.9,
        fontweight="bold",
        color=ps.RED,
        ha="left",
        va="center",
    )

    cy_top, ch_card = y_top_lane + 0.065, 0.61
    _draw_card(ax_a, 0.11, cy_top, 1.38, ch_card, facecolor=ps.FILL_APRICOT, edgecolor=ps.RED, lw=0.80, zorder=3)
    ax_a.text(0.80, cy_top + 0.445, r"Explicit $P_a$ ($n \geq 5$)", fontsize=8.8, fontweight="bold", color=ps.BOUNDARY_INK, ha="center", va="center")
    ax_a.text(0.80, cy_top + 0.185, "$A_1,\\dots,A_n \\in \\mathbb{H}$\nexact $u,v,w,\\ell_1,\\ell_2$", fontsize=8.1, color=ps.CHARCOAL, ha="center", va="center")

    _draw_card(ax_a, 1.67, cy_top, 1.56, ch_card, facecolor=ps.BG_WHITE, edgecolor=ps.CHARCOAL, lw=0.75, zorder=3)
    ax_a.text(2.45, cy_top + 0.445, r"$O(1)$ Tile Indexing", fontsize=8.8, fontweight="bold", color=ps.BOUNDARY_INK, ha="center", va="center")
    ax_a.text(2.45, cy_top + 0.185, "$g_{l,m}(P_a)=k^l(P_a+mka)$\n$|\\Phi'(z)|$ culling; zero drift", fontsize=8.0, color=ps.CHARCOAL, ha="center", va="center")
    _draw_arrow(ax_a, (1.49, cy_top + 0.305), (1.67, cy_top + 0.305), color=ps.RED)

    # --- Lower lane: Route I (Theorem 4, D-native) ---
    y_bot_lane = 0.11
    _draw_card(ax_a, 0.04, y_bot_lane, 3.26, h_lane, facecolor=ps.FILL_LIGHT_GRAY, edgecolor=ps.BLUE, lw=0.90, zorder=1)
    ax_a.text(
        0.13,
        y_bot_lane + h_lane - 0.115,
        r"Route I: Theorem 4 ($\mathbb{D}$-native, sequential)",
        fontsize=8.9,
        fontweight="bold",
        color=ps.BLUE,
        ha="left",
        va="center",
    )

    cy_bot = y_bot_lane + 0.065
    _draw_card(ax_a, 0.11, cy_bot, 1.38, ch_card, facecolor=ps.FILL_BLUE, edgecolor=ps.BLUE, lw=0.80, zorder=3)
    ax_a.text(0.80, cy_bot + 0.445, r"Tile Init ($n \geq 3$)", fontsize=8.8, fontweight="bold", color=ps.BOUNDARY_INK, ha="center", va="center")
    ax_a.text(0.80, cy_bot + 0.185, "$n=3,4$: closed form\n$n\\geq 5$: bisection $\\varphi_*$", fontsize=8.1, color=ps.CHARCOAL, ha="center", va="center")

    _draw_card(ax_a, 1.67, cy_bot, 1.56, ch_card, facecolor=ps.BG_WHITE, edgecolor=ps.CHARCOAL, lw=0.75, zorder=3)
    ax_a.text(2.45, cy_bot + 0.445, r"Grow $\partial\Omega_r$ & Re-center", fontsize=8.8, fontweight="bold", color=ps.BOUNDARY_INK, ha="center", va="center")
    ax_a.text(2.45, cy_bot + 0.185, "Far-side fan anchor;\nM\u00f6bius chart $\\mu_p$", fontsize=8.0, color=ps.CHARCOAL, ha="center", va="center")
    _draw_arrow(ax_a, (1.49, cy_bot + 0.305), (1.67, cy_bot + 0.305), color=ps.BLUE)

    # --- Middle column: Shared Dual-Model Renderer ---
    rx, rw = 3.50, 1.24
    ry, rh_box = 0.11, 1.89
    _draw_card(ax_a, rx, ry, rw, rh_box, facecolor=ps.BG_WHITE, edgecolor=ps.BOUNDARY_INK, lw=0.95, zorder=3)
    ax_a.text(rx + rw / 2, ry + rh_box - 0.20, "Dual-Model\nArc Renderer", fontsize=9.0, fontweight="bold", color=ps.BOUNDARY_INK, ha="center", va="center")
    ax_a.plot([rx + 0.10, rx + rw - 0.10], [ry + rh_box - 0.43, ry + rh_box - 0.43], color=ps.MUTED_GRAY, lw=0.6, zorder=4)
    ax_a.text(
        rx + rw / 2,
        ry + 0.72,
        "$\\mathbb{H}$: circles $(x_0,\\rho)$\n& vertical rays\n\n"
        "$\\mathbb{D}$: circles $(\\zeta_c, R_c)$\n& diameters via $\\Phi$\n\n"
        "Adaptive stroke\n& viewport guard",
        fontsize=8.0,
        color=ps.CHARCOAL,
        ha="center",
        va="center",
    )

    # Merge arrows from both lanes into renderer
    _draw_arrow(ax_a, (3.23, cy_top + 0.305), (rx, cy_top + 0.305), color=ps.RED)
    _draw_arrow(ax_a, (3.23, cy_bot + 0.305), (rx, cy_bot + 0.305), color=ps.BLUE)

    # --- Right column: Verification Gate (top) -> Deliverables (bottom) ---
    vx, vw = 4.94, 1.02
    _draw_card(ax_a, vx, 1.08, vw, 0.92, facecolor=ps.FILL_GREEN, edgecolor=ps.GREEN, lw=0.90, zorder=3)
    ax_a.text(vx + vw / 2, 1.82, "Verify Gate", fontsize=8.9, fontweight="bold", color=ps.GREEN, ha="center", va="center")
    ax_a.text(
        vx + vw / 2,
        1.40,
        "Lengths, $2\\pi$,\nLP, quadrature,\n$55$-digit check",
        fontsize=7.9,
        color=ps.CHARCOAL,
        ha="center",
        va="center",
    )

    _draw_card(ax_a, vx, 0.11, vw, 0.80, facecolor=ps.FILL_PURPLE, edgecolor=ps.CHARCOAL, lw=0.85, zorder=3)
    ax_a.text(vx + vw / 2, 0.73, "Deliverables", fontsize=8.9, fontweight="bold", color=ps.BOUNDARY_INK, ha="center", va="center")
    ax_a.text(
        vx + vw / 2,
        0.36,
        "23 vector PDFs\n(F1\u2013F23) &\nHTML5 Canvas",
        fontsize=7.9,
        color=ps.CHARCOAL,
        ha="center",
        va="center",
    )

    _draw_arrow(ax_a, (rx + rw, 1.54), (vx, 1.54), color=ps.GREEN)
    _draw_arrow(ax_a, (vx + vw / 2, 1.08), (vx + vw / 2, 0.91), color=ps.CHARCOAL)

    # Subtle separator line between Panel (a) and bottom diagnostic panels
    ax_a.plot([0.04, fig_w - 0.04], [0.015, 0.015], color=ps.MUTED_GRAY, lw=0.5, dashes=ps.DASH_AUX)

    # =========================================================================
    # Panel (b): Metric Amplification & Closing Error vs. Hyperbolic Radius R_h
    # =========================================================================
    ax_b = fig.add_axes([0.135, 0.402, 0.825, 0.242])
    fig.text(0.015, 0.654, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    ax_b.set_title(r"Boundary Amplification in $\mathbb{D}$ vs. $\mathbb{H}$", fontsize=9.6, fontweight="bold", color=ps.BOUNDARY_INK, pad=5)

    rh_grid = np.linspace(0.2, 15.8, 200)
    floor_curve = 2.0 * v7.EPS_MACH * (np.cosh(rh_grid / 2.0) ** 2)
    ax_b.semilogy(rh_grid, floor_curve, color=ps.AUX_GRAY, lw=0.95, dashes=ps.DASH_AUX, label=r"$2\varepsilon_{\mathrm{mach}}/(1-|\zeta|^2)$", zorder=2)

    # Theorem 5 native H max residual across l in [-6, 6]
    ax_b.axhline(thm5_uhp_err, color=ps.RED, lw=1.10, linestyle="-", label=r"Thm. 5 native $\mathbb{H}$", zorder=3)

    # Theorem 4 n=4 hyperbolic & Euclidean closing gaps
    rh_n4 = [d["max_Rh"] for d in diag_n4]
    hyp_n4 = [d["hyp_gap"] for d in diag_n4]
    eucl_n4 = [d["eucl_gap"] for d in diag_n4]
    ax_b.semilogy(rh_n4, hyp_n4, color=ps.BLUE, lw=1.15, marker="o", markersize=4.8, label=r"Thm. 4 $n\!=\!4$ ($d_{\mathbb{D}}$)", zorder=5)
    ax_b.semilogy(rh_n4, eucl_n4, color=ps.BLUE, lw=0.75, linestyle=":", marker="o", markersize=4.4, markerfacecolor=ps.BG_WHITE, label=r"Thm. 4 $n\!=\!4$ (Eucl.)", zorder=4)

    # Theorem 4 n=5 hyperbolic closing gaps
    rh_n5 = [d["max_Rh"] for d in diag_n5]
    hyp_n5 = [d["hyp_gap"] for d in diag_n5]
    ax_b.semilogy(rh_n5, hyp_n5, color=ps.GREEN, lw=0.0, marker="s", markersize=4.6, label=r"Thm. 4 $n\!=\!5$ ($d_{\mathbb{D}}$)", zorder=6)

    # Clean direct tags for Omega_2, Omega_3, Omega_4 (n=4)
    offsets_b = [(0.1, 0.30), (0.3, 0.30), (-1.45, 2.7)]
    for idx_r, (rx_p, hy_p) in enumerate(zip(rh_n4, hyp_n4)):
        dx_t, mult_y = offsets_b[idx_r]
        ps.label_text(
            ax_b,
            rx_p + dx_t,
            hy_p * mult_y,
            rf"$\Omega_{idx_r + 2}$",
            color=ps.BLUE,
            fontsize=8.2,
            halo_width=1.8,
        )

    ax_b.set_xlim(0.0, 16.2)
    ax_b.set_ylim(3e-16, 5e-9)
    ax_b.set_yticks([1e-15, 1e-13, 1e-11, 1e-9])
    ax_b.set_xticks([0, 4, 8, 12, 16])
    ax_b.set_xlabel(r"Patch outer hyperbolic radius $R_h$", fontsize=9.0, labelpad=2)
    ax_b.set_ylabel("Max closing residual", fontsize=9.0, labelpad=2)
    ax_b.tick_params(labelsize=8.4)
    ax_b.grid(True, which="major", color="#E2E6EC", lw=0.5, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    leg_b = ax_b.legend(
        loc="upper left",
        ncol=2,
        fontsize=8.2,
        handlelength=1.7,
        labelspacing=0.30,
        borderpad=0.40,
        handletextpad=0.50,
        columnspacing=1.0,
    )
    ps.style_legend(leg_b)

    # =========================================================================
    # Panel (c): Far-Side Anchoring Stability Along partial Omega_2 (84 vertices)
    # =========================================================================
    ax_c = fig.add_axes([0.135, 0.058, 0.825, 0.242])
    fig.text(0.015, 0.312, "(c)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    ax_c.set_title(r"Round 3 ($\partial\Omega_2$, 84 Vertices, $n\!=\!4$)", fontsize=9.6, fontweight="bold", color=ps.BOUNDARY_INK, pad=5)

    xs_ib = np.arange(len(anch_trace))
    ax_c.semilogy(xs_ib, unanch_trace, color=ps.RED, lw=1.20, label="Unanchored chaining", zorder=4)
    ax_c.semilogy(xs_ib, anch_trace, color=ps.BLUE, lw=1.20, label="Far-side anchored", zorder=5)
    ax_c.axhline(5e-10, color=ps.AUX_GRAY, lw=0.85, dashes=ps.DASH_AUX, label=r"Tolerance ($5\times 10^{-10}$)", zorder=2)

    # Annotate exponential growth factor & flat anchored corridor cleanly in open space
    ps.label_text(
        ax_c,
        36.5,
        2.5e-6,
        r"$\sim 1.75^{i_b}$ blow-up",
        color=ps.RED,
        fontsize=8.3,
        ha="left",
        halo_width=2.0,
    )
    ps.label_text(
        ax_c,
        56.0,
        2.2e-11,
        r"Max. $\approx 1.64\times 10^{-12}$",
        color=ps.BLUE,
        fontsize=8.2,
        ha="center",
        halo_width=2.0,
    )

    ax_c.set_xlim(0, 83)
    ax_c.set_ylim(4e-15, 25.0)
    ax_c.set_yticks([1e-14, 1e-11, 1e-8, 1e-5, 1e-2, 1e1])
    ax_c.set_xticks([0, 20, 40, 60, 83])
    ax_c.set_xlabel(r"Boundary vertex step $i_b$ around $\partial\Omega_2$", fontsize=9.0, labelpad=2)
    ax_c.set_ylabel(r"Hyperbolic gap $d_{\mathbb{D}}$", fontsize=9.0, labelpad=2)
    ax_c.tick_params(labelsize=8.4)
    ax_c.grid(True, which="major", color="#E2E6EC", lw=0.5, zorder=0)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    leg_c = ax_c.legend(
        loc="upper left",
        fontsize=8.4,
        handlelength=1.8,
        labelspacing=0.32,
        borderpad=0.42,
        handletextpad=0.50,
    )
    ps.style_legend(leg_c)

    out_pdf = out_dir / "fig_ch7_pipeline_diagnostics.pdf"
    out_png = (preview_dir / "F23_preview.png") if preview_dir else None
    ps.save_figure(fig, out_pdf, out_png, dpi=240)
    print(f"[OK] Saved F23 -> {out_pdf}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chapter 7 vector figure F23.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview", type=Path, default=None)
    args = parser.parse_args()
    make_f23_pipeline_diagnostics(args.out, args.preview)


if __name__ == "__main__":
    main()
