"""Generate publication-grade vector PDF figures F14--F18 for Chapter 5.

Outputs (1:1 at xmumthesis textwidth = 6.0 in):
  - F14: fig_ch5_area_curve.pdf
         Strictly increasing hyperbolic area curves Area(P_a)/pi = (2(n-4)/pi)*arctan(a/2)
         for n = 5, 6 across a in [0, 4], contrasting dense rational-area levels with
         the discrete candidate sequence {a_N} and non-exceptional rational points.
  - F15: fig_ch5_redblue_matching.pdf
         (a) Red-blue arc coloring and side-length disparity on P_{0.10} (n = 5, ell_1 < ell_2/5)
             with a true-proportion bottom zoom.
         (b) Geometric failure of red-red (wedge gap 4*delta < u) and blue-blue pairings.
         (c) Forced 1-to-1 opposite-color matching and finite-M imbalance k*M != M on compact S.
  - F16: fig_ch5_angle_supply_demand.pdf
         (a) Two-level vertex angle supply-demand balance in H (n = 5, a = 1): 1 parent tile
             demanding 2k = 4 bottom w-angles supplied by k = 2 child tiles.
         (b) Separating hyperplane (-1, -2, 1) . p = 0 in the 2-simplex Delta^2 subset R^3,
             separating f_1 from conv(C) for a not in {a_N} and showing expansion at a = 2.
  - F17: fig_ch5_p2_dual_showcase.pdf
         2 x 2 dual-model showcase of the same pentagon P_2 (n = 5, a = a_8 = 2):
         (a, c) Hierarchical non-periodic tessellation {g_{l,m}(P_2)} in H and D (funneling to zeta = 1).
         (b, d) Isotropic (0; 2, 2, 2, 4) periodic tessellation in H and D, highlighting the
                connected two-cross M = 8-tile genus-2 fundamental domain.
  - F18: fig_ch5_parameter_map.pdf
         Consolidated three-track parameter-axis coverage map across a in (0, 3.65] (n = 5)
         comparing Lemma 1, small-a red-blue edges, and Theorem 6 supply-demand separation.
"""

from __future__ import annotations

import argparse
import cmath
from fractions import Fraction
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Patch, Polygon as MplPolygon, Rectangle
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_style as ps  # noqa: E402


DEFAULT_OUT_DIR = SCRIPT_DIR.parent / "figures"


# ---------------------------------------------------------------------------
# Shared geometry & group helpers
# ---------------------------------------------------------------------------
def pa_vertices_uhp(n: int, a: float, scale: float = 1.0, shift_x: float = 0.0) -> list[complex]:
    """Return sequential vertices [A_1, ..., A_n] of z -> scale*(z + shift_x) applied to P_a."""
    k = n - 3
    base = [complex((j - 1) * a, 1.0) for j in range(1, n - 1)]
    base.append(complex(k * a, float(k)))
    base.append(complex(0.0, float(k)))
    return [scale * (v + shift_x) for v in base]


def pa_boundary_disk(verts_uhp: list[complex], pts_per_edge: int = 44) -> np.ndarray:
    """Exact conformal boundary of Phi(P) in D sampled along orthogonal circular arcs."""
    verts_d = [complex(ps.cayley(v)) for v in verts_uhp]
    chunks = []
    n = len(verts_d)
    for idx in range(n):
        seg = ps.disk_geodesic_segment(verts_d[idx], verts_d[(idx + 1) % n], n_pts=pts_per_edge)
        chunks.append(seg[:-1] if idx < n - 1 else seg)
    return np.concatenate(chunks)


def disk_polygon_from_disk_verts(verts_d: list[complex], pts_per_edge: int = 40) -> np.ndarray:
    """Sample exact geodesic boundary in D from sequential vertices already in D."""
    chunks = []
    n = len(verts_d)
    for idx in range(n):
        seg = ps.disk_geodesic_segment(verts_d[idx], verts_d[(idx + 1) % n], n_pts=pts_per_edge)
        chunks.append(seg[:-1] if idx < n - 1 else seg)
    return np.concatenate(chunks)


def draw_pa_colored_edges_uhp(
    ax: plt.Axes,
    verts: list[complex],
    *,
    lw_arc: float = ps.LW_EMPH,
    lw_vert: float = 0.85,
    pts_per_arc: int = 80,
    zorder: int = 5,
) -> None:
    """Draw P_a edges with semantic colors: 1 blue top arc, k red bottom arcs, 2 charcoal vertical sides."""
    n = len(verts)
    k = n - 3
    for j in range(k):
        seg = ps.uhp_geodesic_segment(verts[j], verts[j + 1], n_pts=pts_per_arc)
        ax.plot(seg.real, seg.imag, color=ps.RED, lw=lw_arc, zorder=zorder + 1)
    ax.plot(
        [verts[k].real, verts[k + 1].real],
        [verts[k].imag, verts[k + 1].imag],
        color=ps.CHARCOAL,
        lw=lw_vert,
        zorder=zorder,
    )
    ax.plot(
        [verts[k + 2].real, verts[0].real],
        [verts[k + 2].imag, verts[0].imag],
        color=ps.CHARCOAL,
        lw=lw_vert,
        zorder=zorder,
    )
    top_seg = ps.uhp_geodesic_segment(verts[k + 1], verts[k + 2], n_pts=pts_per_arc)
    ax.plot(top_seg.real, top_seg.imag, color=ps.BLUE, lw=lw_arc, zorder=zorder + 1)


def tangent_vec_uhp(p: complex, q: complex) -> complex:
    """Unit Euclidean tangent vector in H at p pointing along geodesic toward q."""
    params = ps.uhp_circle_params(p, q)
    if params is None:
        return 1j if q.imag > p.imag else -1j
    x0, _ = params
    t = complex(-p.imag, p.real - x0)
    if t.real * (q.real - p.real) + t.imag * (q.imag - p.imag) < 0.0:
        t = -t
    return t / abs(t)


def uhp_rot(z: complex, z0: complex, theta: float) -> complex:
    """Counterclockwise hyperbolic rotation in H about z0 by angle theta."""
    w = (z - z0) / (z - z0.conjugate())
    w2 = w * cmath.exp(1j * theta)
    return (w2 * z0.conjugate() - z0) / (w2 - 1.0)


def uhp_midpoint(p: complex, q: complex) -> complex:
    w_q = (q - p) / (q - p.conjugate())
    r = abs(w_q)
    t = r / (1.0 + math.sqrt(max(0.0, 1.0 - r * r)))
    w_mid = (w_q / r) * t
    return (w_mid * p.conjugate() - p) / (w_mid - 1.0)


def uhp_half_turn_edge(z: complex, p: complex, q: complex) -> complex:
    return uhp_rot(z, uhp_midpoint(p, q), math.pi)


# ---------------------------------------------------------------------------
# F14: Monotone Area Variation & Dense Rational Levels vs. Discrete {a_N}
# ---------------------------------------------------------------------------
def make_f14_area_curve(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 3.85))
    ax = fig.add_axes([0.105, 0.145, 0.870, 0.815])

    a_max = 4.00
    ax.set_xlim(0.0, a_max)
    ax.set_ylim(0.0, 2.22)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.80)
    ax.spines["bottom"].set_linewidth(0.80)

    a_5 = 2.0 * math.tan(math.pi / 10.0)

    # Highlight small-parameter zone (0, a_5) softly to show dense rational hits inside it
    ax.axvspan(0.0, a_5, ymin=0.0, ymax=0.95, facecolor=ps.FILL_LIGHT_GRAY, zorder=0)
    ps.label_text(
        ax,
        0.325,
        0.72,
        r"$(0, a_5)$:" + "\n" + "dense rational\narea levels",
        fontsize=8.6,
        color=ps.CHARCOAL,
        halo=True,
        halo_width=2.6,
        zorder=3,
    )

    # Horizontal asymptotes for n = 5 (y = 1) and n = 6 (y = 2)
    ax.plot([0.0, a_max], [1.0, 1.0], color=ps.BLUE, lw=0.65, dashes=ps.DASH_AUX, zorder=1)
    ax.plot([0.0, a_max], [2.0, 2.0], color=ps.AMBER, lw=0.65, dashes=ps.DASH_AUX, zorder=1)
    ps.label_text(ax, 3.96, 1.045, r"asymptote $1$ ($n = 5$)", color=ps.BLUE, fontsize=9.0, ha="right", va="bottom")
    ps.label_text(ax, 3.96, 2.045, r"asymptote $2$ ($n = 6$)", color=ps.AMBER, fontsize=9.0, ha="right", va="bottom")

    # Representative dense rational-area horizontal gridlines meeting the n = 5 curve
    rat_levels_n5 = [
        Fraction(1, 24),
        Fraction(1, 14),
        Fraction(1, 9),
        Fraction(1, 7),
        Fraction(1, 5),
        Fraction(2, 7),
        Fraction(1, 3),
        Fraction(3, 7),
        Fraction(1, 2),
        Fraction(3, 5),
        Fraction(2, 3),
    ]
    for y_fr in rat_levels_n5:
        yv = float(y_fr)
        av = 2.0 * math.tan(0.5 * math.pi * yv)
        if av <= a_max:
            ax.plot([0.0, av], [yv, yv], color=ps.MUTED_GRAY, lw=0.46, dashes=ps.DOTTED_AUX, zorder=1)
            if av < a_5:
                ax.plot([av, av], [0.0, yv], color=ps.MUTED_GRAY, lw=0.42, dashes=ps.DOTTED_AUX, zorder=1)

    # Smooth monotone area curves for n = 5 and n = 6
    a_grid = np.linspace(0.0, a_max, 500)
    y_n5 = (2.0 / math.pi) * np.arctan(0.5 * a_grid)
    y_n6 = (4.0 / math.pi) * np.arctan(0.5 * a_grid)
    ax.plot(a_grid, y_n6, color=ps.AMBER, lw=1.55, zorder=4)
    ax.plot(a_grid, y_n5, color=ps.BLUE, lw=1.70, zorder=5)

    ps.label_text(
        ax,
        2.72,
        1.48,
        r"$n = 6$: $\frac{4}{\pi}\arctan(\frac{a}{2})$",
        color=ps.AMBER,
        fontsize=9.4,
        ha="left",
    )
    ps.label_text(
        ax,
        2.05,
        0.80,
        r"$n = 5$: $\frac{2}{\pi}\arctan(\frac{a}{2})$",
        color=ps.BLUE,
        fontsize=9.4,
        ha="left",
    )

    # Non-exceptional rational-area witness: a = 2*tan(pi/7), Area/pi = 2/7
    a_rat7 = 2.0 * math.tan(math.pi / 7.0)
    y_rat7 = 2.0 / 7.0
    ax.plot([a_rat7, a_rat7], [0.0, y_rat7], color=ps.GREEN, lw=0.65, dashes=ps.DASH_AUX, zorder=3)
    ax.plot(
        [a_rat7],
        [y_rat7],
        marker="D",
        markersize=5.2,
        markerfacecolor=ps.GREEN,
        markeredgecolor=ps.BG_WHITE,
        markeredgewidth=0.6,
        zorder=8,
    )
    ax.add_artist(
        FancyArrowPatch(
            (1.18, 1.13),
            (a_rat7 + 0.02, y_rat7 + 0.04),
            connectionstyle="arc3,rad=-0.12",
            arrowstyle="->,head_length=4.0,head_width=2.5",
            lw=0.85,
            color=ps.GREEN,
            zorder=9,
        )
    )
    ps.label_text(
        ax,
        0.72,
        1.20,
        r"$2\tan(\frac{\pi}{7}) \approx 0.963$ ($\frac{2}{7}\pi$: Thm. 6 rules out)",
        fontsize=8.9,
        color=ps.GREEN,
        ha="left",
        zorder=9,
    )

    # Discrete Theorem 6 candidate sequence a_N = 2*cot(2*pi/N) on n = 5 curve
    aN_specs = [
        (5, False, r"$a_5$", (6, -3)),
        (6, True, r"$a_6$", (5, -13)),
        (7, False, r"$a_7$", (-4, -14)),
        (8, True, r"$a_8\!=\!2\ (P_2)$", (5, -14)),
        (10, True, r"$a_{10}$", (-2, 8)),
        (12, True, r"$a_{12}$", (-4, 8)),
    ]
    for N_val, is_even_periodic, lbl_str, (dx_pt, dy_pt) in aN_specs:
        a_pt = 2.0 / math.tan(2.0 * math.pi / N_val)
        y_pt = 1.0 - 4.0 / N_val
        ax.plot([a_pt, a_pt], [0.0, y_pt], color=ps.AUX_GRAY, lw=0.55, dashes=ps.DASH_AUX, zorder=2)
        if is_even_periodic:
            ms = 6.0 if N_val == 8 else 4.9
            ax.plot(
                [a_pt],
                [y_pt],
                marker="o",
                markersize=ms,
                markerfacecolor=ps.RED,
                markeredgecolor=ps.BOUNDARY_INK,
                markeredgewidth=0.75,
                zorder=9,
            )
            lbl_col = ps.RED if N_val == 8 else ps.BOUNDARY_INK
        else:
            ax.plot(
                [a_pt],
                [y_pt],
                marker="o",
                markersize=5.0,
                markerfacecolor=ps.BG_WHITE,
                markeredgecolor=ps.BOUNDARY_INK,
                markeredgewidth=1.05,
                zorder=9,
            )
            lbl_col = ps.BOUNDARY_INK
        txt_ann = ax.annotate(
            lbl_str,
            xy=(a_pt, y_pt),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            fontsize=9.0,
            color=lbl_col,
            ha="left" if dx_pt >= 0 else "right",
            va="bottom" if dy_pt >= 0 else "top",
            zorder=10,
        )
        txt_ann.set_path_effects([ps.pe.withStroke(linewidth=2.4, foreground=ps.BG_WHITE)])

    ax.set_xticks([0.0, round(a_5, 3), 1.0, 2.0, 3.0, 4.0])
    ax.set_xticklabels([r"$0$", r"$a_5$", r"$1$", r"$2$", r"$3$", r"$4$"], fontsize=ps.FONT_SMALL)
    ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax.set_yticklabels([r"$0$", r"$0.5$", r"$1.0$", r"$1.5$", r"$2.0$"], fontsize=ps.FONT_SMALL)
    ax.set_xlabel(r"Parameter $a > 0$", fontsize=ps.FONT_LABEL, labelpad=4)
    ax.set_ylabel(r"Normalized area $\mathrm{Area}(P_a)\,/\,\pi$", fontsize=ps.FONT_LABEL, labelpad=5)

    # Prominent, crystal-clear framed legend box in the open upper-left region
    leg_handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=5.4, markerfacecolor=ps.RED, markeredgecolor=ps.BOUNDARY_INK, markeredgewidth=0.75, label=r"Even $a_N$ (periodic at $n = 5$)"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=5.2, markerfacecolor=ps.BG_WHITE, markeredgecolor=ps.BOUNDARY_INK, markeredgewidth=1.05, label=r"Odd $a_N$ ($u = 2\pi/N$, undecided)"),
        Line2D([0], [0], marker="D", linestyle="None", markersize=5.0, markerfacecolor=ps.GREEN, markeredgecolor=ps.BG_WHITE, label=r"Rational area ruled out by Thm. 6"),
    ]
    leg = ax.legend(
        handles=leg_handles,
        loc="upper left",
        bbox_to_anchor=(0.175, 0.99),
        fontsize=9.0,
        handletextpad=0.5,
        borderpad=0.45,
        labelspacing=0.35,
    )
    ps.style_legend(leg)

    pdf_out = out_dir / "fig_ch5_area_curve.pdf"
    png_out = (preview_dir / "F14_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F14 -> {pdf_out}")


# ---------------------------------------------------------------------------
# F15: Red-Blue Edge Coloring & Small-a Pairing Obstructions
# ---------------------------------------------------------------------------
def make_f15_redblue_matching(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 5.15))

    ax_a = fig.add_axes([0.025, 0.515, 0.445, 0.435])
    ax_zoom = fig.add_axes([0.215, 0.585, 0.245, 0.195])
    ax_b1 = fig.add_axes([0.505, 0.745, 0.475, 0.215])
    ax_b2 = fig.add_axes([0.505, 0.510, 0.475, 0.215])
    ax_c = fig.add_axes([0.200, 0.025, 0.600, 0.445])

    fig.text(0.020, 0.962, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.500, 0.962, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.460, "(c)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    # ---------------- Panel (a): True 1:1 P_{0.10} (n = 5, ell_1 < ell_2 / 5) + bottom zoom ----------------
    n_val, a_small = 5, 0.10
    xlim_a = (-0.28, 1.38)
    ylim_a = (0.0, 2.36)
    ps.setup_geometric_axes(ax_a, xlim_a, ylim_a)

    verts_sm = pa_vertices_uhp(n_val, a_small)
    poly_sm = ps.polygon_boundary_uhp(verts_sm, pts_per_edge=60)
    ps.assert_complete_in_viewport(poly_sm, xlim_a, ylim_a, margin_x=0.05, margin_y_top=0.15, name="F15a P_0.10")
    ps.fill_complex_region(ax_a, poly_sm, facecolor=ps.FILL_BLUE, zorder=2)
    draw_pa_colored_edges_uhp(ax_a, verts_sm, lw_arc=1.35, lw_vert=0.95, zorder=5)
    for v_pt in verts_sm:
        ps.draw_point(ax_a, v_pt, size=2.2, zorder=8)

    # Zoom indicator box around bottom red arcs [0, 0.20] x [1.0]
    zbox = (-0.04, 0.92, 0.28, 0.16)
    ax_a.add_patch(
        Rectangle(
            (zbox[0], zbox[1]),
            zbox[2],
            zbox[3],
            fill=False,
            edgecolor=ps.AUX_GRAY,
            lw=0.55,
            linestyle="--",
            zorder=7,
        )
    )
    ps.draw_uhp_boundary(ax_a, xlim_a, ticks=[(0.0, r"$0$")], show_label=False)
    ps.label_text(ax_a, 0.10, 2.18, r"$1$ blue ($\ell_1$)", color=ps.BLUE, fontsize=8.8)
    ps.label_text(ax_a, -0.05, 1.50, r"$\ell_2$", color=ps.CHARCOAL, fontsize=9.0, ha="right")
    ps.label_text(ax_a, 0.26, 1.58, r"$\ell_2\!=\!\ln 2$" + "\n" + r"$> 5\ell_1$", color=ps.CHARCOAL, fontsize=8.6, ha="left")
    ps.label_text(ax_a, 0.10, 0.22, r"$P_{0.10}$ ($n\!=\!5$)", color=ps.BOUNDARY_INK, fontsize=8.8)

    # True-proportion inset zoom of bottom red arcs A_1 A_2 and A_2 A_3
    zx_lim = (-0.035, 0.235)
    zy_lim = (0.935, 1.115)
    ax_zoom.set_xlim(*zx_lim)
    ax_zoom.set_ylim(*zy_lim)
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.set_xticks([])
    ax_zoom.set_yticks([])
    for sp in ax_zoom.spines.values():
        sp.set_edgecolor(ps.AUX_GRAY)
        sp.set_linewidth(0.55)

    ps.fill_complex_region(ax_zoom, poly_sm, facecolor=ps.FILL_BLUE, zorder=1)
    ax_zoom.plot([-0.03, 0.23], [1.0, 1.0], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=2)
    draw_pa_colored_edges_uhp(ax_zoom, verts_sm, lw_arc=1.35, lw_vert=0.90, zorder=4)
    for idx_v in (0, 1, 2):
        ps.draw_point(ax_zoom, verts_sm[idx_v], size=2.5, zorder=8)
    ps.label_text(ax_zoom, 0.10, 1.054, r"$v \approx 174^\circ$", color=ps.CHARCOAL, fontsize=8.4)
    ps.label_text(ax_zoom, 0.10, 0.960, r"$2$ red arcs ($\ell_1$)", color=ps.RED, fontsize=8.3)

    for (xa, ya), (xb, yb) in [((0.24, 1.08), (zx_lim[0], zy_lim[1])), ((0.24, 0.92), (zx_lim[0], zy_lim[0]))]:
        fig.add_artist(
            ConnectionPatch(
                xyA=(xa, ya),
                coordsA=ax_a.transData,
                xyB=(xb, yb),
                coordsB=ax_zoom.transData,
                color=ps.AUX_GRAY,
                lw=0.48,
                linestyle="--",
            )
        )

    # ---------------- Panel (b1): Red-red collision leaves forbidden 4*delta < u gap ----------------
    ps.setup_geometric_axes(ax_b1, (-1.28, 1.38), (-0.84, 0.88))
    delta_vis = math.radians(10.0)  # 0 < delta < pi/10 = 18 deg (strictly inside small-a regime!)
    v_ang = math.pi - 2.0 * delta_vis  # 160 deg
    r_ray = 0.84

    # Shared red edge pointing right along angle 0; upper tile occupies [0, +v_ang], lower tile occupies [-v_ang, 0]
    th_up = np.linspace(0.0, v_ang, 80)
    th_dn = np.linspace(-v_ang, 0.0, 80)
    pts_up = np.concatenate([[0j], 0.72 * np.exp(1j * th_up)])
    pts_dn = np.concatenate([[0j], 0.72 * np.exp(1j * th_dn)])
    ps.fill_complex_region(ax_b1, pts_up, facecolor=ps.FILL_LIGHT_GRAY, zorder=1)
    ps.fill_complex_region(ax_b1, pts_dn, facecolor=ps.FILL_LIGHT_GRAY, zorder=1)

    # Forbidden narrow gap [v_ang, 2*pi - v_ang] of angular width 4*delta < u
    th_gap = np.linspace(v_ang, 2.0 * math.pi - v_ang, 60)
    pts_gap = np.concatenate([[0j], 0.76 * np.exp(1j * th_gap)])
    ps.fill_complex_region(ax_b1, pts_gap, facecolor=ps.FILL_APRICOT, edgecolor=ps.RED, lw=0.60, zorder=2)

    # Shared red arc and outer red arcs radiating from the v-vertex
    ax_b1.plot([0.0, r_ray], [0.0, 0.0], color=ps.RED, lw=1.65, zorder=6)
    ax_b1.plot([0.0, r_ray * math.cos(v_ang)], [0.0, r_ray * math.sin(v_ang)], color=ps.RED, lw=1.15, zorder=5)
    ax_b1.plot([0.0, r_ray * math.cos(-v_ang)], [0.0, r_ray * math.sin(-v_ang)], color=ps.RED, lw=1.15, zorder=5)
    ps.draw_point(ax_b1, 0j, size=3.0, zorder=8)

    ps.label_text(ax_b1, 0.12, 0.34, r"$v$", fontsize=9.4)
    ps.label_text(ax_b1, 0.12, -0.34, r"$v$", fontsize=9.4)
    ps.label_text(ax_b1, 0.86, 0.0, "red\u2013red\n" + r"($\times$)", color=ps.RED, fontsize=8.7, ha="left")
    ps.label_text(ax_b1, -0.82, 0.0, r"gap $4\delta < u$", color=ps.RED, fontsize=8.7)

    # ---------------- Panel (b2): Blue-blue pairing blocked by outer uncolored sides ell_2 ----------------
    ps.setup_geometric_axes(ax_b2, (-1.28, 1.38), (-0.84, 0.88))
    w_ang = 0.5 * math.pi + delta_vis  # 100 deg

    th_w_up = np.linspace(0.0, w_ang, 60)
    th_w_dn = np.linspace(-w_ang, 0.0, 60)
    ps.fill_complex_region(ax_b2, np.concatenate([[0j], 0.68 * np.exp(1j * th_w_up)]), facecolor=ps.FILL_LIGHT_GRAY, zorder=1)
    ps.fill_complex_region(ax_b2, np.concatenate([[0j], 0.68 * np.exp(1j * th_w_dn)]), facecolor=ps.FILL_LIGHT_GRAY, zorder=1)

    # Remaining angle 2*pi - 2*w = pi - 2*delta = 2*u split by dashed red-red ray along pi
    th_rem = np.linspace(w_ang, 2.0 * math.pi - w_ang, 60)
    ps.fill_complex_region(ax_b2, np.concatenate([[0j], 0.68 * np.exp(1j * th_rem)]), facecolor=ps.FILL_PURPLE, zorder=1)

    # Shared blue edge (len ell_1) and two long outer uncolored edges (len ell_2)
    ax_b2.plot([0.0, 0.72], [0.0, 0.0], color=ps.BLUE, lw=1.65, zorder=6)
    ax_b2.plot([0.0, 0.82 * math.cos(w_ang)], [0.0, 0.82 * math.sin(w_ang)], color=ps.CHARCOAL, lw=1.25, zorder=5)
    ax_b2.plot([0.0, 0.82 * math.cos(-w_ang)], [0.0, 0.82 * math.sin(-w_ang)], color=ps.CHARCOAL, lw=1.25, zorder=5)
    ax_b2.plot([0.0, -0.74], [0.0, 0.0], color=ps.RED, lw=1.05, dashes=ps.DASH_AUX, zorder=5)
    ps.draw_point(ax_b2, 0j, size=3.0, zorder=8)

    ps.label_text(ax_b2, 0.16, 0.30, r"$w$", fontsize=9.4)
    ps.label_text(ax_b2, 0.16, -0.30, r"$w$", fontsize=9.4)
    ps.label_text(ax_b2, -0.34, 0.56, r"$\ell_2$", color=ps.CHARCOAL, fontsize=8.9)
    ps.label_text(ax_b2, -0.34, -0.56, r"$\ell_2$", color=ps.CHARCOAL, fontsize=8.9)
    ps.label_text(ax_b2, 0.76, 0.0, "blue\u2013blue\n" + r"($\times$)", color=ps.BLUE, fontsize=8.7, ha="left")
    ps.label_text(ax_b2, -0.82, 0.24, r"$v$: $\ell_1 \ne \ell_2$", color=ps.RED, fontsize=8.5)
    ps.label_text(ax_b2, -0.82, -0.24, "$2u$: red\u2013red", color=ps.RED, fontsize=8.5)

    # ---------------- Panel (c): Forced opposite-color match -> k*M = M contradiction ----------------
    xlim_c = (-0.25, 2.25)
    ylim_c = (-0.65, 2.28)
    ps.setup_geometric_axes(ax_c, xlim_c, ylim_c)

    # Parent tile (a = 1.0 schematic in H) and 2 child tiles docked along red-blue seams
    a_c = 1.0
    v_par = pa_vertices_uhp(5, a_c, scale=1.0, shift_x=0.0)
    v_ch0 = pa_vertices_uhp(5, a_c, scale=0.5, shift_x=0.0)
    v_ch1 = pa_vertices_uhp(5, a_c, scale=0.5, shift_x=2.0)

    for v_t, fc in ((v_par, ps.FILL_BLUE), (v_ch0, ps.FILL_APRICOT), (v_ch1, ps.FILL_APRICOT)):
        p_t = ps.polygon_boundary_uhp(v_t, pts_per_edge=54)
        ps.assert_complete_in_viewport(p_t, xlim_c, ylim_c, margin_x=0.08, margin_y_top=0.04, name="F15c tile")
        ps.fill_complex_region(ax_c, p_t, facecolor=fc, zorder=2)
        ax_c.plot(p_t.real, p_t.imag, color=ps.CHARCOAL, lw=0.75, zorder=3)

    # Draw parent top blue arc and separated red/blue parallel highlight along C_0
    top_par = ps.uhp_geodesic_segment(v_par[3], v_par[4], n_pts=60)
    ax_c.plot(top_par.real, top_par.imag, color=ps.BLUE, lw=1.35, zorder=6)
    for j_arc in (0, 1):
        arc_rb = ps.uhp_geodesic_segment(v_par[j_arc], v_par[j_arc + 1], n_pts=50)
        ax_c.plot(arc_rb.real, arc_rb.imag + 0.022, color=ps.RED, lw=1.25, zorder=7)
        ax_c.plot(arc_rb.real, arc_rb.imag - 0.022, color=ps.BLUE, lw=1.25, zorder=7)

    ps.label_text(ax_c, 1.00, 1.56, r"$1$ parent ($k\!=\!2$ red)", fontsize=8.7)
    ps.label_text(ax_c, 1.00, 0.72, r"$2$ children ($2$ blue)", fontsize=8.6)

    # Compact quotient finite-M contradiction ledger card
    ax_c.add_patch(
        FancyBboxPatch(
            (-0.18, -0.60),
            2.36,
            0.96,
            boxstyle="round,pad=0.04,rounding_size=0.06",
            facecolor=ps.FILL_LIGHT_GRAY,
            edgecolor=ps.CHARCOAL,
            lw=0.75,
            zorder=5,
        )
    )
    ps.label_text(
        ax_c,
        1.00,
        -0.12,
        r"On compact $S$ ($M$ tiles):" + "\n" + r"$(n - 3)M\ \mathrm{red} = M\ \mathrm{blue}$" + "\n" + r"$\Rightarrow\ k = 1$ (impossible)",
        fontsize=8.5,
        color=ps.BOUNDARY_INK,
        halo=False,
        zorder=8,
    )

    pdf_out = out_dir / "fig_ch5_redblue_matching.pdf"
    png_out = (preview_dir / "F15_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F15 -> {pdf_out}")


# ---------------------------------------------------------------------------
# F16: Vertex Angle Supply-Demand in H & Separating Hyperplane in Delta^2
# ---------------------------------------------------------------------------
def make_f16_angle_supply_demand(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 7.15))
    ax_a = fig.add_axes([0.100, 0.555, 0.800, 0.405])
    ax_b = fig.add_axes([0.140, 0.095, 0.720, 0.425])

    fig.text(0.020, 0.962, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.515, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    # Shared bottom legend bar making every sector and simplex symbol unmistakably clear
    leg_handles = [
        Patch(facecolor=ps.FILL_BLUE, edgecolor=ps.CHARCOAL, lw=0.6, label=r"Corner $u$"),
        Patch(facecolor=ps.FILL_APRICOT, edgecolor=ps.CHARCOAL, lw=0.6, label=r"Corner $v = 2u$"),
        Patch(facecolor=ps.FILL_GREEN, edgecolor=ps.CHARCOAL, lw=0.6, label=r"Corner $w = \pi - u$"),
        Line2D([0], [0], color=ps.GREEN, lw=2.2, label=r"$\mathrm{conv}(C)$ ($a \notin \{a_N\}$)"),
        Line2D([0], [0], color=ps.AMBER, lw=1.1, dashes=ps.DASH_AUX, label=r"$4v = 2\pi$ chord ($a = 2$)"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=5.0, markerfacecolor=ps.RED, markeredgecolor=ps.RED, label=r"Tile $f_1$ ($n = 5$)"),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=3,
        fontsize=8.8,
        handlelength=1.8,
        columnspacing=1.2,
    )
    ps.style_legend(leg)

    # ---------------- Panel (a): Two-level w-angle supply-demand in H (n = 5, a = 1) ----------------
    n_val, a_val, k_val = 5, 1.0, 2
    xlim_a = (-0.95, 2.95)
    ylim_a = (0.0, 2.76)
    ps.setup_geometric_axes(ax_a, xlim_a, ylim_a)

    # Short dashed context stubs on either side of [0, 2] so P_a fills the viewport generously!
    for x_c0, x_c1, rad_c, s_lo, s_hi in (
        (-0.5, -0.5, math.hypot(1.0, 0.25), 0.0, 0.72),
        (2.5, 2.5, math.hypot(1.0, 0.25), 0.28, 1.0),
    ):
        pass
    for seg_stub in (
        ps.uhp_geodesic_segment(complex(-0.72, math.sqrt(1.25 - 0.22**2)), complex(0.0, 1.0), n_pts=30),
        ps.uhp_geodesic_segment(complex(2.0, 1.0), complex(2.72, math.sqrt(1.25 - 0.22**2)), n_pts=30),
        ps.uhp_geodesic_segment(complex(-0.72, math.sqrt(5.0 - 0.28**2)), complex(0.0, 2.0), n_pts=30),
        ps.uhp_geodesic_segment(complex(2.0, 2.0), complex(2.72, math.sqrt(5.0 - 0.28**2)), n_pts=30),
    ):
        ax_a.plot(seg_stub.real, seg_stub.imag, color=ps.MUTED_GRAY, lw=0.60, dashes=ps.DASH_AUX, zorder=2)

    # Featured parent P_1 (l=0, m=0) and k=2 child tiles (l=-1, m=0, 1)
    v_parent = pa_vertices_uhp(n_val, a_val, scale=1.0, shift_x=0.0)
    v_child0 = pa_vertices_uhp(n_val, a_val, scale=0.5, shift_x=0.0)
    v_child1 = pa_vertices_uhp(n_val, a_val, scale=0.5, shift_x=2.0)

    for v_t, fc, lw_e, col_e, zo in (
        (v_child0, ps.FILL_LIGHT_GRAY, 0.95, ps.CHARCOAL, 3),
        (v_child1, ps.FILL_LIGHT_GRAY, 0.95, ps.CHARCOAL, 3),
        (v_parent, ps.FILL_LIGHT_GRAY, ps.LW_EMPH + 0.15, ps.BLUE, 5),
    ):
        p_t = ps.polygon_boundary_uhp(v_t, pts_per_edge=64)
        ps.assert_complete_in_viewport(p_t, xlim_a, ylim_a, margin_x=0.15, margin_y_top=0.15, name="F16a main")
        ps.fill_complex_region(ax_a, p_t, facecolor=fc, zorder=2)
        ax_a.plot(p_t.real, p_t.imag, color=col_e, lw=lw_e, zorder=zo)

    # Draw angle sectors on parent P_1 (u: FILL_BLUE, v: FILL_APRICOT, w: FILL_GREEN)
    parent_sectors = [
        (0, ps.FILL_BLUE, r"$u$", 0.23),
        (1, ps.FILL_APRICOT, r"$v$", 0.23),
        (2, ps.FILL_BLUE, r"$u$", 0.23),
        (3, ps.FILL_GREEN, r"$w$", 0.23),
        (4, ps.FILL_GREEN, r"$w$", 0.23),
    ]
    for idx_v, s_col, s_lbl, s_rad in parent_sectors:
        p = v_parent[idx_v]
        ps.draw_angle_sector(
            ax_a,
            p,
            tangent_vec_uhp(p, v_parent[(idx_v - 1) % 5]),
            tangent_vec_uhp(p, v_parent[(idx_v + 1) % 5]),
            radius=s_rad,
            fill_color=s_col,
            edge_color=ps.CHARCOAL,
            label=s_lbl,
            label_scale=1.55,
            fontsize=9.2,
            zorder=6,
        )

    # Draw the 4 upward-supplied w-sectors from the 2 child tiles (and neighbor u/w-sectors at A_1, A_3)
    child_w_specs = [
        (v_child0, 4, 0.18, True),
        (v_child0, 3, 0.18, True),
        (v_child1, 4, 0.18, True),
        (v_child1, 3, 0.18, True),
        (pa_vertices_uhp(n_val, a_val, scale=0.5, shift_x=-2.0), 3, 0.17, False),
        (pa_vertices_uhp(n_val, a_val, scale=0.5, shift_x=4.0), 4, 0.17, False),
        (pa_vertices_uhp(n_val, a_val, scale=1.0, shift_x=-2.0), 2, 0.19, False),
        (pa_vertices_uhp(n_val, a_val, scale=1.0, shift_x=2.0), 0, 0.19, False),
    ]
    for v_tile, idx_v, rad_c, show_w in child_w_specs:
        p = v_tile[idx_v]
        is_u = idx_v in (0, 2)
        ps.draw_angle_sector(
            ax_a,
            p,
            tangent_vec_uhp(p, v_tile[(idx_v - 1) % 5]),
            tangent_vec_uhp(p, v_tile[(idx_v + 1) % 5]),
            radius=rad_c,
            fill_color=ps.FILL_BLUE if is_u else ps.FILL_GREEN,
            edge_color=ps.CHARCOAL,
            lw=0.52,
            label=(r"$w$" if show_w else None),
            label_scale=1.48,
            fontsize=8.6,
            zorder=4,
        )

    for z_v in (1j, 1.0 + 1j, 2.0 + 1j):
        ps.draw_point(ax_a, z_v, size=3.0, zorder=9)

    ps.draw_uhp_boundary(
        ax_a,
        xlim_a,
        ticks=[(0.0, r"$0$"), (1.0, r"$1$"), (2.0, r"$2$")],
        label_pos=(2.90, 0.09),
    )

    ps.label_text(ax_a, 1.00, 2.50, r"Parent supplies $2w$", color=ps.GREEN, fontsize=9.4)
    ps.label_text(ax_a, 1.00, 1.62, r"$P_a$ ($n\!=\!5$)", color=ps.BLUE, fontsize=9.6)
    ps.label_text(ax_a, 1.00, 0.22, r"$k\!=\!2$ children supply $4w$ ($= 2k\,w$)", color=ps.CHARCOAL, fontsize=9.0)
    ps.label_text(ax_a, -0.52, 0.98, r"$2u\!+\!2w$", color=ps.CHARCOAL, fontsize=8.8)
    ps.label_text(ax_a, 2.52, 0.98, r"$2u\!+\!2w$", color=ps.CHARCOAL, fontsize=8.8)

    # ---------------- Panel (b): Separating hyperplane in 2-simplex Delta^2 subset R^3 ----------------
    ps.setup_geometric_axes(ax_b, (-0.18, 1.24), (-0.15, 1.02))

    V_u = complex(0.0, 0.0)
    V_v = complex(1.0, 0.0)
    V_w = complex(0.5, math.sqrt(3.0) / 2.0)

    def bary(p1: float, p2: float, p3: float) -> complex:
        return p1 * V_u + p2 * V_v + p3 * V_w

    q_I = bary(0.5, 0.0, 0.5)               # (1,0,1) and (2,0,2)
    q_II = bary(0.0, 1.0 / 3.0, 2.0 / 3.0)  # (0,1,2)
    f1_5 = bary(0.4, 0.2, 0.4)              # P_a tile vector for n = 5
    f1_6 = bary(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)  # P_a tile vector for n = 6

    # Fill simplex Delta^2: negative half-space (-1,-2,1).p < 0 shaded softly
    neg_quad = np.array([V_u, V_v, q_II, q_I])
    pos_tri = np.array([q_I, q_II, V_w])
    ps.fill_complex_region(ax_b, neg_quad, facecolor=ps.FILL_LIGHT_GRAY, zorder=1)
    ps.fill_complex_region(ax_b, pos_tri, facecolor=ps.BG_WHITE, zorder=1)

    # Simplex outer triangle
    tri_pts = np.array([V_u, V_v, V_w, V_u])
    ax_b.plot(tri_pts.real, tri_pts.imag, color=ps.CHARCOAL, lw=0.95, zorder=3)

    # Dashed chord capturing f_1 at exceptional parameter a = a_8 = 2 via 4v = 2*pi -> V_v = (0,1,0)
    ax_b.plot([q_I.real, V_v.real], [q_I.imag, V_v.imag], color=ps.AMBER, lw=1.10, dashes=ps.DASH_AUX, zorder=4)
    ax_b.plot([q_II.real, V_v.real], [q_II.imag, V_v.imag], color=ps.AMBER, lw=0.85, dashes=ps.DOTTED_AUX, zorder=4)

    # Extended separating line (-1, -2, 1) . p = 0 and bold segment conv(C) = [q_I, q_II]
    dir_sep = (q_II - q_I) / abs(q_II - q_I)
    ext_L = q_I - 0.10 * dir_sep
    ext_R = q_II + 0.10 * dir_sep
    ax_b.plot([ext_L.real, ext_R.real], [ext_L.imag, ext_R.imag], color=ps.GREEN, lw=0.85, dashes=ps.DASH_AUX, zorder=5)
    ax_b.plot([q_I.real, q_II.real], [q_I.imag, q_II.imag], color=ps.GREEN, lw=2.35, zorder=6)

    # Normal vector arrow pointing into (-1, -2, 1) . p > 0
    mid_sep = 0.5 * (q_I + q_II)
    n_perp = complex(-dir_sep.imag, dir_sep.real)
    if (mid_sep + 0.1 * n_perp).imag < mid_sep.imag:
        n_perp = -n_perp
    n_tip = mid_sep + 0.17 * n_perp
    ax_b.add_artist(
        FancyArrowPatch(
            (mid_sep.real, mid_sep.imag),
            (n_tip.real, n_tip.imag),
            arrowstyle="->,head_length=4.0,head_width=2.5",
            lw=0.95,
            color=ps.GREEN,
            zorder=7,
        )
    )

    # Plot C vertices and separated tile frequency vectors f_1
    for pt_c in (q_I, q_II):
        ps.draw_point(ax_b, pt_c, color=ps.GREEN, facecolor=ps.GREEN, size=4.6, zorder=8)
    ps.draw_point(ax_b, V_v, color=ps.AMBER, facecolor=ps.BG_WHITE, size=4.4, lw=1.05, zorder=8)
    ps.draw_point(ax_b, f1_5, color=ps.RED, facecolor=ps.RED, size=5.2, zorder=9)
    ps.draw_point(ax_b, f1_6, color=ps.RED, facecolor=ps.BG_WHITE, size=4.3, lw=1.00, zorder=9)

    # Crisp simplex labels at 8.8--9.4 pt with zero crowding
    ps.label_text(ax_b, V_u.real - 0.02, V_u.imag - 0.05, r"$u$: $(1,0,0)$", fontsize=8.8, ha="left", va="top")
    ps.label_text(ax_b, V_v.real + 0.04, V_v.imag - 0.05, r"$v$: $(0,1,0)$" + "\n" + r"($4v$ at $a\!=\!2$)", color=ps.AMBER, fontsize=8.6, ha="right", va="top")
    ps.label_text(ax_b, V_w.real, V_w.imag + 0.06, r"$w$: $(0,0,1)$", fontsize=9.0)

    ps.label_text(ax_b, q_I.real - 0.04, q_I.imag + 0.05, r"$(\frac{1}{2},0,\frac{1}{2})$", color=ps.GREEN, fontsize=8.8, ha="right")
    ps.label_text(ax_b, q_II.real + 0.04, q_II.imag + 0.03, r"$(0,\frac{1}{3},\frac{2}{3})$", color=ps.GREEN, fontsize=8.8, ha="left")
    ps.label_text(ax_b, 0.44, 0.56, r"$\mathrm{conv}(C)$", color=ps.GREEN, fontsize=9.2)
    ps.label_text(ax_b, 0.04, 0.77, r"$(-1,-2,1)\!\cdot\!p = 0$", color=ps.GREEN, fontsize=8.8, ha="left")

    ps.label_text(ax_b, 0.35, 0.19, r"$f_1\!=\!(\frac{2}{5},\frac{1}{5},\frac{2}{5})$" + "\n" + r"($n\!=\!5$)", color=ps.RED, fontsize=8.7, ha="center")
    ps.label_text(ax_b, f1_6.real + 0.06, f1_6.imag + 0.04, r"$f_1$ ($n\!=\!6$)", color=ps.RED, fontsize=8.7, ha="left")
    ps.label_text(ax_b, 0.65, 0.055, r"$(-1,-2,1)\!\cdot\!f_1 < 0$", color=ps.CHARCOAL, fontsize=8.8)

    pdf_out = out_dir / "fig_ch5_angle_supply_demand.pdf"
    png_out = (preview_dir / "F16_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F16 -> {pdf_out}")


# ---------------------------------------------------------------------------
# F17: 2 x 2 Dual-Model Showcase of P_2 (Non-Periodic vs. Cocompact Periodic)
# ---------------------------------------------------------------------------
def make_f17_p2_dual_showcase(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 7.48))

    ax_a = fig.add_axes([0.025, 0.732, 0.950, 0.222])
    ax_b = fig.add_axes([0.025, 0.422, 0.950, 0.228])
    ax_c = fig.add_axes([0.020, 0.078, 0.460, 0.305])
    ax_d = fig.add_axes([0.520, 0.078, 0.460, 0.305])
    for ax_p in (ax_b, ax_c, ax_d):
        ax_p.patch.set_alpha(0.0)

    fig.text(0.020, 0.964, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.664, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.376, "(c)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.520, 0.376, "(d)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    leg_handles = [
        Line2D([0], [0], color=ps.BLUE, lw=ps.LW_EMPH + 0.25, label=r"Mother pentagon $P_2$"),
        Line2D([0], [0], color=ps.RED, lw=1.35, label=r"Connected $M = 8$ genus-$2$ domain"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=4.8, markerfacecolor=ps.RED, markeredgecolor=ps.RED, label=r"$4v = 2\pi$ cross center"),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        ncol=3,
        fontsize=8.9,
        handlelength=1.9,
        columnspacing=1.3,
    )
    ps.style_legend(leg)

    ax_a.text(
        0.5,
        1.02,
        r"Hierarchical non-periodic $\{g_{l,m}(P_2)\}$",
        transform=ax_a.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=ps.BOUNDARY_INK,
    )
    ax_b.text(
        0.5,
        1.02,
        r"Cocompact $(2,2,2,4)$ periodic $\{\psi(P_2)\}$",
        transform=ax_b.transAxes,
        ha="center",
        va="bottom",
        fontsize=9.8,
        fontweight="bold",
        color=ps.BOUNDARY_INK,
    )

    n_val, a_val, k_val = 5, 2.0, 2

    # ---------------- Panel (a): Hierarchical tiling of P_2 in H ----------------
    xlim_ha = (-8.55, 9.65)
    ylim_ha = (0.0, 6.45)
    ps.setup_geometric_axes(ax_a, xlim_ha, ylim_ha)

    for l_val in range(-3, 2):
        sc = float(k_val) ** l_val
        w_tile = sc * k_val * a_val  # 4 * 2^l
        m_lo = int(round(-8.0 / w_tile))
        m_hi = int(round(8.0 / w_tile)) - 1
        f_col = ps.LAYER_FILLS[l_val % 4]
        pts_cnt = 44 if l_val >= -1 else (22 if l_val == -2 else 14)
        lw_l = 0.62 if l_val >= 0 else (0.46 if l_val == -1 else (0.34 if l_val == -2 else 0.25))
        for m_val in range(m_lo, m_hi + 1):
            verts_lm = pa_vertices_uhp(n_val, a_val, scale=sc, shift_x=m_val * k_val * a_val)
            poly_lm = ps.polygon_boundary_uhp(verts_lm, pts_per_edge=pts_cnt)
            ps.assert_complete_in_viewport(poly_lm, xlim_ha, ylim_ha, margin_x=0.20, margin_y_top=0.20, name=f"F17a ({l_val},{m_val})")
            ps.fill_complex_region(ax_a, poly_lm, facecolor=f_col, zorder=2)
            ax_a.plot(poly_lm.real, poly_lm.imag, color=ps.CHARCOAL, lw=lw_l, zorder=3)

    P2_uhp = pa_vertices_uhp(n_val, a_val)
    p2_poly_h = ps.polygon_boundary_uhp(P2_uhp, pts_per_edge=60)
    ax_a.plot(p2_poly_h.real, p2_poly_h.imag, color=ps.BLUE, lw=ps.LW_EMPH + 0.25, zorder=7)
    ps.draw_uhp_boundary(
        ax_a,
        xlim_ha,
        ticks=[(-8.0, r"$-8$"), (-4.0, r"$-4$"), (0.0, r"$0$"), (4.0, r"$4$"), (8.0, r"$8$")],
        label_pos=(9.58, 0.16),
    )
    ps.label_text(ax_a, 2.0, 1.85, r"$P_2$", color=ps.BLUE, fontsize=9.4)
    ps.label_text(ax_a, -7.4, 5.75, r"$\mathbb{H}$", color=ps.BOUNDARY_INK)

    # ---------------- Panel (c): Hierarchical tiling of P_2 in D (funneling to zeta = 1) ----------------
    ps.setup_geometric_axes(ax_c, (-1.12, 1.18), (-1.12, 1.12))
    for l_val in range(-7, 7):
        sc = float(k_val) ** l_val
        w_tile = sc * k_val * a_val
        x_cut = max(16.0, 200.0 * max(1.0, sc))
        m_max = min(400, int(math.ceil(x_cut / w_tile)))
        f_col = ps.LAYER_FILLS[l_val % 4]
        for m_val in range(-m_max, m_max):
            verts_lm = pa_vertices_uhp(n_val, a_val, scale=sc, shift_x=m_val * k_val * a_val)
            verts_d = [complex(ps.cayley(v)) for v in verts_lm]
            xs_d = [w.real for w in verts_d]
            ys_d = [w.imag for w in verts_d]
            span = max(max(xs_d) - min(xs_d), max(ys_d) - min(ys_d))
            if span < 0.0065:
                continue
            pts_cnt = 34 if span > 0.18 else (16 if span > 0.04 else 8)
            poly_d = pa_boundary_disk(verts_lm, pts_per_edge=pts_cnt)
            lw_d = ps.adaptive_lw(span * 110.0, base_lw=0.56, min_lw=0.16, ref_span_pt=24.0)
            ps.fill_complex_region(ax_c, poly_d, facecolor=f_col, zorder=2)
            ax_c.plot(poly_d.real, poly_d.imag, color=ps.CHARCOAL, lw=lw_d, zorder=3)

    p2_poly_d = pa_boundary_disk(P2_uhp, pts_per_edge=48)
    ax_c.plot(p2_poly_d.real, p2_poly_d.imag, color=ps.BLUE, lw=ps.LW_EMPH + 0.20, zorder=7)
    ps.draw_disk_boundary(ax_c, label_angle_deg=46.0)
    ps.draw_point(ax_c, complex(1.0, 0.0), color=ps.RED, facecolor=ps.BG_WHITE, size=3.5, lw=0.95, zorder=9)
    ps.label_text(ax_c, 1.06, 0.0, r"$\zeta\!=\!1$", color=ps.RED, fontsize=9.0, ha="left")
    ps.label_text(ax_c, -0.94, 0.94, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_c, 0.0, -1.09, r"Each fixed band funnels to $\zeta = 1$", fontsize=8.8, va="top", clip_on=False)

    # ---------------- Build SU(1,1) group Gamma_0 in disk chart Phi(z - 2) centered at A_2 ----------------
    def phi_a2(z: complex) -> complex:
        return (z - (2.0 + 1j)) / (z - (2.0 - 1j))

    def phi_a2_inv(w: complex) -> complex:
        return ((2.0 - 1j) * w - (2.0 + 1j)) / (w - 1.0)

    def su11_half_turn(w_mid: complex) -> np.ndarray:
        r2 = abs(w_mid) ** 2
        inv = 1.0 / (1.0 - r2)
        B = np.array([[1.0, w_mid], [w_mid.conjugate(), 1.0]], dtype=complex) * math.sqrt(inv)
        B_inv = np.array([[1.0, -w_mid], [-w_mid.conjugate(), 1.0]], dtype=complex) * math.sqrt(inv)
        R_pi = np.array([[1j, 0.0], [0.0, -1j]], dtype=complex)
        return B @ R_pi @ B_inv

    def apply_mob(M: np.ndarray, w: complex) -> complex:
        return complex((M[0, 0] * w + M[0, 1]) / (M[1, 0] * w + M[1, 1]))

    def mult_d4(x: int, y: int) -> int:
        sx, rx = divmod(x, 4)
        sy, ry = divmod(y, 4)
        if sy == 0:
            return sx * 4 + ((rx + ry) % 4)
        return (sx ^ 1) * 4 + ((-rx + ry) % 4)

    P2_d0 = [phi_a2(z) for z in P2_uhp]
    M_psi1 = su11_half_turn(phi_a2(uhp_midpoint(P2_uhp[2], P2_uhp[3])))
    M_psi2 = su11_half_turn(phi_a2(uhp_midpoint(P2_uhp[3], P2_uhp[4])))
    M_psi3 = su11_half_turn(phi_a2(uhp_midpoint(P2_uhp[4], P2_uhp[0])))
    M_psi4 = np.array([[cmath.exp(0.25j * math.pi), 0.0], [0.0, cmath.exp(-0.25j * math.pi)]], dtype=complex)
    M_psi4_inv = np.array([[cmath.exp(-0.25j * math.pi), 0.0], [0.0, cmath.exp(0.25j * math.pi)]], dtype=complex)

    # Generators paired with their D_4 image (x1=2, x2=4, x3=5, x4=1, x4^-1=3)
    gen_steps = [
        (M_psi4, 1),
        (M_psi4_inv, 3),
        (M_psi1, 2),
        (M_psi2, 4),
        (M_psi3, 5),
    ]

    # Exact 8-tile two-cross fundamental domain D_8 = {psi_4^j(P2), psi_3 * psi_4^j(P2) : j=0..3}
    # Glued across the left vertical side A_5 A_1 (psi_3: z -> -2/z in H), so all 8 tiles are
    # bounded and 100% visible in BOTH H (panel b) and D (panel d)!
    d8_centers: list[complex] = []
    M_cur = np.eye(2, dtype=complex)
    for _ in range(4):
        c0 = sum(apply_mob(M_cur, w) for w in P2_d0) / 5.0
        c1 = sum(apply_mob(M_psi3 @ M_cur, w) for w in P2_d0) / 5.0
        d8_centers.extend([c0, c1])
        M_cur = M_psi4 @ M_cur

    # BFS in Gamma_0 to populate periodic tessellation in D (and filter complete tiles for H)
    base_bary_d = sum(P2_d0) / 5.0
    visited_barys: list[complex] = [base_bary_d]
    # Store (mat, d4_elem, ring_depth)
    bfs_tiles: list[tuple[np.ndarray, int, int]] = [(np.eye(2, dtype=complex), 0, 0)]
    frontier_bfs: list[tuple[np.ndarray, int]] = [(np.eye(2, dtype=complex), 0)]

    for depth in range(1, 9):
        next_front: list[tuple[np.ndarray, int]] = []
        for mat_g, d4_g in frontier_bfs:
            for step_M, step_d4 in gen_steps:
                # Left-multiply? Wait: if we apply side-pairing of an already placed tile mat_g(P2),
                # the neighbor across mat_g(edge_i) is (mat_g @ step_M)(P2)!
                cand_M = mat_g @ step_M
                cand_d4 = mult_d4(d4_g, step_d4)
                b_pt = sum(apply_mob(cand_M, w) for w in P2_d0) / 5.0
                if abs(b_pt) > 0.992:
                    continue
                if any(abs(b_pt - prev_b) < 1e-4 for prev_b in visited_barys):
                    continue
                visited_barys.append(b_pt)
                bfs_tiles.append((cand_M, cand_d4, depth))
                next_front.append((cand_M, cand_d4))
        frontier_bfs = next_front

    # ---------------- Panel (b): Periodic tiling of P_2 in H (complete unclipped tiles) ----------------
    xlim_hb = (-5.25, 8.85)
    ylim_hb = (0.0, 5.25)
    ps.setup_geometric_axes(ax_b, xlim_hb, ylim_hb)

    d8_polys_h: list[list[complex]] = []
    uhp_drawn = 0
    for mat_g, d4_g, _ in bfs_tiles:
        verts_d = [apply_mob(mat_g, w) for w in P2_d0]
        if any(abs(w - 1.0) < 0.05 for w in verts_d):
            continue
        verts_h = [phi_a2_inv(w) for w in verts_d]
        poly_h = ps.polygon_boundary_uhp(verts_h, pts_per_edge=36)
        xmin, xmax = float(np.min(poly_h.real)), float(np.max(poly_h.real))
        ymin, ymax = float(np.min(poly_h.imag)), float(np.max(poly_h.imag))
        if xmin < xlim_hb[0] + 0.16 or xmax > xlim_hb[1] - 0.16 or ymin < 0.025 or ymax > ylim_hb[1] - 0.16:
            continue
        ps.assert_complete_in_viewport(poly_h, xlim_hb, ylim_hb, margin_x=0.14, margin_y_top=0.14, name="F17b tile")

        b_pt = sum(verts_d) / 5.0
        in_central_cross = abs(verts_d[1]) < 1e-6  # shares A_2 = 2+i!
        in_d8 = any(abs(b_pt - dc) < 1e-4 for dc in d8_centers)
        if in_central_cross:
            f_col = ps.FILL_BLUE if (d4_g % 2 == 0) else ps.FILL_APRICOT
            lw_h = 0.72
            d8_polys_h.append(verts_h)
        elif in_d8:
            f_col = ps.FILL_GREEN if (d4_g % 2 == 0) else ps.FILL_PURPLE
            lw_h = 0.65
            d8_polys_h.append(verts_h)
        else:
            f_col = ps.FILL_LIGHT_GRAY
            lw_h = 0.45
        ps.fill_complex_region(ax_b, poly_h, facecolor=f_col, zorder=2)
        ax_b.plot(poly_h.real, poly_h.imag, color=ps.CHARCOAL, lw=lw_h, zorder=3)
        uhp_drawn += 1

    assert len(d8_polys_h) == 8, f"Expected all 8 D_8 tiles visible in H, got {len(d8_polys_h)}"
    # Outline the connected M = 8-tile domain D_8 in H in crimson as well!
    d8_edges_h = [(vh[ie], vh[(ie + 1) % 5]) for vh in d8_polys_h for ie in range(5)]
    for idx_e, (p_e, q_e) in enumerate(d8_edges_h):
        if not any(
            idx_e != idx_f and ((abs(p_e - q_f) < 1e-4 and abs(q_e - p_f) < 1e-4) or (abs(p_e - p_f) < 1e-4 and abs(q_e - q_f) < 1e-4))
            for idx_f, (p_f, q_f) in enumerate(d8_edges_h)
        ):
            seg_oh = ps.uhp_geodesic_segment(p_e, q_e, n_pts=40)
            ax_b.plot(seg_oh.real, seg_oh.imag, color=ps.RED, lw=1.15, zorder=6)

    # Highlight mother P_2 and both 4v = 2*pi cross centers (2+i and -0.8+0.4i)
    ax_b.plot(p2_poly_h.real, p2_poly_h.imag, color=ps.BLUE, lw=ps.LW_EMPH + 0.25, zorder=7)
    ps.draw_point(ax_b, complex(2.0, 1.0), color=ps.RED, size=3.2, zorder=9)
    ps.draw_point(ax_b, complex(-0.8, 0.4), color=ps.RED, size=2.7, zorder=9)
    ps.draw_uhp_boundary(
        ax_b,
        xlim_hb,
        ticks=[(-4.0, r"$-4$"), (0.0, r"$0$"), (2.0, r"$2$"), (4.0, r"$4$"), (8.0, r"$8$")],
        label_pos=(8.78, 0.14),
    )
    ps.label_text(ax_b, 1.55, 2.02, r"$P_2$", color=ps.BLUE, fontsize=9.4)
    ax_b.add_artist(
        FancyArrowPatch(
            (4.75, 4.15),
            (2.14, 1.14),
            connectionstyle="arc3,rad=0.18",
            arrowstyle="->,head_length=3.8,head_width=2.3",
            lw=0.85,
            color=ps.RED,
            zorder=9,
        )
    )
    ps.label_text(ax_b, 4.85, 4.28, r"$4v\!=\!2\pi$ at $A_2$", color=ps.RED, fontsize=8.8, ha="left")
    ps.label_text(ax_b, -4.35, 4.65, r"$\mathbb{H}$", color=ps.BOUNDARY_INK)

    # ---------------- Panel (d): Isotropic C_4 periodic tiling in D + M = 8 genus-2 patch ----------------
    ps.setup_geometric_axes(ax_d, (-1.12, 1.18), (-1.12, 1.12))

    d8_polys_d: list[list[complex]] = []
    disk_periodic_count = 0
    for mat_g, d4_g, _ in bfs_tiles:
        verts_d = [apply_mob(mat_g, w) for w in P2_d0]
        xs_d = [w.real for w in verts_d]
        ys_d = [w.imag for w in verts_d]
        span = max(max(xs_d) - min(xs_d), max(ys_d) - min(ys_d))
        if span < 0.0065:
            continue
        pts_cnt = 34 if span > 0.18 else (16 if span > 0.04 else 8)
        poly_d = disk_polygon_from_disk_verts(verts_d, pts_per_edge=pts_cnt)

        b_pt = sum(verts_d) / 5.0
        in_central_cross = abs(verts_d[1]) < 1e-6
        in_d8 = any(abs(b_pt - dc) < 1e-4 for dc in d8_centers)
        if in_central_cross:
            f_col = ps.FILL_BLUE if (d4_g % 2 == 0) else ps.FILL_APRICOT
            d8_polys_d.append(verts_d)
        elif in_d8:
            f_col = ps.FILL_GREEN if (d4_g % 2 == 0) else ps.FILL_PURPLE
            d8_polys_d.append(verts_d)
        else:
            f_col = ps.LAYER_FILLS[d4_g % 4] if span > 0.10 else ps.FILL_LIGHT_GRAY

        lw_d = ps.adaptive_lw(span * 110.0, base_lw=0.55, min_lw=0.16, ref_span_pt=24.0)
        ps.fill_complex_region(ax_d, poly_d, facecolor=f_col, zorder=2)
        ax_d.plot(poly_d.real, poly_d.imag, color=ps.CHARCOAL, lw=lw_d, zorder=3)
        disk_periodic_count += 1

    # Outline the outer boundary of the connected M = 8-tile genus-2 fundamental domain in bold crimson!
    assert len(d8_polys_d) == 8, f"Expected 8 D_8 tiles, found {len(d8_polys_d)}"
    d8_edges: list[tuple[complex, complex]] = []
    for v_d8 in d8_polys_d:
        for i_e in range(5):
            d8_edges.append((v_d8[i_e], v_d8[(i_e + 1) % 5]))
    outer_edge_cnt = 0
    for idx_e, (p_e, q_e) in enumerate(d8_edges):
        is_internal = False
        for idx_f, (p_f, q_f) in enumerate(d8_edges):
            if idx_e == idx_f:
                continue
            if (abs(p_e - q_f) < 1e-5 and abs(q_e - p_f) < 1e-5) or (abs(p_e - p_f) < 1e-5 and abs(q_e - q_f) < 1e-5):
                is_internal = True
                break
        if not is_internal:
            seg_out = ps.disk_geodesic_segment(p_e, q_e, n_pts=40)
            ax_d.plot(seg_out.real, seg_out.imag, color=ps.RED, lw=1.35, zorder=6)
            outer_edge_cnt += 1
    assert outer_edge_cnt == 22, f"Expected 22 outer edges (9 internal seams) on 2-cross D_8, got {outer_edge_cnt}"

    # Highlight mother tile P_2 in D
    p2_mother_d = disk_polygon_from_disk_verts(P2_d0, pts_per_edge=48)
    ax_d.plot(p2_mother_d.real, p2_mother_d.imag, color=ps.BLUE, lw=ps.LW_EMPH + 0.20, zorder=7)
    ps.draw_point(ax_d, 0j, color=ps.RED, size=3.1, zorder=9)
    ps.draw_point(ax_d, apply_mob(M_psi3, 0j), color=ps.RED, size=2.9, zorder=9)

    ps.draw_disk_boundary(ax_d, label_angle_deg=46.0)
    ps.label_text(ax_d, -0.94, 0.94, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_d, 0.26, -0.14, r"$P_2$", color=ps.BLUE, fontsize=9.2)
    ps.label_text(ax_d, 0.0, -1.09, r"Isotropic $C_4$ symmetry ($M\!=\!8$ genus-$2$ domain)", fontsize=8.8, va="top", clip_on=False)

    pdf_out = out_dir / "fig_ch5_p2_dual_showcase.pdf"
    png_out = (preview_dir / "F17_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F17 ({uhp_drawn} H tiles, {disk_periodic_count} D periodic tiles) -> {pdf_out}")


# ---------------------------------------------------------------------------
# F18: Consolidated Parameter-Axis Coverage Map Across a > 0 (n = 5)
# ---------------------------------------------------------------------------
def make_f18_parameter_map(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 3.65))
    ax = fig.add_axes([0.235, 0.16, 0.740, 0.65])

    a_max = 3.65
    ax.set_xlim(0.0, a_max)
    ax.set_ylim(0.30, 3.72)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_linewidth(0.85)
    ax.set_yticks([])

    leg_handles = [
        Line2D([0], [0], marker="o", linestyle="None", markersize=5.2, markerfacecolor=ps.RED, markeredgecolor=ps.BOUNDARY_INK, markeredgewidth=0.75, label=r"Even $a_N$ (periodic at $n = 5$)"),
        Line2D([0], [0], marker="o", linestyle="None", markersize=5.0, markerfacecolor=ps.BG_WHITE, markeredgecolor=ps.BOUNDARY_INK, markeredgewidth=1.05, label=r"Odd $a_N$ (undecided)"),
        Line2D([0], [0], marker="D", linestyle="None", markersize=4.6, markerfacecolor=ps.GREEN, markeredgecolor=ps.BG_WHITE, label=r"Rational area ruled out by Thm. 6"),
        Line2D([0], [0], marker="s", linestyle="None", markersize=4.4, markerfacecolor=ps.BLUE, markeredgecolor=ps.BG_WHITE, label=r"Equilateral $1/\sqrt{2}$ (irrational area)"),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.99),
        ncol=2,
        fontsize=8.5,
        handletextpad=0.35,
        columnspacing=1.10,
    )
    ps.style_legend(leg)

    b_5 = 2.0 * math.sinh(math.log(2.0) / 10.0)
    a_5 = 2.0 * math.tan(math.pi / 10.0)
    a_eq = 1.0 / math.sqrt(2.0)
    a_rat7 = 2.0 * math.tan(math.pi / 7.0)

    bar_h = 0.36

    # Track 1 (y = 3.05): Lemma 1 (Irrational Area) - full measure with dense countable rational hairlines
    y1 = 3.05
    ax.add_patch(Rectangle((0.0, y1 - 0.5 * bar_h), a_max, bar_h, facecolor=ps.FILL_BLUE, edgecolor=ps.BLUE, lw=0.85, zorder=2))
    rat_qs = sorted(
        {
            2.0 * math.tan(math.pi * p_num / q_den)
            for q_den in range(3, 19)
            for p_num in range(1, (q_den + 1) // 2)
            if 2.0 * math.tan(math.pi * p_num / q_den) < a_max - 0.02
        }
        | {2.0 * math.tan(math.pi / m_small) for m_small in (22, 27, 34, 44, 60, 90, 150)}
    )
    for aq in rat_qs:
        ax.plot([aq, aq], [y1 - 0.48 * bar_h, y1 + 0.48 * bar_h], color=ps.BG_WHITE, lw=0.62, zorder=3)

    ax.text(-0.08, y1, "Lemma 1\n(Irrational area)", ha="right", va="center", fontsize=9.1, fontweight="bold", color=ps.BOUNDARY_INK, clip_on=False)
    ps.label_text(
        ax,
        1.82,
        y1 + 0.35,
        r"Almost every $a > 0$, but dense rational blind spot $\delta \in \mathbb{Q}\pi$ (no $(0, c_5)$)",
        fontsize=8.6,
        color=ps.BLUE,
    )

    # Track 2 (y = 2.00): Red-blue edge imbalance on (0, b_5)
    y2 = 2.00
    ax.add_patch(
        Rectangle(
            (b_5, y2 - 0.5 * bar_h),
            a_max - b_5,
            bar_h,
            facecolor=ps.BG_WHITE,
            edgecolor=ps.MUTED_GRAY,
            lw=0.60,
            linestyle="--",
            zorder=1,
        )
    )
    ax.add_patch(Rectangle((0.0, y2 - 0.5 * bar_h), b_5, bar_h, facecolor=ps.FILL_APRICOT, edgecolor=ps.RED, lw=0.95, zorder=3))
    ax.text(-0.08, y2, "Red\u2013blue edges\n(Sec. 5.2)", ha="right", va="center", fontsize=9.1, fontweight="bold", color=ps.BOUNDARY_INK, clip_on=False)
    ps.label_text(
        ax,
        0.22,
        y2,
        r"$0 < a < 2^{1/10} - 2^{-1/10} \approx 0.1387$ (gap-free small-$a$ interval)",
        fontsize=8.6,
        color=ps.RED,
        ha="left",
    )

    # Track 3 (y = 0.95): Theorem 6 angle supply-demand across (0, inf) \ {a_N}
    y3 = 0.95
    ax.add_patch(Rectangle((0.0, y3 - 0.5 * bar_h), a_max, bar_h, facecolor=ps.FILL_GREEN, edgecolor=ps.GREEN, lw=0.90, zorder=2))
    ax.text(-0.08, y3, "Theorem 6\nsupply\u2013demand\n(Sec. 5.3\u20135.4)", ha="right", va="center", fontsize=9.1, fontweight="bold", color=ps.BOUNDARY_INK, clip_on=False)

    # Highlight explicit gap-free interval (0, a_5)
    ax.add_artist(
        FancyArrowPatch(
            (0.01, y3 + 0.30),
            (a_5 - 0.01, y3 + 0.30),
            arrowstyle="<->,head_length=3.6,head_width=2.2",
            lw=0.90,
            color=ps.GREEN,
            zorder=6,
        )
    )
    ps.label_text(ax, 0.5 * a_5, y3 + 0.48, r"$(0, a_5)$", color=ps.GREEN, fontsize=8.8)

    # Punctures at discrete candidate points a_N (N = 5..12)
    for N_val in range(5, 13):
        a_pt = 2.0 / math.tan(2.0 * math.pi / N_val)
        if a_pt > a_max:
            continue
        ax.plot([a_pt, a_pt], [y3 - 0.5 * bar_h, y3 + 0.5 * bar_h], color=ps.BG_WHITE, lw=2.3, zorder=4)
        ax.plot([a_pt, a_pt], [0.30, y3 - 0.5 * bar_h], color=ps.AUX_GRAY, lw=0.50, dashes=ps.DOTTED_AUX, zorder=1)
        if N_val % 2 == 0:
            ax.plot(
                [a_pt],
                [y3],
                marker="o",
                markersize=(5.8 if N_val == 8 else 4.8),
                markerfacecolor=ps.RED,
                markeredgecolor=ps.BOUNDARY_INK,
                markeredgewidth=0.75,
                zorder=7,
            )
        else:
            ax.plot(
                [a_pt],
                [y3],
                marker="o",
                markersize=4.8,
                markerfacecolor=ps.BG_WHITE,
                markeredgecolor=ps.BOUNDARY_INK,
                markeredgewidth=1.05,
                zorder=7,
            )
        lbl_y = y3 + 0.36 if (N_val in (6, 8, 10, 12)) else y3 - 0.38
        if N_val == 5:
            lbl_y = y3 - 0.38
        lbl_txt = r"$a_8\!=\!2$" if N_val == 8 else rf"$a_{{{N_val}}}$"
        ps.label_text(
            ax,
            a_pt,
            lbl_y,
            lbl_txt,
            fontsize=8.6,
            color=(ps.RED if N_val % 2 == 0 else ps.BOUNDARY_INK),
            zorder=8,
        )

    # Reference landmarks:
    # (1) Equilateral a_eq = 1/sqrt(2) has cos(2*delta) = 7/9 -> IRRATIONAL area (Lemma 1 & Thm. 6);
    # (2) 2*tan(pi/7) has RATIONAL area 2*pi/7 -> missed by Lemma 1, ruled out by Theorem 6.
    ax.plot([a_eq, a_eq], [0.30, y3 - 0.5 * bar_h], color=ps.BLUE, lw=0.52, dashes=ps.DASH_AUX, zorder=1)
    ax.plot([a_eq], [y3], marker="s", markersize=4.1, markerfacecolor=ps.BLUE, markeredgecolor=ps.BG_WHITE, markeredgewidth=0.5, zorder=8)
    ps.label_text(ax, a_eq - 0.01, 1.48, r"$\frac{1}{\sqrt{2}}$", fontsize=8.4, color=ps.BLUE)

    ax.plot([a_rat7, a_rat7], [0.30, y3 - 0.5 * bar_h], color=ps.GREEN, lw=0.52, dashes=ps.DASH_AUX, zorder=1)
    ax.plot([a_rat7], [y3], marker="D", markersize=4.0, markerfacecolor=ps.GREEN, markeredgecolor=ps.BG_WHITE, markeredgewidth=0.5, zorder=8)
    ps.label_text(ax, a_rat7 + 0.04, 1.48, r"$2\tan\frac{\pi}{7}$", fontsize=8.4, color=ps.GREEN)

    ax.set_xticks([0.0, round(b_5, 3), round(a_5, 3), 1.155, 2.0, 2.753, 3.464])
    tick_lbls = ax.set_xticklabels([r"$0$", r"$0.139$", r"$0.650$", r"$1.155$", r"$2.000$", r"$2.753$", r"$3.464$"], fontsize=8.7)
    tick_lbls[0].set_horizontalalignment("right")
    tick_lbls[1].set_horizontalalignment("left")
    ax.set_xlabel(r"Parameter $a > 0$ ($n = 5$)", fontsize=ps.FONT_LABEL, labelpad=4)

    pdf_out = out_dir / "fig_ch5_parameter_map.pdf"
    png_out = (preview_dir / "F18_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F18 -> {pdf_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chapter 5 vector PDF figures F14--F18.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    make_f14_area_curve(args.out_dir, args.preview_dir)
    make_f15_redblue_matching(args.out_dir, args.preview_dir)
    make_f16_angle_supply_demand(args.out_dir, args.preview_dir)
    make_f17_p2_dual_showcase(args.out_dir, args.preview_dir)
    make_f18_parameter_map(args.out_dir, args.preview_dir)
    print("\nAll Chapter 5 vector figures (F14--F18) generated successfully.")


if __name__ == "__main__":
    main()
