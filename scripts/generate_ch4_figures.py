"""Generate publication-grade vector PDF figures F7--F13 for Chapter 4.

Outputs (1:1 at xmumthesis textwidth = 6.0 in):
  - F7:  fig_ch4_pa_gallery_n.pdf
         2 x 4 dual-model gallery of P_a for n = 5, 6, 7, 8 (k = 2, 3, 4, 5) at a = 1
         in H (top row, shared 1:1 viewport) and D (bottom row, shared 1:1 viewport).
  - F8:  fig_ch4_pa_anatomy.pdf
         (a) Complete geometric anatomy of P_a (n = 5, a = 1.2) in H with unclipped
             orthogonal semicircles, interior angles (u, v, w), and side lengths (ell_1, ell_2).
         (b) Magnified 1:1 tangent-elevation diagram at A_1 = i deriving delta = arctan(a/2)
             and u = pi/2 - delta from the orthogonal radius vector (-a/2, 1).
  - F9:  fig_ch4_pa_evolution_a.pdf
         2 x 3 shape evolution of P_a (n = 5) across a = 0.2, 1.0, 2.5 in H and D.
  - F10: fig_ch4_horizontal_strip.pdf
         Formation of a single horizontal strip {S_a^m(P_a)}_{m in Z} (n = 5, a = 1)
         via S_a(z) = z + 2a in (a) H and (b) D converging to zeta = 1.
  - F11: fig_ch4_cross_layer_gluing.pdf
         (a) Cross-layer 1-to-(n-3) arc matching across C_0, C_1 for l in {-1, 0, 1} in H.
         (b) Zoomed 2*pi sector closure at Type I (4-valent) vertex A_1 = i (2u + 2w = 2*pi).
         (c) Zoomed 2*pi sector closure at Type II (3-valent) vertex A_2 = 1 + i (v + 2w = 2*pi).
  - F12: fig_ch4_global_panorama.pdf
         Global dual-model panorama of {g_{l,m}(P_a)} (n = 5, a = 1) colored by l mod 4
         in (a) H (126 complete dyadic tiles on [-4, 4]) and (b) D (~1,600 adaptive tiles).
  - F13: fig_ch4_boroczky_comparison.pdf
         Comparison of (a) Boroczky's non-convex binary horocycle tile B_a = [0, 2a] x [1, 2]
         and (b) geodesic straightening into convex P_a (n = 5, a = 1.2) via +1 top cap
         and -2 bottom caps of equal hyperbolic area a - 2*delta.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_style as ps  # noqa: E402


DEFAULT_OUT_DIR = SCRIPT_DIR.parent / "figures"


# ---------------------------------------------------------------------------
# Shared P_a geometry helpers
# ---------------------------------------------------------------------------
def pa_vertices_uhp(n: int, a: float, scale: float = 1.0, shift_x: float = 0.0) -> list[complex]:
    """Return sequential vertices [A_1, ..., A_n] of z -> scale*(z + shift_x) applied to P_a."""
    k = n - 3
    base = [complex((j - 1) * a, 1.0) for j in range(1, n - 1)]
    base.append(complex(k * a, float(k)))
    base.append(complex(0.0, float(k)))
    return [scale * (v + shift_x) for v in base]


def pa_boundary_disk(verts_uhp: list[complex], pts_per_edge: int = 48) -> np.ndarray:
    """Exact conformal boundary of Phi(P) in D sampled along orthogonal circular arcs."""
    verts_d = [complex(ps.cayley(v)) for v in verts_uhp]
    chunks = []
    n = len(verts_d)
    for idx in range(n):
        seg = ps.disk_geodesic_segment(verts_d[idx], verts_d[(idx + 1) % n], n_pts=pts_per_edge)
        chunks.append(seg[:-1] if idx < n - 1 else seg)
    return np.concatenate(chunks)


def draw_horocycle_disk(ax: plt.Axes, y0: float, *, color: str = ps.AUX_GRAY, lw: float = ps.LW_AUX) -> None:
    """Draw the image of Im(z) = y0 in D: circle |zeta - y0/(y0+1)| = 1/(y0+1) tangent at zeta = 1."""
    c_x = y0 / (y0 + 1.0)
    r_c = 1.0 / (y0 + 1.0)
    th = np.linspace(0.0, 2.0 * math.pi, 320)
    ax.plot(c_x + r_c * np.cos(th), r_c * np.sin(th), color=color, lw=lw, dashes=ps.DASH_AUX, zorder=1)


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
    # Bottom k arcs: A_1 A_2, ..., A_k A_{k+1}
    for j in range(k):
        seg = ps.uhp_geodesic_segment(verts[j], verts[j + 1], n_pts=pts_per_arc)
        ax.plot(seg.real, seg.imag, color=ps.RED, lw=lw_arc, zorder=zorder + 1)
    # Right vertical side A_{n-2} A_{n-1} and left vertical side A_n A_1
    ax.plot([verts[k].real, verts[k + 1].real], [verts[k].imag, verts[k + 1].imag], color=ps.CHARCOAL, lw=lw_vert, zorder=zorder)
    ax.plot([verts[k + 2].real, verts[0].real], [verts[k + 2].imag, verts[0].imag], color=ps.CHARCOAL, lw=lw_vert, zorder=zorder)
    # Top arc: A_{n-1} A_n
    top_seg = ps.uhp_geodesic_segment(verts[k + 1], verts[k + 2], n_pts=pts_per_arc)
    ax.plot(top_seg.real, top_seg.imag, color=ps.BLUE, lw=lw_arc, zorder=zorder + 1)


def draw_pa_colored_edges_disk(
    ax: plt.Axes,
    verts_uhp: list[complex],
    *,
    lw_arc: float = ps.LW_EMPH,
    lw_vert: float = 0.80,
    pts_per_arc: int = 64,
    zorder: int = 5,
) -> None:
    """Draw Phi(P_a) edges in D with the same semantic red/blue/charcoal palette."""
    verts_d = [complex(ps.cayley(v)) for v in verts_uhp]
    n = len(verts_d)
    k = n - 3
    for j in range(k):
        seg = ps.disk_geodesic_segment(verts_d[j], verts_d[j + 1], n_pts=pts_per_arc)
        ax.plot(seg.real, seg.imag, color=ps.RED, lw=lw_arc, zorder=zorder + 1)
    for idx_v in (k, k + 2):
        seg_v = ps.disk_geodesic_segment(verts_d[idx_v], verts_d[(idx_v + 1) % n], n_pts=pts_per_arc)
        ax.plot(seg_v.real, seg_v.imag, color=ps.CHARCOAL, lw=lw_vert, zorder=zorder)
    top_seg = ps.disk_geodesic_segment(verts_d[k + 1], verts_d[k + 2], n_pts=pts_per_arc)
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


# ---------------------------------------------------------------------------
# F7: 2 x 4 Dual-Model Gallery for n = 5, 6, 7, 8 at a = 1
# ---------------------------------------------------------------------------
def make_f7_pa_gallery_n(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 7.40))

    fig.text(0.060, 0.968, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.555, 0.968, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    leg_handles = [
        Line2D([0], [0], color=ps.BLUE, lw=ps.LW_EMPH, label="Top arc (blue)"),
        Line2D([0], [0], color=ps.RED, lw=ps.LW_EMPH, label=r"$k$ bottom arcs (red)"),
        Line2D([0], [0], color=ps.CHARCOAL, lw=1.0, label="Vertical sides"),
        Line2D([0], [0], color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DASH_AUX, label=r"Horocycles $y = 1, k$"),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.005),
        ncol=2,
        fontsize=ps.FONT_SMALL,
        handlelength=2.0,
        columnspacing=1.8,
    )
    ps.style_legend(leg)

    xlim_h = (-0.75, 6.25)
    ylim_h = (0.0, 5.88)
    xlim_d = (-1.12, 1.18)
    ylim_d = (-1.12, 1.12)

    a_val = 1.0
    for row, n_val in enumerate((5, 6, 7, 8)):
        k_val = n_val - 3
        y0_ax = 0.765 - row * 0.220
        h_ax = 0.192

        ax_h = fig.add_axes([0.155, y0_ax, 0.375, h_ax])
        ax_d = fig.add_axes([0.565, y0_ax - 0.004, 0.390, h_ax + 0.008])
        ps.setup_geometric_axes(ax_h, xlim_h, ylim_h)
        ps.setup_geometric_axes(ax_d, xlim_d, ylim_d)

        fig.text(
            0.015,
            y0_ax + 0.50 * h_ax,
            rf"$n = {n_val}$" + "\n" + rf"$(k = {k_val})$",
            ha="left",
            va="center",
            fontsize=ps.FONT_SMALL,
            fontweight="bold",
            color=ps.BOUNDARY_INK,
        )

        # Reference horocycles Im(z) = 1 and Im(z) = k in H
        ax_h.plot([0.0, k_val + 0.40], [1.0, 1.0], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)
        ax_h.plot([0.0, k_val + 0.40], [float(k_val), float(k_val)], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)

        verts = pa_vertices_uhp(n_val, a_val)
        poly_h = ps.polygon_boundary_uhp(verts, pts_per_edge=64)
        ps.assert_complete_in_viewport(poly_h, xlim_h, ylim_h, margin_x=0.12, margin_y_top=0.14, name=f"F7 H n={n_val}")
        ps.fill_complex_region(ax_h, poly_h, facecolor=ps.FILL_BLUE, zorder=2)
        draw_pa_colored_edges_uhp(ax_h, verts, lw_arc=1.25, lw_vert=0.90, zorder=4)

        for v_pt in verts:
            ps.draw_point(ax_h, v_pt, size=2.5, zorder=8)

        ps.draw_uhp_boundary(
            ax_h,
            xlim_h,
            ticks=[(0.0, r"$0$"), (float(k_val), rf"${k_val}$")],
            show_label=(row == 3),
            label_pos=(6.18, 0.16),
        )
        ps.label_text(ax_h, -0.16, 0.96, r"$A_1$", fontsize=8.8, ha="right")
        ps.label_text(ax_h, -0.16, float(k_val) + 0.10, rf"$A_{{{n_val}}}$", fontsize=8.8, ha="right")
        ps.label_text(ax_h, k_val + 0.16, float(k_val) - 0.05, rf"$y\!=\!{k_val}$", color=ps.AUX_GRAY, fontsize=8.5, ha="left")

        # Right panel in D
        draw_horocycle_disk(ax_d, 1.0)
        draw_horocycle_disk(ax_d, float(k_val))
        poly_d = pa_boundary_disk(verts, pts_per_edge=48)
        ps.fill_complex_region(ax_d, poly_d, facecolor=ps.FILL_BLUE, zorder=2)
        draw_pa_colored_edges_disk(ax_d, verts, lw_arc=1.20, lw_vert=0.85, zorder=4)
        ps.draw_disk_boundary(ax_d, show_label=(row == 3), label_angle_deg=46.0)

        for v_pt in verts:
            ps.draw_point(ax_d, complex(ps.cayley(v_pt)), size=2.4, zorder=8)
        ps.draw_point(ax_d, complex(1.0, 0.0), color=ps.AUX_GRAY, facecolor=ps.BG_WHITE, size=3.0, lw=0.80, zorder=9)
        ps.label_text(ax_d, -0.13, -0.14, r"$0$", color=ps.BOUNDARY_INK, fontsize=8.8)
        ps.label_text(ax_d, 1.06, -0.02, r"$1$", color=ps.AUX_GRAY, fontsize=8.8, ha="left")

    pdf_out = out_dir / "fig_ch4_pa_gallery_n.pdf"
    png_out = (preview_dir / "F7_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F7 -> {pdf_out}")


# ---------------------------------------------------------------------------
# F8: Geometric Anatomy of P_a (n = 5, a = 1.2) and Tangent Elevation Diagram
# ---------------------------------------------------------------------------
def make_f8_pa_anatomy(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 6.95))
    ax_a = fig.add_axes([0.025, 0.545, 0.950, 0.420])
    ax_b = fig.add_axes([0.140, 0.045, 0.720, 0.455])

    fig.text(0.020, 0.962, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.485, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    n_val, a_val = 5, 1.2
    k_val = 2
    rho_a = math.hypot(1.0, 0.5 * a_val)
    verts = pa_vertices_uhp(n_val, a_val)  # A1..A5

    # ---------------- Panel (a): Full P_{1.2} with complete orthogonal semicircles ----------------
    xlim_a = (-1.38, 3.78)
    ylim_a = (0.0, 2.74)
    ps.setup_geometric_axes(ax_a, xlim_a, ylim_a)

    # Horocycles y = 1 and y = 2
    ax_a.plot([-1.25, 3.65], [1.0, 1.0], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)
    ax_a.plot([-1.25, 3.65], [2.0, 2.0], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)

    # Complete orthogonal semicircles (100% unclipped on partial H!)
    for cx, rad, tag in ((1.2, 2.0 * rho_a, "top"), (0.6, rho_a, "bot1"), (1.8, rho_a, "bot2")):
        sc = ps.uhp_complete_geodesic(x0=cx, rho=rad, n_pts=260)
        ps.assert_complete_in_viewport(sc, xlim_a, ylim_a, margin_x=0.12, margin_y_top=0.15, name=f"F8a {tag}")
        ax_a.plot(sc.real, sc.imag, color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DASH_AUX, zorder=2)

    # Right-angle markers where top semicircle meets R
    ps.draw_right_angle(ax_a, complex(1.2 - 2.0 * rho_a, 0.0), 1.0 + 0j, 1j, size=0.12)
    ps.draw_right_angle(ax_a, complex(1.2 + 2.0 * rho_a, 0.0), -1.0 + 0j, 1j, size=0.12)

    poly_pts = ps.polygon_boundary_uhp(verts, pts_per_edge=90)
    ps.fill_complex_region(ax_a, poly_pts, facecolor=ps.FILL_LIGHT_GRAY, zorder=2)

    # Interior angle sectors: u at A1, A3; v at A2; w at A4, A5
    sector_specs = [
        (0, ps.FILL_BLUE, r"$u$", 1.75),
        (1, ps.FILL_APRICOT, r"$v$", 1.65),
        (2, ps.FILL_BLUE, r"$u$", 1.75),
        (3, ps.FILL_GREEN, r"$w$", 1.65),
        (4, ps.FILL_GREEN, r"$w$", 1.65),
    ]
    for idx_v, f_col, lbl, l_sc in sector_specs:
        p = verts[idx_v]
        u_prev = tangent_vec_uhp(p, verts[(idx_v - 1) % n_val])
        u_next = tangent_vec_uhp(p, verts[(idx_v + 1) % n_val])
        ps.draw_angle_sector(
            ax_a,
            p,
            u_prev,
            u_next,
            radius=0.22,
            fill_color=f_col,
            edge_color=ps.CHARCOAL,
            label=lbl,
            label_scale=l_sc,
            fontsize=8.6,
            zorder=4,
        )

    draw_pa_colored_edges_uhp(ax_a, verts, lw_arc=ps.LW_EMPH + 0.1, lw_vert=0.95, zorder=6)
    for v_pt in verts:
        ps.draw_point(ax_a, v_pt, size=3.0, zorder=9)

    ps.draw_uhp_boundary(
        ax_a,
        xlim_a,
        ticks=[(0.0, r"$0$"), (0.6, r"$\frac{a}{2}$"), (1.2, r"$a$"), (2.4, r"$2a$")],
        label_pos=(3.74, 0.10),
    )

    ps.label_text(ax_a, -0.14, 0.94, r"$A_1$", ha="right", fontsize=9.4)
    ps.label_text(ax_a, 1.20, 0.78, r"$A_2$", fontsize=9.4)
    ps.label_text(ax_a, 2.54, 0.94, r"$A_3$", ha="left", fontsize=9.4)
    ps.label_text(ax_a, 2.54, 2.08, r"$A_4$", ha="left", fontsize=9.4)
    ps.label_text(ax_a, -0.14, 2.08, r"$A_5$", ha="right", fontsize=9.4)

    ps.label_text(ax_a, 1.20, 2.52, r"$\ell_1(a)$ (top arc)", color=ps.BLUE, fontsize=9.2)
    ps.label_text(ax_a, 0.56, 1.32, r"$\ell_1$", color=ps.RED, fontsize=9.2)
    ps.label_text(ax_a, 1.84, 1.32, r"$\ell_1$", color=ps.RED, fontsize=9.2)
    ps.label_text(ax_a, -0.40, 1.52, r"$\ell_2\!=\!\ln 2$", color=ps.CHARCOAL, fontsize=9.0)
    ps.label_text(ax_a, 2.98, 1.52, r"$\ell_2\!=\!\ln 2$", color=ps.CHARCOAL, fontsize=9.0)

    # ---------------- Panel (b): Orthogonal-tangent derivation at A_1 = i ----------------
    xlim_b = (-0.42, 1.62)
    ylim_b = (0.0, 1.78)
    ps.setup_geometric_axes(ax_b, xlim_b, ylim_b)

    A1 = complex(0.0, 1.0)
    A2 = complex(a_val, 1.0)
    C1 = complex(0.5 * a_val, 0.0)

    # Faint arc continuation and vertical ray
    sc1_part = C1.real + rho_a * np.exp(1j * np.linspace(0.24, math.pi - 0.18, 180))
    ax_b.plot(sc1_part.real, sc1_part.imag, color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DASH_AUX, zorder=1)
    ax_b.plot([0.0, 0.0], [0.0, 1.0], color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DOTTED_AUX, zorder=1)
    ax_b.plot([0.0, 1.48], [1.0, 1.0], color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DASH_AUX, zorder=2)

    # Vertical side upward from A_1 and bottom geodesic arc A_1 A_2
    ax_b.plot([0.0, 0.0], [1.0, 1.68], color=ps.CHARCOAL, lw=1.05, zorder=5)
    ax_b.add_artist(
        FancyArrowPatch(
            (0.0, 1.58),
            (0.0, 1.73),
            arrowstyle="->,head_length=3.4,head_width=2.1",
            lw=0.95,
            color=ps.CHARCOAL,
            zorder=6,
        )
    )
    arc12 = ps.uhp_geodesic_segment(A1, A2, n_pts=90)
    ax_b.plot(arc12.real, arc12.imag, color=ps.RED, lw=ps.LW_EMPH + 0.15, zorder=6)

    # Radius from C1 = (a/2, 0) to A1 = (0, 1)
    ax_b.plot([C1.real, A1.real], [C1.imag, A1.imag], color=ps.AUX_GRAY, lw=0.80, dashes=ps.DASH_AUX, zorder=4)

    # Tangent vector arrow (1, a/2) at A_1
    tang_dir = complex(1.0, 0.5 * a_val) / rho_a
    rad_dir = (C1 - A1) / abs(C1 - A1)  # points from A_1 toward C_1: (a/2, -1)/rho_a
    ps.draw_right_angle(ax_b, A1, rad_dir, tang_dir, size=0.10, color=ps.BOUNDARY_INK, lw=0.65, zorder=7)
    ps.draw_right_angle(ax_b, 0j, 1.0 + 0j, 1j, size=0.09, color=ps.AUX_GRAY)

    t_end = A1 + 0.80 * tang_dir
    ax_b.add_artist(
        FancyArrowPatch(
            (A1.real, A1.imag),
            (t_end.real, t_end.imag),
            arrowstyle="->,head_length=4.0,head_width=2.5",
            lw=1.05,
            color=ps.BLUE,
            zorder=8,
        )
    )

    # Sectors at A_1: elevation delta (between horizontal (1,0) and tangent) & interior u (between tangent and (0,1))
    ps.draw_angle_sector(
        ax_b,
        A1,
        1.0 + 0j,
        tang_dir,
        radius=0.38,
        fill_color=ps.FILL_APRICOT,
        edge_color=ps.AMBER,
        label=None,
        zorder=3,
    )
    ps.label_text(ax_b, 0.47, 1.18, r"$\delta$", color=ps.BOUNDARY_INK, fontsize=8.6, zorder=10)
    ps.draw_angle_sector(
        ax_b,
        A1,
        tang_dir,
        1j,
        radius=0.28,
        fill_color=ps.FILL_BLUE,
        edge_color=ps.BLUE,
        label=r"$u$",
        label_scale=1.48,
        label_color=ps.BLUE,
        fontsize=8.6,
        zorder=3,
    )

    ps.draw_point(ax_b, A1, size=3.3, zorder=9)
    ps.draw_point(ax_b, A2, size=2.8, zorder=9)
    ps.draw_point(ax_b, C1, color=ps.RED, facecolor=ps.BG_WHITE, size=3.2, lw=0.85, zorder=9, clip_on=False)

    ps.draw_uhp_boundary(
        ax_b,
        xlim_b,
        ticks=[(0.0, r"$0$"), (0.6, r"$\frac{a}{2}$"), (1.2, r"$a$")],
        show_label=False,
    )

    ps.label_text(ax_b, -0.08, 1.02, r"$A_1\!=\!i$", ha="right", fontsize=9.2)
    ps.label_text(ax_b, 1.24, 0.88, r"$A_2$", ha="left", fontsize=9.2)
    ps.label_text(ax_b, 0.19, 0.50, r"$\rho_a$", color=ps.CHARCOAL, fontsize=9.4)
    ps.label_text(ax_b, -0.10, 0.50, r"$1$", color=ps.AUX_GRAY, fontsize=9.0, ha="right")
    ps.label_text(ax_b, 0.86, 1.58, r"tangent $(1, \frac{a}{2})$", color=ps.BLUE, fontsize=9.0)
    ps.label_text(ax_b, 0.98, 0.36, r"$\delta = \arctan(\frac{a}{2})$", color=ps.BOUNDARY_INK, fontsize=9.0)

    pdf_out = out_dir / "fig_ch4_pa_anatomy.pdf"
    png_out = (preview_dir / "F8_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F8 -> {pdf_out}")


# ---------------------------------------------------------------------------
# F9: 2 x 3 Shape Evolution of P_a (n = 5) Across a = 0.2, 1.0, 2.5
# ---------------------------------------------------------------------------
def make_f9_pa_evolution_a(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 7.35))

    fig.text(0.020, 0.968, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.610, 0.968, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    xlim_h = (-0.50, 5.45)
    ylim_h = (0.0, 3.50)
    xlim_d = (-1.12, 1.18)
    ylim_d = (-1.12, 1.12)

    cases = [
        (0.2, r"$a = 0.2$ (thin strip)"),
        (1.0, r"$a = 1.0$ (balanced)"),
        (2.5, r"$a = 2.5$ (wide arch)"),
    ]
    n_val = 5
    for row, (a_val, title_str) in enumerate(cases):
        y0_ax = 0.680 - row * 0.318

        ax_h = fig.add_axes([0.025, y0_ax, 0.560, 0.258])
        ax_d = fig.add_axes([0.615, y0_ax - 0.014, 0.370, 0.285])
        ps.setup_geometric_axes(ax_h, xlim_h, ylim_h)
        ps.setup_geometric_axes(ax_d, xlim_d, ylim_d)

        ax_h.text(
            0.5,
            1.04,
            title_str,
            transform=ax_h.transAxes,
            ha="center",
            va="bottom",
            fontsize=ps.FONT_SMALL,
            fontweight="bold",
            color=ps.BOUNDARY_INK,
        )

        ax_h.plot([-0.40, 5.35], [1.0, 1.0], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)
        ax_h.plot([-0.40, 5.35], [2.0, 2.0], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)

        verts = pa_vertices_uhp(n_val, a_val)
        poly_h = ps.polygon_boundary_uhp(verts, pts_per_edge=72)
        ps.assert_complete_in_viewport(poly_h, xlim_h, ylim_h, margin_x=0.12, margin_y_top=0.14, name=f"F9 H a={a_val}")
        ps.fill_complex_region(ax_h, poly_h, facecolor=ps.FILL_BLUE, zorder=2)

        # Highlight intermediate bottom angle v at A_2 when visible
        if a_val >= 0.8:
            p2 = verts[1]
            ps.draw_angle_sector(
                ax_h,
                p2,
                tangent_vec_uhp(p2, verts[0]),
                tangent_vec_uhp(p2, verts[2]),
                radius=0.30,
                fill_color=ps.FILL_APRICOT,
                edge_color=ps.CHARCOAL,
                zorder=3,
            )

        draw_pa_colored_edges_uhp(ax_h, verts, lw_arc=1.20, lw_vert=0.90, zorder=5)
        for v_pt in verts:
            ps.draw_point(ax_h, v_pt, size=2.6, zorder=8)

        ticks_h = [(0.0, r"$0$")] if a_val < 0.5 else [(0.0, r"$0$"), (2.0 * a_val, rf"${2.0 * a_val:g}$")]
        ps.draw_uhp_boundary(
            ax_h,
            xlim_h,
            ticks=ticks_h,
            show_label=(row == 2),
            label_pos=(5.40, 0.12),
        )
        if a_val < 0.5:
            tick_h = 0.045 * (ylim_h[1] - ylim_h[0]) / 2.2
            ax_h.plot([0.4, 0.4], [0.0, -tick_h], color=ps.BOUNDARY_INK, lw=0.6, zorder=5, clip_on=False)
            ax_h.text(0.46, -2.1 * tick_h, r"$0.4$", ha="left", va="top", fontsize=ps.FONT_SMALL, color=ps.CHARCOAL, clip_on=False)

        delta = math.atan(0.5 * a_val)
        v_deg = math.degrees(math.pi - 2.0 * delta)
        area_pi = 2.0 * delta / math.pi
        info_x = 3.10 if a_val < 1.5 else 2.50
        info_y = 2.75 if a_val < 1.5 else 0.48
        ps.label_text(
            ax_h,
            info_x,
            info_y,
            rf"$v \approx {v_deg:.1f}^\circ$" + "\n" + rf"$\mathrm{{Area}} \approx {area_pi:.4f}\pi$",
            fontsize=ps.FONT_SMALL,
            color=ps.CHARCOAL,
        )

        # Disk panel
        draw_horocycle_disk(ax_d, 1.0)
        draw_horocycle_disk(ax_d, 2.0)
        poly_d = pa_boundary_disk(verts, pts_per_edge=54)
        ps.fill_complex_region(ax_d, poly_d, facecolor=ps.FILL_BLUE, zorder=2)
        draw_pa_colored_edges_disk(ax_d, verts, lw_arc=1.20, lw_vert=0.90, zorder=5)
        ps.draw_disk_boundary(ax_d, show_label=(row == 2), label_angle_deg=46.0)
        for v_pt in verts:
            ps.draw_point(ax_d, complex(ps.cayley(v_pt)), size=2.5, zorder=8)
        ps.draw_point(ax_d, complex(1.0, 0.0), color=ps.AUX_GRAY, facecolor=ps.BG_WHITE, size=3.1, lw=0.80, zorder=9)
        ps.label_text(ax_d, -0.14, -0.14, r"$0$", fontsize=8.8)
        ps.label_text(ax_d, 1.06, -0.02, r"$1$", color=ps.AUX_GRAY, fontsize=8.8, ha="left")

    pdf_out = out_dir / "fig_ch4_pa_evolution_a.pdf"
    png_out = (preview_dir / "F9_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F9 -> {pdf_out}")


# ---------------------------------------------------------------------------
# F10: Formation of a Single Horizontal Strip {S_a^m(P_a)}_{m in Z}
# ---------------------------------------------------------------------------
def make_f10_horizontal_strip(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 6.80))
    ax_h = fig.add_axes([0.020, 0.640, 0.960, 0.315])
    ax_d = fig.add_axes([0.120, 0.025, 0.760, 0.560])

    fig.text(0.020, 0.962, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.565, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    n_val, a_val = 5, 1.0
    k_val = 2

    # ---------------- Panel (a): Strip in H (m = -2, -1, 0, 1) ----------------
    xlim_h = (-4.55, 4.55)
    ylim_h = (0.0, 3.10)
    ps.setup_geometric_axes(ax_h, xlim_h, ylim_h)

    ax_h.plot([-4.45, 4.45], [1.0, 1.0], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)
    ax_h.plot([-4.45, 4.45], [2.0, 2.0], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)

    for m_val in (-2, -1, 0, 1):
        verts_m = pa_vertices_uhp(n_val, a_val, scale=1.0, shift_x=m_val * k_val * a_val)
        poly_m = ps.polygon_boundary_uhp(verts_m, pts_per_edge=64)
        ps.assert_complete_in_viewport(poly_m, xlim_h, ylim_h, margin_x=0.25, margin_y_top=0.35, name=f"F10 m={m_val}")
        if m_val == 0:
            f_col = ps.FILL_BLUE
            lw_a, lw_v, z_o = ps.LW_EMPH + 0.15, 1.05, 6
        else:
            f_col = ps.FILL_APRICOT if (m_val % 2 != 0) else ps.FILL_LIGHT_GRAY
            lw_a, lw_v, z_o = 0.85, 0.70, 3
        ps.fill_complex_region(ax_h, poly_m, facecolor=f_col, zorder=2 if m_val != 0 else 4)
        draw_pa_colored_edges_uhp(ax_h, verts_m, lw_arc=lw_a, lw_vert=lw_v, zorder=z_o)

    # Action arrows S_a and S_a^{-1}
    ax_h.add_artist(
        FancyArrowPatch(
            (1.10, 2.42),
            (2.90, 2.42),
            connectionstyle="arc3,rad=-0.22",
            arrowstyle="->,head_length=4.0,head_width=2.4",
            lw=0.95,
            color=ps.AMBER,
            zorder=9,
        )
    )
    ax_h.add_artist(
        FancyArrowPatch(
            (0.90, 2.42),
            (-0.90, 2.42),
            connectionstyle="arc3,rad=0.22",
            arrowstyle="->,head_length=4.0,head_width=2.4",
            lw=0.95,
            color=ps.AMBER,
            zorder=9,
        )
    )

    ps.draw_uhp_boundary(
        ax_h,
        xlim_h,
        ticks=[(-4.0, r"$-4a$"), (-2.0, r"$-2a$"), (0.0, r"$0$"), (2.0, r"$2a$"), (4.0, r"$4a$")],
        label_pos=(4.50, 0.12),
    )

    ps.label_text(ax_h, 1.0, 1.56, r"$P_a$", color=ps.BOUNDARY_INK, fontsize=9.8)
    ps.label_text(ax_h, 3.0, 1.56, r"$S_a(P_a)$", color=ps.CHARCOAL, fontsize=9.0)
    ps.label_text(ax_h, -1.0, 1.56, r"$S_a^{-1}(P_a)$", color=ps.CHARCOAL, fontsize=9.0)
    ps.label_text(ax_h, -3.0, 1.56, r"$S_a^{-2}(P_a)$", color=ps.CHARCOAL, fontsize=8.8)
    ps.label_text(ax_h, 2.05, 2.82, r"$S_a: z \mapsto z + 2a$", color=ps.AMBER, fontsize=9.0)
    ps.label_text(ax_h, -0.05, 2.82, r"$S_a^{-1}$", color=ps.AMBER, fontsize=9.0)
    ps.label_text(ax_h, -4.32, 1.52, r"$\cdots$", fontsize=10.2)
    ps.label_text(ax_h, 4.32, 1.52, r"$\cdots$", fontsize=10.2)

    # ---------------- Panel (b): Conformal Horocycle Strip in D ----------------
    ps.setup_geometric_axes(ax_d, (-1.12, 1.20), (-1.12, 1.12))
    draw_horocycle_disk(ax_d, 1.0)
    draw_horocycle_disk(ax_d, 2.0)

    for m_val in range(-14, 15):
        verts_m = pa_vertices_uhp(n_val, a_val, scale=1.0, shift_x=m_val * k_val * a_val)
        poly_d = pa_boundary_disk(verts_m, pts_per_edge=36 if abs(m_val) <= 3 else 18)
        span_pt = max(np.ptp(poly_d.real), np.ptp(poly_d.imag)) * 120.0
        if m_val == 0:
            ps.fill_complex_region(ax_d, poly_d, facecolor=ps.FILL_BLUE, zorder=4)
            draw_pa_colored_edges_disk(ax_d, verts_m, lw_arc=1.15, lw_vert=0.90, zorder=6)
        else:
            f_col = ps.FILL_APRICOT if (m_val % 2 != 0) else ps.FILL_LIGHT_GRAY
            lw_s = ps.adaptive_lw(span_pt, base_lw=0.65, min_lw=0.18, ref_span_pt=24.0)
            ps.fill_complex_region(ax_d, poly_d, facecolor=f_col, zorder=2)
            ax_d.plot(poly_d.real, poly_d.imag, color=ps.CHARCOAL, lw=lw_s, zorder=3)

    # Parabolic flow arrows toward zeta = 1 along upper and lower branches
    ax_d.add_artist(
        FancyArrowPatch(
            (0.18, -0.78),
            (0.76, -0.56),
            connectionstyle="arc3,rad=0.24",
            arrowstyle="->,head_length=3.8,head_width=2.3",
            lw=0.85,
            color=ps.AMBER,
            zorder=8,
        )
    )
    ax_d.add_artist(
        FancyArrowPatch(
            (0.18, 0.78),
            (0.76, 0.56),
            connectionstyle="arc3,rad=-0.24",
            arrowstyle="->,head_length=3.8,head_width=2.3",
            lw=0.85,
            color=ps.AMBER,
            zorder=8,
        )
    )

    ps.draw_disk_boundary(ax_d, label_angle_deg=134.0)
    ps.draw_point(ax_d, 0j, size=2.6, zorder=8)
    ps.draw_point(ax_d, complex(1.0, 0.0), color=ps.RED, facecolor=ps.BG_WHITE, size=3.4, lw=0.90, zorder=9)
    ps.label_text(ax_d, -0.22, -0.22, r"$\Phi(P_a)$", color=ps.BOUNDARY_INK, fontsize=9.2)
    ps.label_text(ax_d, 1.06, 0.0, r"$\zeta\!=\!1$", color=ps.RED, fontsize=9.2, ha="left")
    ps.label_text(ax_d, 0.42, -0.88, r"$S_a^m \to$", color=ps.AMBER, fontsize=9.0)
    ps.label_text(ax_d, 0.42, 0.88, r"$S_a^{-m} \to$", color=ps.AMBER, fontsize=9.0)

    pdf_out = out_dir / "fig_ch4_horizontal_strip.pdf"
    png_out = (preview_dir / "F10_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F10 -> {pdf_out}")


# ---------------------------------------------------------------------------
# F11: Cross-Layer 1-to-(n-3) Gluing Across C_l & Type I / II Vertex Closures
# ---------------------------------------------------------------------------
def make_f11_cross_layer_gluing(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 7.05))
    ax_a = fig.add_axes([0.035, 0.440, 0.930, 0.515])
    ax_b = fig.add_axes([0.025, 0.035, 0.455, 0.335])
    ax_c = fig.add_axes([0.520, 0.035, 0.455, 0.335])

    fig.text(0.020, 0.962, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.390, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.515, 0.390, "(c)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    n_val, a_val = 5, 1.0
    k_val = 2

    # ---------------- Panel (a): Levels l in {-1, 0, 1} in H ----------------
    xlim_a = (-2.45, 4.85)
    ylim_a = (0.0, 4.80)
    ps.setup_geometric_axes(ax_a, xlim_a, ylim_a)

    for y_h in (0.5, 1.0, 2.0, 4.0):
        ax_a.plot([-2.25, 4.30], [y_h, y_h], color=ps.AUX_GRAY, lw=0.42, dashes=ps.DASH_AUX, zorder=1)

    tile_specs = [
        # (l, m, fill_color, emphasize)
        (-1, -2, ps.FILL_APRICOT, False),
        (-1, -1, ps.FILL_APRICOT, False),
        (-1, 0, ps.FILL_APRICOT, False),
        (-1, 1, ps.FILL_APRICOT, False),
        (-1, 2, ps.FILL_APRICOT, False),
        (-1, 3, ps.FILL_APRICOT, False),
        (0, -1, ps.FILL_LIGHT_GRAY, False),
        (0, 0, ps.FILL_BLUE, True),
        (0, 1, ps.FILL_BLUE, False),
        (1, 0, ps.FILL_GREEN, False),
    ]
    for l_idx, m_idx, f_col, is_mother in tile_specs:
        sc = float(k_val) ** l_idx
        verts_lm = pa_vertices_uhp(n_val, a_val, scale=sc, shift_x=m_idx * k_val * a_val)
        poly_lm = ps.polygon_boundary_uhp(verts_lm, pts_per_edge=54)
        ps.assert_complete_in_viewport(poly_lm, xlim_a, ylim_a, margin_x=0.18, margin_y_top=0.18, name=f"F11 ({l_idx},{m_idx})")
        ps.fill_complex_region(ax_a, poly_lm, facecolor=f_col, zorder=2)
        ax_a.plot(
            poly_lm.real,
            poly_lm.imag,
            color=ps.BLUE if is_mother else ps.CHARCOAL,
            lw=ps.LW_EMPH if is_mother else 0.65,
            zorder=4 if is_mother else 3,
        )

    # Emphasize scalloped separator curves C_0 (between l=-1 and l=0) and C_1 (between l=0 and l=1)
    for r_idx in range(-2, 4):
        arc_c0 = ps.uhp_geodesic_segment(complex(r_idx * 1.0, 1.0), complex((r_idx + 1) * 1.0, 1.0), n_pts=48)
        ax_a.plot(arc_c0.real, arc_c0.imag, color=ps.RED, lw=1.25, zorder=7)
    for r_idx in range(0, 2):
        arc_c1 = ps.uhp_geodesic_segment(complex(r_idx * 2.0, 2.0), complex((r_idx + 1) * 2.0, 2.0), n_pts=56)
        ax_a.plot(arc_c1.real, arc_c1.imag, color=ps.RED, lw=1.30, zorder=7)

    # Upward dilation arrow T: z -> 2z
    ax_a.add_artist(
        FancyArrowPatch(
            (-0.45, 1.45),
            (-0.45, 2.95),
            connectionstyle="arc3,rad=0.18",
            arrowstyle="->,head_length=4.0,head_width=2.4",
            lw=0.95,
            color=ps.BLUE,
            zorder=8,
        )
    )

    # Zoom indicator boxes around A_1 = i (Type I) and A_2 = 1 + i (Type II)
    for cx_z, cy_z in ((0.0, 1.0), (1.0, 1.0)):
        ax_a.add_patch(
            Rectangle(
                (cx_z - 0.28, cy_z - 0.24),
                0.56,
                0.48,
                fill=False,
                edgecolor=ps.BOUNDARY_INK,
                lw=0.60,
                linestyle="--",
                zorder=8,
            )
        )
    ps.draw_point(ax_a, 1j, size=3.0, zorder=9)
    ps.draw_point(ax_a, 1.0 + 1j, size=3.0, zorder=9)

    ps.draw_uhp_boundary(
        ax_a,
        xlim_a,
        ticks=[(-2.0, r"$-2$"), (0.0, r"$0$"), (2.0, r"$2$"), (4.0, r"$4$")],
        label_pos=(4.80, 0.12),
    )

    ps.label_text(ax_a, 2.0, 3.25, r"$T(P_a)$ ($l\!=\!1$: $1$ tile)", color=ps.BOUNDARY_INK, fontsize=9.2)
    ps.label_text(ax_a, 0.95, 1.62, r"$P_a$", color=ps.BLUE, fontsize=9.5)
    ps.label_text(ax_a, 3.00, 1.62, r"$S_a(P_a)$", color=ps.CHARCOAL, fontsize=9.0)
    ps.label_text(ax_a, -1.00, 1.62, r"$S_a^{-1}(P_a)$", color=ps.CHARCOAL, fontsize=9.0)
    ps.label_text(ax_a, -0.92, 2.48, r"$T: z \mapsto 2z$", color=ps.BLUE, fontsize=9.0)
    ps.label_text(ax_a, -1.85, 1.24, r"$\mathcal{C}_0$", color=ps.RED, fontsize=9.4)
    ps.label_text(ax_a, 3.72, 2.38, r"$\mathcal{C}_1$", color=ps.RED, fontsize=9.4)
    ps.label_text(ax_a, 2.00, 0.24, r"$l\!=\!-1$ ($4$ child tiles under $[0,4]$)", color=ps.CHARCOAL, fontsize=8.8)

    # Helper to render zoomed vertex neighborhood
    def render_vertex_zoom(
        ax_z: plt.Axes,
        center: complex,
        incidents: list[tuple[int, int, int, str, str]],
        title_tag: str,
    ) -> None:
        dx_z, dy_z = 0.44, 0.27
        ax_z.set_xlim(center.real - dx_z, center.real + dx_z)
        ax_z.set_ylim(center.imag - dy_z, center.imag + dy_z)
        ax_z.set_aspect("equal", adjustable="box")
        ax_z.set_xticks([])
        ax_z.set_yticks([])
        for sp in ax_z.spines.values():
            sp.set_edgecolor(ps.AUX_GRAY)
            sp.set_linewidth(0.55)

        # Draw surrounding tile fills & edges
        for l_i, m_i, _, tile_fc, _ in incidents:
            sc = float(k_val) ** l_i
            v_lm = pa_vertices_uhp(n_val, a_val, scale=sc, shift_x=m_i * k_val * a_val)
            p_lm = ps.polygon_boundary_uhp(v_lm, pts_per_edge=64)
            ps.fill_complex_region(ax_z, p_lm, facecolor=tile_fc, zorder=1)
            ax_z.plot(p_lm.real, p_lm.imag, color=ps.CHARCOAL, lw=0.80, zorder=4)

        # Highlight C_0 arcs in red
        for r_idx in (-1, 0, 1):
            seg_c0 = ps.uhp_geodesic_segment(complex(float(r_idx), 1.0), complex(float(r_idx + 1), 1.0), n_pts=60)
            ax_z.plot(seg_c0.real, seg_c0.imag, color=ps.RED, lw=1.25, zorder=5)

        # Draw distinct flat-filled angle sectors around center
        for l_i, m_i, v_idx, _, ang_lbl in incidents:
            sc = float(k_val) ** l_i
            v_lm = pa_vertices_uhp(n_val, a_val, scale=sc, shift_x=m_i * k_val * a_val)
            p_here = v_lm[v_idx]
            u_p = tangent_vec_uhp(p_here, v_lm[(v_idx - 1) % n_val])
            u_n = tangent_vec_uhp(p_here, v_lm[(v_idx + 1) % n_val])
            sec_col = ps.FILL_BLUE if ang_lbl == r"$u$" else (ps.FILL_APRICOT if ang_lbl == r"$v$" else ps.FILL_GREEN)
            ps.draw_angle_sector(
                ax_z,
                p_here,
                u_p,
                u_n,
                radius=0.115,
                fill_color=sec_col,
                edge_color=ps.CHARCOAL,
                lw=0.55,
                label=ang_lbl,
                label_scale=1.55,
                fontsize=9.2,
                zorder=6,
            )

        ps.draw_point(ax_z, center, size=3.2, zorder=9)
        ax_z.text(
            0.5,
            1.04,
            title_tag,
            transform=ax_z.transAxes,
            ha="center",
            va="bottom",
            fontsize=8.9,
            fontweight="bold",
            color=ps.BOUNDARY_INK,
        )

    render_vertex_zoom(
        ax_b,
        1j,
        [
            (0, 0, 0, ps.FILL_LIGHT_GRAY, r"$u$"),
            (0, -1, 2, ps.FILL_LIGHT_GRAY, r"$u$"),
            (-1, -1, 3, ps.FILL_LIGHT_GRAY, r"$w$"),
            (-1, 0, 4, ps.FILL_LIGHT_GRAY, r"$w$"),
        ],
        r"Type I at $A_1\!=\!i$: $2u + 2w = 2\pi$",
    )
    render_vertex_zoom(
        ax_c,
        1.0 + 1j,
        [
            (0, 0, 1, ps.FILL_LIGHT_GRAY, r"$v$"),
            (-1, 0, 3, ps.FILL_LIGHT_GRAY, r"$w$"),
            (-1, 1, 4, ps.FILL_LIGHT_GRAY, r"$w$"),
        ],
        r"Type II at $A_2\!=\!1\!+\!i$: $v + 2w = 2\pi$",
    )

    pdf_out = out_dir / "fig_ch4_cross_layer_gluing.pdf"
    png_out = (preview_dir / "F11_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F11 -> {pdf_out}")


# ---------------------------------------------------------------------------
# F12: Global Dual-Model Panorama in H and D (n = 5, a = 1)
# ---------------------------------------------------------------------------
def make_f12_global_panorama(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 7.45))
    ax_h = fig.add_axes([0.020, 0.595, 0.960, 0.375])
    ax_d = fig.add_axes([0.115, 0.062, 0.770, 0.472])
    ax_d.patch.set_alpha(0.0)

    fig.text(0.020, 0.968, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.530, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    leg_handles = [
        Patch(facecolor=ps.LAYER_FILLS[0], edgecolor=ps.CHARCOAL, lw=0.6, label=r"$l \equiv 0\ (\mathrm{mod}\ 4)$"),
        Patch(facecolor=ps.LAYER_FILLS[1], edgecolor=ps.CHARCOAL, lw=0.6, label=r"$l \equiv 1\ (\mathrm{mod}\ 4)$"),
        Patch(facecolor=ps.LAYER_FILLS[2], edgecolor=ps.CHARCOAL, lw=0.6, label=r"$l \equiv 2\ (\mathrm{mod}\ 4)$"),
        Patch(facecolor=ps.LAYER_FILLS[3], edgecolor=ps.CHARCOAL, lw=0.6, label=r"$l \equiv 3\ (\mathrm{mod}\ 4)$"),
        Line2D([0], [0], color=ps.BLUE, lw=ps.LW_EMPH + 0.2, label=r"Mother tile $P_a$"),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.004),
        ncol=5,
        fontsize=8.6,
        handlelength=1.4,
        columnspacing=0.9,
    )
    ps.style_legend(leg)

    n_val, a_val = 5, 1.0
    k_val = 2

    # ---------------- Panel (a): Complete Dyadic Block on x in [-4, 4], l in {-4, ..., 1} ----------------
    xlim_h = (-4.75, 4.95)
    ylim_h = (0.0, 5.25)
    ps.setup_geometric_axes(ax_h, xlim_h, ylim_h)

    for l_val in range(-4, 2):
        sc = float(k_val) ** l_val
        w_tile = sc * k_val * a_val
        m_lo = int(round(-4.0 / w_tile))
        m_hi = int(round(4.0 / w_tile)) - 1
        f_col = ps.LAYER_FILLS[l_val % 4]
        pts_cnt = 48 if l_val >= -1 else (24 if l_val >= -3 else 14)
        lw_l = 0.62 if l_val >= 0 else (0.48 if l_val == -1 else (0.36 if l_val == -2 else (0.28 if l_val == -3 else 0.22)))
        for m_val in range(m_lo, m_hi + 1):
            verts_lm = pa_vertices_uhp(n_val, a_val, scale=sc, shift_x=m_val * k_val * a_val)
            poly_lm = ps.polygon_boundary_uhp(verts_lm, pts_per_edge=pts_cnt)
            ps.assert_complete_in_viewport(poly_lm, xlim_h, ylim_h, margin_x=0.15, margin_y_top=0.18, name=f"F12 H ({l_val},{m_val})")
            ps.fill_complex_region(ax_h, poly_lm, facecolor=f_col, zorder=2)
            ax_h.plot(poly_lm.real, poly_lm.imag, color=ps.CHARCOAL, lw=lw_l, zorder=3)

    # Highlight mother tile P_1 = g_{0,0}(P_1)
    mother_h = ps.polygon_boundary_uhp(pa_vertices_uhp(n_val, a_val), pts_per_edge=64)
    ax_h.plot(mother_h.real, mother_h.imag, color=ps.BLUE, lw=ps.LW_EMPH + 0.25, zorder=7)

    # Mirror axis Re(z) = 0 with R_0 indicator
    ax_h.plot([0.0, 0.0], [0.0, 4.78], color=ps.RED, lw=0.70, dashes=ps.DASH_AUX, zorder=6)
    ax_h.add_artist(
        FancyArrowPatch(
            (-0.60, 4.62),
            (0.60, 4.62),
            connectionstyle="arc3,rad=-0.25",
            arrowstyle="<->,head_length=3.4,head_width=2.1",
            lw=0.75,
            color=ps.RED,
            zorder=8,
        )
    )

    ps.draw_uhp_boundary(
        ax_h,
        xlim_h,
        ticks=[(-4.0, r"$-4$"), (-2.0, r"$-2$"), (0.0, r"$0$"), (2.0, r"$2$"), (4.0, r"$4$")],
        label_pos=(4.90, 0.12),
    )
    ps.label_text(ax_h, 1.0, 1.58, r"$P_a$", color=ps.BLUE, fontsize=9.6)
    ps.label_text(ax_h, 0.0, 5.02, r"$R_0$", color=ps.RED, fontsize=9.2)
    ps.label_text(ax_h, -3.85, 4.75, r"$\mathbb{H}$", color=ps.BOUNDARY_INK)

    # ---------------- Panel (b): Adaptive Global Panorama in D ----------------
    ps.setup_geometric_axes(ax_d, (-1.12, 1.20), (-1.12, 1.12))

    disk_tile_count = 0
    for l_val in range(-7, 7):
        sc = float(k_val) ** l_val
        w_tile = sc * k_val * a_val
        # Cutoff in x where Cayley image near zeta = 1 drops below visible threshold
        x_cut = max(12.0, 180.0 * max(1.0, sc))
        m_max = min(450, int(math.ceil(x_cut / w_tile)))
        f_col = ps.LAYER_FILLS[l_val % 4]
        for m_val in range(-m_max, m_max):
            verts_lm = pa_vertices_uhp(n_val, a_val, scale=sc, shift_x=m_val * k_val * a_val)
            verts_d = [complex(ps.cayley(v)) for v in verts_lm]
            xs_d = [w.real for w in verts_d]
            ys_d = [w.imag for w in verts_d]
            span = max(max(xs_d) - min(xs_d), max(ys_d) - min(ys_d))
            if span < 0.0065:
                continue
            pts_cnt = 36 if span > 0.18 else (16 if span > 0.04 else 8)
            poly_d = pa_boundary_disk(verts_lm, pts_per_edge=pts_cnt)
            lw_d = ps.adaptive_lw(span * 115.0, base_lw=0.58, min_lw=0.16, ref_span_pt=24.0)
            ps.fill_complex_region(ax_d, poly_d, facecolor=f_col, zorder=2)
            ax_d.plot(poly_d.real, poly_d.imag, color=ps.CHARCOAL, lw=lw_d, zorder=3)
            disk_tile_count += 1

    # Highlight Phi(P_1) and real-axis mirror symmetry [-1, 1]
    mother_d = pa_boundary_disk(pa_vertices_uhp(n_val, a_val), pts_per_edge=48)
    ax_d.plot(mother_d.real, mother_d.imag, color=ps.BLUE, lw=ps.LW_EMPH + 0.20, zorder=7)
    ax_d.plot([-1.0, 1.0], [0.0, 0.0], color=ps.RED, lw=0.65, dashes=ps.DASH_AUX, zorder=6)

    ps.draw_disk_boundary(ax_d, label_angle_deg=48.0)
    ps.draw_point(ax_d, complex(-1.0, 0.0), color=ps.BOUNDARY_INK, facecolor=ps.BG_WHITE, size=2.9, lw=0.80, zorder=9)
    ps.draw_point(ax_d, 0j, color=ps.BLUE, size=2.8, zorder=9)
    ps.draw_point(ax_d, complex(1.0, 0.0), color=ps.RED, facecolor=ps.BG_WHITE, size=3.5, lw=0.95, zorder=9)

    ps.label_text(ax_d, -1.06, 0.0, r"$-1$", fontsize=8.8, ha="right")
    ps.label_text(ax_d, -0.10, 0.12, r"$0$", color=ps.BLUE, fontsize=8.8)
    ps.label_text(ax_d, 1.06, 0.0, r"$\zeta\!=\!1$", color=ps.RED, fontsize=9.2, ha="left")
    ps.label_text(ax_d, -0.94, 0.94, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)

    pdf_out = out_dir / "fig_ch4_global_panorama.pdf"
    png_out = (preview_dir / "F12_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F12 ({disk_tile_count} disk tiles) -> {pdf_out}")


# ---------------------------------------------------------------------------
# F13: Boroczky's Binary Horocycle Tile B_a vs. Convex Geodesic Pentagon P_a
# ---------------------------------------------------------------------------
def make_f13_boroczky_comparison(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 6.85))
    ax_a = fig.add_axes([0.140, 0.530, 0.720, 0.440])
    ax_b = fig.add_axes([0.140, 0.040, 0.720, 0.440])

    fig.text(0.020, 0.962, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.468, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    n_val, a_val = 5, 1.2
    verts = pa_vertices_uhp(n_val, a_val)  # A1..A5
    xlim = (-0.36, 2.76)
    ylim = (0.0, 2.64)
    ps.setup_geometric_axes(ax_a, xlim, ylim)
    ps.setup_geometric_axes(ax_b, xlim, ylim)

    # ---------------- Panel (a): Boroczky horocycle box B_a = [0, 2a] x [1, 2] ----------------
    ax_a.plot([-0.32, 2.72], [1.0, 1.0], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)
    ax_a.plot([-0.32, 2.72], [2.0, 2.0], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)

    ba_box = np.array([verts[0], verts[2], verts[3], verts[4]])
    ps.assert_complete_in_viewport(ba_box, xlim, ylim, margin_x=0.14, margin_y_top=0.16, name="F13a B_a")
    ps.fill_complex_region(ax_a, ba_box, facecolor=ps.FILL_BLUE, zorder=2)

    # Horocycle top & bottom edges (not geodesics!) and vertical geodesic sides
    ax_a.plot([0.0, 2.0 * a_val], [2.0, 2.0], color=ps.BLUE, lw=ps.LW_EMPH, zorder=5)
    ax_a.plot([0.0, 2.0 * a_val], [1.0, 1.0], color=ps.RED, lw=ps.LW_EMPH, zorder=5)
    ax_a.plot([0.0, 0.0], [1.0, 2.0], color=ps.CHARCOAL, lw=0.95, zorder=5)
    ax_a.plot([2.0 * a_val, 2.0 * a_val], [1.0, 2.0], color=ps.CHARCOAL, lw=0.95, zorder=5)

    # Geodesic chord A_5 A_4 arching strictly OUTSIDE B_a -> proves hyperbolic non-convexity!
    top_geo = ps.uhp_geodesic_segment(verts[4], verts[3], n_pts=90)
    ax_a.plot(top_geo.real, top_geo.imag, color=ps.CHARCOAL, lw=0.80, dashes=ps.DASH_ULTRA, zorder=6)

    for v_pt in verts:
        ps.draw_point(ax_a, v_pt, size=2.9, zorder=8)

    ps.draw_uhp_boundary(
        ax_a,
        xlim,
        ticks=[(0.0, r"$0$"), (1.2, r"$a$"), (2.4, r"$2a$")],
        label_pos=(2.72, 0.10),
    )

    ps.label_text(ax_a, 1.20, 1.52, "B\u00f6r\u00f6czky tile $B_a$\n" + r"$\mathrm{Area}(B_a) = a$", fontsize=9.2)
    ps.label_text(ax_a, 1.20, 2.48, r"geodesic $A_5 A_4$ exits $B_a$", color=ps.CHARCOAL, fontsize=8.8)
    ps.label_text(ax_a, 1.20, 0.74, r"horocycle $y\!=\!1$ (length $2a$)", color=ps.RED, fontsize=8.8)
    ps.label_text(ax_a, -0.10, 0.96, r"$A_1$", ha="right", fontsize=8.9)
    ps.label_text(ax_a, 1.20, 1.15, r"$A_2$", fontsize=8.9)
    ps.label_text(ax_a, 2.50, 0.96, r"$A_3$", ha="left", fontsize=8.9)
    ps.label_text(ax_a, 2.50, 2.05, r"$A_4$", ha="left", fontsize=8.9)
    ps.label_text(ax_a, -0.10, 2.05, r"$A_5$", ha="right", fontsize=8.9)

    # ---------------- Panel (b): Geodesic straightening into P_a via cap transfer ----------------
    ax_b.plot([-0.32, 2.72], [1.0, 1.0], color=ps.AUX_GRAY, lw=0.55, dashes=ps.DASH_AUX, zorder=4)
    ax_b.plot([-0.32, 2.72], [2.0, 2.0], color=ps.AUX_GRAY, lw=0.55, dashes=ps.DASH_AUX, zorder=4)

    poly_pa = ps.polygon_boundary_uhp(verts, pts_per_edge=90)
    ps.assert_complete_in_viewport(poly_pa, xlim, ylim, margin_x=0.14, margin_y_top=0.16, name="F13b P_a")
    ps.fill_complex_region(ax_b, poly_pa, facecolor=ps.FILL_LIGHT_GRAY, zorder=2)

    # Shade +1 gained top cap (between y = 2 and top geodesic A_5 A_4)
    top_cap_pts = np.concatenate([top_geo, np.array([verts[3], verts[4]])])
    ps.fill_complex_region(ax_b, top_cap_pts, facecolor=ps.FILL_BLUE, zorder=3)

    # Shade -2 ceded bottom caps (between y = 1 and bottom geodesics A_1 A_2, A_2 A_3)
    bot1 = ps.uhp_geodesic_segment(verts[0], verts[1], n_pts=70)
    bot2 = ps.uhp_geodesic_segment(verts[1], verts[2], n_pts=70)
    cap1_pts = np.concatenate([bot1, np.array([verts[1], verts[0]])])
    cap2_pts = np.concatenate([bot2, np.array([verts[2], verts[1]])])
    ps.fill_complex_region(ax_b, cap1_pts, facecolor=ps.FILL_APRICOT, zorder=3)
    ps.fill_complex_region(ax_b, cap2_pts, facecolor=ps.FILL_APRICOT, zorder=3)

    draw_pa_colored_edges_uhp(ax_b, verts, lw_arc=ps.LW_EMPH + 0.1, lw_vert=0.95, zorder=6)
    for v_pt in verts:
        ps.draw_point(ax_b, v_pt, size=2.9, zorder=8)

    ps.draw_uhp_boundary(
        ax_b,
        xlim,
        ticks=[(0.0, r"$0$"), (1.2, r"$a$"), (2.4, r"$2a$")],
        label_pos=(2.72, 0.10),
    )

    ps.label_text(ax_b, 1.20, 2.48, r"$+1$ cap ($a - 2\delta$)", color=ps.BLUE, fontsize=9.0)
    ps.label_text(ax_b, 1.20, 1.62, r"Convex $P_a$", color=ps.BOUNDARY_INK, fontsize=9.4)
    ps.label_text(ax_b, 1.20, 0.72, r"$-2$ caps ceded to children", color=ps.RED, fontsize=8.8)
    ps.label_text(ax_b, 1.20, 0.34, r"$\mathrm{Area}(P_a) = a - (a - 2\delta) = 2\delta$", color=ps.CHARCOAL, fontsize=8.9)

    pdf_out = out_dir / "fig_ch4_boroczky_comparison.pdf"
    png_out = (preview_dir / "F13_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F13 -> {pdf_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chapter 4 vector PDF figures F7--F13.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    make_f7_pa_gallery_n(args.out_dir, args.preview_dir)
    make_f8_pa_anatomy(args.out_dir, args.preview_dir)
    make_f9_pa_evolution_a(args.out_dir, args.preview_dir)
    make_f10_horizontal_strip(args.out_dir, args.preview_dir)
    make_f11_cross_layer_gluing(args.out_dir, args.preview_dir)
    make_f12_global_panorama(args.out_dir, args.preview_dir)
    make_f13_boroczky_comparison(args.out_dir, args.preview_dir)
    print("\nAll Chapter 4 vector figures (F7--F13) generated successfully.")


if __name__ == "__main__":
    main()
