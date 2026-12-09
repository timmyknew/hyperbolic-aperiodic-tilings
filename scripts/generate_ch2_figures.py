"""Generate publication-grade vector PDF figures F1--F3 for Chapter 2.

Outputs (1:1 at xmumthesis textwidth = 6.0 in):
  - F1: fig_ch2_geodesics_parallelism.pdf
        (a) Upper half-plane H: reference geodesic ell, exterior point p, two asymptotic
            parallels ell_-, ell_+, and two ultraparallel geodesics (all semicircles land
            completely on partial H; vertical rays carry upward infinity arrowheads).
        (b) Poincare disk D: exact isometric image under Cayley transform Phi(z) = (z - i)/(z + i).
  - F2: fig_ch2_cayley_grid.pdf
        (a) Conformal horocycle/geodesic grid and complete unclipped concentric hyperbolic
            circles R_h = 1, 2 around i in H.
        (b) Isometric image in D showing horocycles tangent at zeta = 1, Euclidean radii
            r = tanh(R_h/2) for R_h = 1, 2, 3, 5, plus boundary zoom callout on upper-right rim.
  - F3: fig_ch2_gauss_bonnet.pdf
        (a) Singly-asymptotic vertical strip triangle Delta_infty in H with area pi - alpha_1 - alpha_2.
        (b) Geodesic triangulation of convex pentagon P (P_1, n = 5, a = 1) from A_1 into 3 triangles.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, Rectangle
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_style as ps  # noqa: E402


DEFAULT_OUT_DIR = SCRIPT_DIR.parent / "figures"


def make_f1_geodesics_parallelism(out_dir: Path, preview_dir: Path | None) -> None:
    """F1: Geodesics, asymptotic parallelism, and ultraparallelism in H and D."""
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 3.05))
    ax_h = fig.add_axes([0.015, 0.165, 0.515, 0.755])
    ax_d = fig.add_axes([0.585, 0.155, 0.400, 0.775])

    xlim_h = (-2.78, 2.88)
    ylim_h = (0.0, 2.30)
    ps.setup_geometric_axes(ax_h, xlim_h, ylim_h)
    ps.setup_geometric_axes(ax_d, (-1.15, 1.20), (-1.14, 1.14))

    # Aligned panel headers
    fig.text(0.015, 0.935, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.575, 0.935, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    # Clear shared legend bar at bottom
    leg_handles = [
        Line2D([0], [0], color=ps.BLUE, lw=ps.LW_EMPH, label=r"Reference geodesic $\ell$"),
        Line2D([0], [0], color=ps.RED, lw=1.15, label=r"Asymptotic parallels $\ell_-, \ell_+$"),
        Line2D([0], [0], color=ps.CHARCOAL, lw=ps.LW_NORMAL + 0.1, dashes=ps.DASH_ULTRA, label="Ultraparallels"),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.006),
        ncol=3,
        fontsize=ps.FONT_SMALL,
        handlelength=2.1,
        columnspacing=1.5,
    )
    ps.style_legend(leg)

    # 1. Auxiliary reference geodesic Re(z) = 0 through i (maps to horizontal diameter (-1, 1) in D)
    y_ray_top = 2.22
    z_axis_ray = ps.uhp_complete_geodesic(x_vert=0.0, y_min=0.0, y_max=y_ray_top)
    ax_h.plot(
        z_axis_ray.real,
        z_axis_ray.imag,
        color=ps.AUX_GRAY,
        lw=ps.LW_AUX,
        dashes=ps.DASH_AUX,
        zorder=2,
    )
    ax_h.add_artist(
        FancyArrowPatch(
            (0.0, y_ray_top - 0.14),
            (0.0, y_ray_top + 0.06),
            arrowstyle="->,head_length=3.4,head_width=2.1",
            lw=ps.LW_AUX,
            color=ps.AUX_GRAY,
            zorder=3,
        )
    )
    ax_d.plot(
        [-1.0, 1.0],
        [0.0, 0.0],
        color=ps.AUX_GRAY,
        lw=ps.LW_AUX,
        dashes=ps.DASH_AUX,
        zorder=2,
    )

    # 2. Reference geodesic ell in H: semicircle on [xi_minus, xi_plus] = [0.30, 1.60]
    xi_minus, xi_plus = 0.30, 1.60
    x0_ell = 0.5 * (xi_minus + xi_plus)
    rho_ell = 0.5 * (xi_plus - xi_minus)
    z_ell = ps.uhp_complete_geodesic(x0=x0_ell, rho=rho_ell, n_pts=300)
    ps.assert_complete_in_viewport(z_ell, xlim_h, ylim_h, margin_x=0.15, name="F1 ell")
    w_ell = ps.cayley(z_ell)

    ax_h.plot(z_ell.real, z_ell.imag, color=ps.BLUE, lw=ps.LW_EMPH, zorder=6)
    ax_d.plot(w_ell.real, w_ell.imag, color=ps.BLUE, lw=ps.LW_EMPH, zorder=6)

    # Right-angle markers where ell meets partial H and partial D
    ps.draw_right_angle(ax_h, complex(xi_minus, 0.0), 1.0 + 0j, 1j, size=0.11, color=ps.AUX_GRAY)
    ps.draw_right_angle(ax_h, complex(xi_plus, 0.0), -1.0 + 0j, 1j, size=0.11, color=ps.AUX_GRAY)
    for w_end in (ps.cayley(complex(xi_minus, 0.0)), ps.cayley(complex(xi_plus, 0.0))):
        inward_radial = -w_end / abs(w_end)
        tangent_ccw = 1j * w_end / abs(w_end)
        mid_w = w_ell[len(w_ell) // 2]
        if (mid_w.real - w_end.real) * tangent_ccw.real + (mid_w.imag - w_end.imag) * tangent_ccw.imag < 0:
            tangent_ccw = -tangent_ccw
        ps.draw_right_angle(ax_d, w_end, inward_radial, tangent_ccw, size=0.075, color=ps.AUX_GRAY)

    # 3. Exterior point p = -0.25 + 1.12i (ensuring ALL semicircles land well inside xlim_h)
    p_z = complex(-0.25, 1.12)
    p_w = ps.cayley(p_z)

    # Two asymptotic parallels through p and ideal endpoints xi_minus, xi_plus
    for idx_a, xi_end in enumerate((xi_minus, xi_plus)):
        x0_asym, rho_asym = ps.uhp_circle_params(p_z, complex(xi_end, 0.0))
        z_asym = ps.uhp_complete_geodesic(x0=x0_asym, rho=rho_asym, n_pts=320)
        ps.assert_complete_in_viewport(z_asym, xlim_h, ylim_h, margin_x=0.20, name=f"F1 asym_{idx_a}")
        w_asym = ps.cayley(z_asym)
        ax_h.plot(z_asym.real, z_asym.imag, color=ps.RED, lw=1.05, zorder=5)
        ax_d.plot(w_asym.real, w_asym.imag, color=ps.RED, lw=1.05, zorder=5)

    # 4. Two ultraparallel geodesics through p:
    # (u1) Vertical geodesic Re(z) = Re(p) with upward arrowhead toward ideal point infty
    z_u1 = ps.uhp_complete_geodesic(x_vert=p_z.real, y_min=0.0, y_max=y_ray_top, n_pts=200)
    w_u1 = ps.disk_complete_geodesic(p_w, complex(1.0, 0.0), n_pts=260)
    ax_h.plot(z_u1.real, z_u1.imag, color=ps.CHARCOAL, lw=ps.LW_NORMAL, dashes=ps.DASH_ULTRA, zorder=4)
    ax_h.add_artist(
        FancyArrowPatch(
            (p_z.real, y_ray_top - 0.14),
            (p_z.real, y_ray_top + 0.06),
            arrowstyle="->,head_length=3.6,head_width=2.2",
            lw=ps.LW_NORMAL,
            color=ps.CHARCOAL,
            zorder=5,
        )
    )
    ax_d.plot(w_u1.real, w_u1.imag, color=ps.CHARCOAL, lw=ps.LW_NORMAL, dashes=ps.DASH_ULTRA, zorder=4)
    ps.draw_right_angle(ax_h, complex(p_z.real, 0.0), -1.0 + 0j, 1j, size=0.11, color=ps.AUX_GRAY)

    # (u2) Semicircular ultraparallel arching strictly above ell (endpoints approx [-0.68, 2.67])
    x0_u2, rho_u2 = ps.uhp_circle_params(p_z, complex(-0.68, 0.0))
    assert (x0_u2 - rho_u2 < xi_minus - 0.5) and (x0_u2 + rho_u2 > xi_plus + 0.5)
    z_u2 = ps.uhp_complete_geodesic(x0=x0_u2, rho=rho_u2, n_pts=300)
    ps.assert_complete_in_viewport(z_u2, xlim_h, ylim_h, margin_x=0.20, name="F1 u2")
    w_u2 = ps.cayley(z_u2)
    ax_h.plot(z_u2.real, z_u2.imag, color=ps.CHARCOAL, lw=ps.LW_NORMAL, dashes=ps.DASH_ULTRA, zorder=4)
    ax_d.plot(w_u2.real, w_u2.imag, color=ps.CHARCOAL, lw=ps.LW_NORMAL, dashes=ps.DASH_ULTRA, zorder=4)

    # 5. Ideal boundaries & landmark points
    ps.draw_uhp_boundary(
        ax_h,
        xlim_h,
        ticks=[(-2.0, r"$-2$"), (-1.0, r"$-1$"), (0.0, r"$0$"), (1.0, r"$1$"), (2.0, r"$2$")],
        label_pos=(2.84, 0.09),
    )
    ps.draw_disk_boundary(ax_d, label_angle_deg=44.0)

    # Interior points p, i and 0, Phi(p)
    ps.draw_point(ax_h, p_z, color=ps.BOUNDARY_INK, size=3.6, zorder=10)
    ps.draw_point(ax_h, 1j, color=ps.AUX_GRAY, size=2.6, zorder=8)
    ps.draw_point(ax_d, p_w, color=ps.BOUNDARY_INK, size=3.6, zorder=10)
    ps.draw_point(ax_d, 0j, color=ps.AUX_GRAY, size=2.6, zorder=8)

    # Open circles at shared ideal endpoints of ell and ell_-, ell_+ (and zeta = 1 = Phi(infty))
    for xi_end in (xi_minus, xi_plus):
        ps.draw_point(
            ax_h,
            complex(xi_end, 0.0),
            color=ps.BLUE,
            facecolor=ps.BG_WHITE,
            size=3.6,
            lw=0.9,
            zorder=10,
            clip_on=False,
        )
        ps.draw_point(
            ax_d,
            ps.cayley(complex(xi_end, 0.0)),
            color=ps.BLUE,
            facecolor=ps.BG_WHITE,
            size=3.6,
            lw=0.9,
            zorder=10,
        )
    ps.draw_point(
        ax_d,
        complex(1.0, 0.0),
        color=ps.AUX_GRAY,
        facecolor=ps.BG_WHITE,
        size=3.1,
        lw=0.75,
        zorder=9,
    )

    # 6. Non-overlapping labels in H (panel a)
    ps.label_text(ax_h, -0.46, 1.24, r"$p$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_h, 0.16, 0.90, r"$i$", color=ps.AUX_GRAY, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_h, 0.95, 0.43, r"$\ell$", color=ps.BLUE)
    ps.label_text(ax_h, -1.35, 1.54, r"$\ell_-$", color=ps.RED)
    ps.label_text(ax_h, 0.86, 1.34, r"$\ell_+$", color=ps.RED)
    ps.label_text(ax_h, -1.66, 0.52, "asymptotic", color=ps.RED, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_h, 1.48, 1.84, "ultraparallel", color=ps.CHARCOAL, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_h, -2.55, 2.12, r"$\mathbb{H}$", color=ps.BOUNDARY_INK)

    # 7. Non-overlapping labels in D (panel b)
    ps.label_text(ax_d, 0.34, 0.22, r"$\Phi(p)$", color=ps.BOUNDARY_INK, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_d, -0.10, -0.11, r"$0$", color=ps.AUX_GRAY, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_d, 1.07, -0.02, r"$1$", color=ps.AUX_GRAY, fontsize=ps.FONT_SMALL, ha="left")
    ps.label_text(ax_d, -0.15, -0.68, r"$\Phi(\ell)$", color=ps.BLUE)
    ps.label_text(ax_d, -0.54, -0.13, r"$\Phi(\ell_-)$", color=ps.RED, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_d, 0.50, -0.34, r"$\Phi(\ell_+)$", color=ps.RED, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_d, -0.54, 0.23, "ultraparallel", color=ps.CHARCOAL, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_d, -0.95, 0.96, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)

    # Mapping arrow between left (a) and right (b) panels
    arrow = FancyArrowPatch(
        (0.536, 0.545),
        (0.578, 0.545),
        transform=fig.transFigure,
        arrowstyle="->,head_length=4.5,head_width=2.8",
        lw=0.85,
        color=ps.CHARCOAL,
    )
    fig.add_artist(arrow)
    fig.text(0.557, 0.592, r"$\Phi$", ha="center", va="bottom", fontsize=ps.FONT_LABEL, color=ps.CHARCOAL)

    pdf_out = out_dir / "fig_ch2_geodesics_parallelism.pdf"
    png_out = (preview_dir / "F1_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F1 -> {pdf_out}")


def make_f2_cayley_grid(out_dir: Path, preview_dir: Path | None) -> None:
    """F2: Conformal transfer of horocycle/geodesic grids and COMPLETE concentric hyperbolic circles."""
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 4.55))
    ax_h = fig.add_axes([0.150, 0.592, 0.700, 0.376])
    ax_d = fig.add_axes([0.030, 0.128, 0.560, 0.370])
    ax_zoom = fig.add_axes([0.650, 0.152, 0.310, 0.308])

    # Viewport sized so BOTH R_h = 1 and R_h = 2 around i are 100% complete closed circles!
    xlim_h = (-3.95, 3.95)
    ylim_h = (0.0, 7.75)
    ps.setup_geometric_axes(ax_h, xlim_h, ylim_h)
    ps.setup_geometric_axes(ax_d, (-1.14, 1.15), (-1.14, 1.14))

    # Aligned panel headers
    fig.text(0.020, 0.960, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.495, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    leg_handles = [
        Line2D([0], [0], color=ps.BLUE, lw=0.95, dashes=ps.DASH_AUX, label=r"Horocycle $\mathrm{Im}\,z = 1$"),
        Line2D([0], [0], color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DASH_AUX, label=r"Horocycles $\mathrm{Im}\,z = 0.4, 3$"),
        Line2D([0], [0], color=ps.RED, lw=ps.LW_EMPH, label=r"Circles $R_h = 2, 5$"),
        Line2D([0], [0], color=ps.CHARCOAL, lw=0.85, label=r"Circles $R_h = 1, 3$"),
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

    # 1. Background vertical geodesics x = c in H and their orthogonal arc images in D
    x_lines = (-3.0, -1.5, 0.0, 1.5, 3.0)
    y_dense = np.linspace(1e-4, 60.0, 900)
    for x_val in x_lines:
        ax_h.plot(
            [x_val, x_val],
            [0.0, 7.55],
            color=ps.MUTED_GRAY,
            lw=0.45,
            zorder=1,
        )
        w_curve = ps.cayley(x_val + 1j * y_dense)
        ax_d.plot(w_curve.real, w_curve.imag, color=ps.MUTED_GRAY, lw=0.45, zorder=1)

    # 2. Horizontal horocycles y = y0 in H and tangent horocycles in D (highlight y = 1 in blue dashed)
    x_dense = np.linspace(-60.0, 60.0, 1200)
    for y_val, is_main in ((0.4, False), (1.0, True), (3.0, False)):
        col = ps.BLUE if is_main else ps.AUX_GRAY
        lw = 0.85 if is_main else ps.LW_AUX
        ax_h.plot(
            xlim_h,
            [y_val, y_val],
            color=col,
            lw=lw,
            dashes=ps.DASH_AUX,
            zorder=3 if is_main else 2,
        )
        c_horo = y_val / (y_val + 1.0)
        r_horo = 1.0 / (y_val + 1.0)
        th = np.linspace(0.0, 2.0 * math.pi, 400)
        ax_d.plot(
            c_horo + r_horo * np.cos(th),
            r_horo * np.sin(th),
            color=col,
            lw=lw,
            dashes=ps.DASH_AUX,
            zorder=3 if is_main else 2,
        )
        w_chk = ps.cayley(x_dense + 1j * y_val)
        assert np.max(np.abs(np.abs(w_chk - c_horo) - r_horo)) < 1e-12

    # 3. Protagonist: Concentric hyperbolic circles centered at i (H) <-> 0 (D)
    th = np.linspace(0.0, 2.0 * math.pi, 512)
    radii_specs = [
        (1.0, ps.CHARCOAL, 0.75, True),    # r = 0.4621 (complete in H: y in [0.368, 2.718])
        (2.0, ps.RED, ps.LW_EMPH, True),   # r = 0.7616 (complete in H: y in [0.135, 7.389])
        (3.0, ps.CHARCOAL, 0.65, False),   # r = 0.9051
        (5.0, ps.RED, 0.75, False),        # r = 0.9866
    ]

    for r_h, col, lw, show_in_h in radii_specs:
        r_eucl = math.tanh(0.5 * r_h)
        ax_d.plot(r_eucl * np.cos(th), r_eucl * np.sin(th), color=col, lw=lw, zorder=6)
        if show_in_h:
            c_y = math.cosh(r_h)
            rad_h = math.sinh(r_h)
            z_circ = 1j * c_y + rad_h * np.exp(1j * th)
            ps.assert_complete_in_viewport(z_circ, xlim_h, ylim_h, margin_x=0.30, margin_y_top=0.30, name=f"F2 R_h={r_h}")
            ax_h.plot(z_circ.real, z_circ.imag, color=col, lw=lw, zorder=6)

    # 4. Boundaries and landmarks
    ps.draw_uhp_boundary(
        ax_h,
        xlim_h,
        ticks=[(-3.0, r"$-3$"), (-1.5, r"$-1.5$"), (0.0, r"$0$"), (1.5, r"$1.5$"), (3.0, r"$3$")],
        show_label=False,
    )
    ps.label_text(ax_h, 3.92, -0.48, r"$\partial\mathbb{H}$", color=ps.BOUNDARY_INK, ha="right", va="top", clip_on=False)
    ps.draw_disk_boundary(ax_d, label_angle_deg=-130.0)

    ps.draw_point(ax_h, 1j, color=ps.BOUNDARY_INK, size=3.3, zorder=10)
    ps.draw_point(ax_d, 0j, color=ps.BOUNDARY_INK, size=3.3, zorder=10)
    ps.draw_point(
        ax_d,
        complex(1.0, 0.0),
        color=ps.BLUE,
        facecolor=ps.BG_WHITE,
        size=3.5,
        lw=0.9,
        zorder=10,
    )

    # Clean labels in H (1:1 aspect ratio)
    ps.label_text(ax_h, 0.28, 1.28, r"$i$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_h, -3.35, 1.35, r"$y=1$", color=ps.BLUE, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_h, -3.35, 3.35, r"$y=3$", color=ps.AUX_GRAY, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_h, 0.56, 1.92, r"$R_h\!=\!1$", color=ps.CHARCOAL, fontsize=9.0)
    ps.label_text(ax_h, 2.05, 5.85, r"$R_h\!=\!2$", color=ps.RED, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_h, -3.45, 7.15, r"$\mathbb{H}$", color=ps.BOUNDARY_INK)

    # Clean labels in D
    ps.label_text(ax_d, -0.10, 0.10, r"$0$", color=ps.BOUNDARY_INK, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_d, 1.07, -0.02, r"$1$", color=ps.BLUE, fontsize=ps.FONT_SMALL, ha="left")
    ps.label_text(ax_d, -0.22, -0.22, r"$R_h\!=\!1$", color=ps.CHARCOAL, fontsize=9.0)
    ps.label_text(ax_d, -0.49, 0.36, r"$R_h\!=\!2$", color=ps.RED, fontsize=9.0)
    ps.label_text(ax_d, 0.02, 1.09, r"horocycles $\to 1$", color=ps.BLUE, fontsize=9.0)
    ps.label_text(ax_d, -0.94, 0.94, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)

    # 5. True-proportion zoom callout on the UPPER-RIGHT rim (near angle 58 deg)
    ang_c = math.radians(58.0)
    ux, uy = math.cos(ang_c), math.sin(ang_c)
    half_w, half_h = 0.095, 0.115
    cx_z, cy_z = 0.945 * ux, 0.945 * uy
    zx0, zx1 = cx_z - half_w, cx_z + half_w
    zy0, zy1 = cy_z - half_h, cy_z + half_h

    ax_zoom.set_xlim(zx0, zx1)
    ax_zoom.set_ylim(zy0, zy1)
    ax_zoom.set_aspect("equal", adjustable="box")
    ax_zoom.set_xticks([])
    ax_zoom.set_yticks([])
    for sp in ax_zoom.spines.values():
        sp.set_edgecolor(ps.AUX_GRAY)
        sp.set_linewidth(0.55)

    th_z = np.linspace(ang_c - 0.35, ang_c + 0.35, 300)
    ax_zoom.plot(np.cos(th_z), np.sin(th_z), color=ps.BOUNDARY_INK, lw=ps.LW_BOUNDARY + 0.15, zorder=5)
    for r_h, col, lw, _ in radii_specs[2:]:
        r_eucl = math.tanh(0.5 * r_h)
        ax_zoom.plot(r_eucl * np.cos(th_z), r_eucl * np.sin(th_z), color=col, lw=lw + 0.15, zorder=6)

    ps.label_text(ax_zoom, 0.455, 0.720, r"$R_h\!=\!3$", color=ps.CHARCOAL, fontsize=8.8)
    ps.label_text(ax_zoom, 0.520, 0.775, r"$R_h\!=\!5$", color=ps.RED, fontsize=8.8)
    ps.label_text(ax_zoom, 0.556, 0.878, r"$\partial\mathbb{D}$", color=ps.BOUNDARY_INK, fontsize=8.8)
    ax_zoom.text(
        0.5,
        1.04,
        "Rim zoom",
        transform=ax_zoom.transAxes,
        ha="center",
        va="bottom",
        fontsize=ps.FONT_SMALL,
        fontweight="bold",
        color=ps.CHARCOAL,
    )
    ax_zoom.text(
        0.5,
        -0.06,
        r"$1\!-\!r \approx 0.013$",
        transform=ax_zoom.transAxes,
        ha="center",
        va="top",
        fontsize=8.8,
        color=ps.RED,
    )

    rect = Rectangle(
        (zx0, zy0),
        zx1 - zx0,
        zy1 - zy0,
        fill=False,
        edgecolor=ps.AUX_GRAY,
        lw=0.55,
        linestyle="--",
        zorder=9,
    )
    ax_d.add_patch(rect)
    conn = ConnectionPatch(
        xyA=(zx1, cy_z),
        coordsA=ax_d.transData,
        xyB=(zx0, cy_z),
        coordsB=ax_zoom.transData,
        color=ps.AUX_GRAY,
        lw=0.50,
        linestyle="--",
    )
    fig.add_artist(conn)

    # Mapping arrow Phi between top (a) and bottom (b)
    arrow = FancyArrowPatch(
        (0.500, 0.548),
        (0.500, 0.510),
        transform=fig.transFigure,
        arrowstyle="->,head_length=4.4,head_width=2.7",
        lw=0.85,
        color=ps.CHARCOAL,
    )
    fig.add_artist(arrow)
    fig.text(0.525, 0.529, r"$\Phi$", ha="left", va="center", fontsize=ps.FONT_LABEL, color=ps.CHARCOAL)

    pdf_out = out_dir / "fig_ch2_cayley_grid.pdf"
    png_out = (preview_dir / "F2_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F2 -> {pdf_out}")


def make_f3_gauss_bonnet(out_dir: Path, preview_dir: Path | None) -> None:
    """F3: Singly-asymptotic strip triangle Delta_infty and geodesic triangulation of a pentagon."""
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 3.05))
    ax_a = fig.add_axes([0.025, 0.095, 0.465, 0.840])
    ax_b = fig.add_axes([0.515, 0.095, 0.465, 0.840])

    # Aligned panel headers
    fig.text(0.015, 0.935, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.505, 0.935, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    # ---------------- Panel (a): Singly-asymptotic strip Delta_infty in H ----------------
    xlim_a = (-1.45, 1.85)
    ylim_a = (0.0, 2.58)
    ps.setup_geometric_axes(ax_a, xlim_a, ylim_a)

    x0, rho = 0.20, 1.32
    alpha1 = math.radians(52.0)
    alpha2 = math.radians(64.0)
    x1 = x0 - rho * math.cos(alpha1)
    x2 = x0 + rho * math.cos(alpha2)
    y1 = rho * math.sin(alpha1)
    y2 = rho * math.sin(alpha2)
    v1 = complex(x1, y1)
    v2 = complex(x2, y2)

    z_semi = ps.uhp_complete_geodesic(x0=x0, rho=rho, n_pts=260)
    ps.assert_complete_in_viewport(z_semi, xlim_a, ylim_a, margin_x=0.20, name="F3a semicircle")
    ax_a.plot(z_semi.real, z_semi.imag, color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DASH_AUX, zorder=2)
    z_rad_pt = x0 + rho * np.exp(1j * math.radians(108.0))
    ax_a.plot(
        [x0, z_rad_pt.real],
        [0.0, z_rad_pt.imag],
        color=ps.AUX_GRAY,
        lw=ps.LW_AUX,
        dashes=ps.DASH_AUX,
        zorder=2,
    )
    ps.draw_point(ax_a, complex(x0, 0.0), color=ps.AUX_GRAY, size=2.4, clip_on=False)

    arc_bottom = ps.uhp_geodesic_segment(v1, v2, n_pts=160)
    y_top_strip = 2.38
    strip_poly = np.concatenate(
        [
            arc_bottom,
            np.array([complex(x2, y_top_strip), complex(x1, y_top_strip)]),
        ]
    )
    ps.fill_complex_region(ax_a, strip_poly, facecolor=ps.FILL_BLUE, zorder=1)

    ax_a.plot([x1, x1], [0.0, y1], color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DASH_AUX, zorder=2)
    ax_a.plot([x2, x2], [0.0, y2], color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DASH_AUX, zorder=2)

    ax_a.plot(arc_bottom.real, arc_bottom.imag, color=ps.BLUE, lw=ps.LW_EMPH, zorder=6)
    ax_a.plot([x1, x1], [y1, y_top_strip], color=ps.CHARCOAL, lw=ps.LW_EMPH, zorder=6)
    ax_a.plot([x2, x2], [y2, y_top_strip], color=ps.CHARCOAL, lw=ps.LW_EMPH, zorder=6)

    for x_ray in (x1, x2):
        arr = FancyArrowPatch(
            (x_ray, y_top_strip - 0.18),
            (x_ray, y_top_strip + 0.06),
            arrowstyle="->,head_length=4.0,head_width=2.5",
            lw=ps.LW_EMPH,
            color=ps.CHARCOAL,
            zorder=7,
        )
        ax_a.add_artist(arr)

    t_v1 = arc_bottom[1] - arc_bottom[0]
    t_v2 = arc_bottom[-2] - arc_bottom[-1]
    ps.draw_angle_sector(
        ax_a,
        v1,
        1j,
        t_v1,
        radius=0.22,
        fill_color=ps.FILL_APRICOT,
        label=r"$\alpha_1$",
        label_scale=1.68,
    )
    ps.draw_angle_sector(
        ax_a,
        v2,
        1j,
        t_v2,
        radius=0.22,
        fill_color=ps.FILL_APRICOT,
        label=r"$\alpha_2$",
        label_scale=1.65,
    )

    ps.draw_point(ax_a, v1, color=ps.BOUNDARY_INK, size=3.3, zorder=9)
    ps.draw_point(ax_a, v2, color=ps.BOUNDARY_INK, size=3.3, zorder=9)

    ps.draw_uhp_boundary(
        ax_a,
        xlim_a,
        ticks=[(x1, r"$x_1$"), (x0, r"$x_0$"), (x2, r"$x_2$")],
        label_pos=(1.82, 0.09),
    )

    ps.label_text(ax_a, 0.14, 0.62, r"$\rho$", color=ps.AUX_GRAY, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_a, 0.5 * (x1 + x2), 1.94, r"$\Delta_\infty$", color=ps.BLUE)
    ps.label_text(
        ax_a,
        0.5 * (x1 + x2),
        1.62,
        r"$\pi - \alpha_1 - \alpha_2$",
        color=ps.CHARCOAL,
        fontsize=ps.FONT_SMALL,
    )
    ps.label_text(
        ax_a,
        0.5 * (x1 + x2),
        2.48,
        r"to $\infty$ ($\alpha_3 = 0$)",
        color=ps.CHARCOAL,
        fontsize=ps.FONT_SMALL,
    )

    # ---------------- Panel (b): Geodesic triangulation of convex pentagon P ----------------
    xlim_b = (-0.42, 2.45)
    ylim_b = (0.0, 2.58)
    ps.setup_geometric_axes(ax_b, xlim_b, ylim_b)

    A1 = complex(0.0, 1.0)
    A2 = complex(1.0, 1.0)
    A3 = complex(2.0, 1.0)
    A4 = complex(2.0, 2.0)
    A5 = complex(0.0, 2.0)
    verts = [A1, A2, A3, A4, A5]

    for y_ref in (1.0, 2.0):
        ax_b.plot(xlim_b, [y_ref, y_ref], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)

    tri_specs = [
        ([A1, A2, A3], ps.FILL_APRICOT),
        ([A1, A3, A4], ps.FILL_BLUE),
        ([A1, A4, A5], ps.FILL_GREEN),
    ]
    for t_verts, fcol in tri_specs:
        pts = ps.polygon_boundary_uhp(t_verts, pts_per_edge=90)
        ps.fill_complex_region(ax_b, pts, facecolor=fcol, zorder=2)

    for target_v in (A3, A4):
        diag = ps.uhp_geodesic_segment(A1, target_v, n_pts=160)
        ax_b.plot(diag.real, diag.imag, color=ps.RED, lw=1.05, dashes=(4.2, 2.1), zorder=6)

    outer_pts = ps.polygon_boundary_uhp(verts, pts_per_edge=120)
    ps.assert_complete_in_viewport(outer_pts, xlim_b, ylim_b, margin_x=0.30, margin_y_top=0.22, name="F3b pentagon")
    ax_b.plot(outer_pts.real, outer_pts.imag, color=ps.CHARCOAL, lw=ps.LW_EMPH, zorder=7)

    for idx in range(5):
        v_curr = verts[idx]
        v_prev = verts[(idx - 1) % 5]
        v_next = verts[(idx + 1) % 5]
        seg_prev = ps.uhp_geodesic_segment(v_curr, v_prev, n_pts=20)
        seg_next = ps.uhp_geodesic_segment(v_curr, v_next, n_pts=20)
        ps.draw_angle_sector(
            ax_b,
            v_curr,
            seg_prev[1] - seg_prev[0],
            seg_next[1] - seg_next[0],
            radius=0.115,
            fill_color=ps.BG_WHITE,
            edge_color=ps.CHARCOAL,
            lw=0.55,
            label=None,
            zorder=5,
        )

    for v_pt in verts:
        ps.draw_point(ax_b, v_pt, color=ps.BOUNDARY_INK, size=3.3, zorder=9)

    ps.draw_uhp_boundary(
        ax_b,
        xlim_b,
        ticks=[(0.0, r"$0$"), (1.0, r"$1$"), (2.0, r"$2$")],
        label_pos=(2.42, 0.08),
    )

    ps.label_text(ax_b, -0.22, 0.94, r"$A_1$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_b, 1.00, 0.78, r"$A_2$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_b, 2.24, 0.94, r"$A_3$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_b, 2.24, 2.04, r"$A_4$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_b, -0.22, 2.04, r"$A_5$", color=ps.BOUNDARY_INK)

    ps.label_text(ax_b, 1.02, 1.26, r"$\Delta_1$", color=ps.CHARCOAL, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_b, 1.48, 1.56, r"$\Delta_2$", color=ps.BLUE, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_b, 0.62, 1.88, r"$\Delta_3$", color=ps.GREEN, fontsize=ps.FONT_SMALL)
    ps.label_text(
        ax_b,
        1.02,
        2.48,
        r"$\mathrm{Area}(P) = (5-2)\pi - (\alpha_1 + \cdots + \alpha_5)$",
        color=ps.CHARCOAL,
        fontsize=ps.FONT_SMALL,
    )

    pdf_out = out_dir / "fig_ch2_gauss_bonnet.pdf"
    png_out = (preview_dir / "F3_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F3 -> {pdf_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chapter 2 vector PDF figures F1--F3.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()

    make_f1_geodesics_parallelism(args.out_dir, args.preview_dir)
    make_f2_cayley_grid(args.out_dir, args.preview_dir)
    make_f3_gauss_bonnet(args.out_dir, args.preview_dir)


if __name__ == "__main__":
    main()
