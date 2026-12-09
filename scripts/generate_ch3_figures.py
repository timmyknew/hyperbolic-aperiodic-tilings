"""Generate publication-grade vector PDF figures F4--F6 for Chapter 3.

Outputs (1:1 at xmumthesis textwidth = 6.0 in):
  - F4: fig_ch3_compact_quotient.pdf
        (a) Poincare disk D: cocompact torsion-free genus-2 group Gamma acting on a
            tessellation of congruent hyperbolic triangles (M = 8 tiles per regular
            octagon fundamental domain), highlighting side-pairing translations psi_1, psi_2.
        (b) Closed orientable genus-2 hyperbolic surface S = Gamma \\ H^2 tessellated by
            finitely many (M = 8) tiles of total area -2*pi*chi(S) = 4*pi.
  - F5: fig_ch3_paper_roadmap.pdf
        Full-width textbook architectural roadmap separating Part I (two constructions
        tessellating all of H^2: Route I Prop. 2 -> Cor. 3 -> Thm. 4 vs. Route II Thm. 5)
        from Part II (three finite-M obstructions on S = Gamma \\ H^2: Lemma 1 area,
        Penrose red-blue edge pairing, and Theorem 6 angle-frequency convex hulls).
  - F6: fig_ch3_penrose_imbalance.pdf
        (a) Penrose-type non-convex binary horocycle monotile in H with 1 outgoing top
            protrusion and 2 isometric ingoing bottom indentations (docked by 2 child tiles).
        (b) Convex adaptation on P_{0.05} (n = 5, a = 0.05, ell_1 approx 0.050 < ell_2/5 approx 0.139)
            in H at true 1:1 scale, with a true-proportion magnified inset of the bottom
            arcs A_1 A_2 and A_2 A_3 meeting 2 child blue top arcs.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, FancyArrowPatch, FancyBboxPatch, Polygon as MplPolygon, Rectangle
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_style as ps  # noqa: E402


DEFAULT_OUT_DIR = SCRIPT_DIR.parent / "figures"


# ---------------------------------------------------------------------------
# Helpers for F4: Exact genus-2 cocompact Fuchsian group in D
# ---------------------------------------------------------------------------
def _su11_from_boost(mu: complex) -> np.ndarray:
    denom = math.sqrt(1.0 - abs(mu) ** 2)
    return np.array(
        [[1.0 / denom, mu / denom], [mu.conjugate() / denom, 1.0 / denom]],
        dtype=complex,
    )


def _apply_su11(mat: np.ndarray, z: complex | np.ndarray) -> complex | np.ndarray:
    return (mat[0, 0] * z + mat[0, 1]) / (mat[1, 0] * z + mat[1, 1])


def _disk_polygon_pts(verts: list[complex], pts_per_edge: int = 48) -> np.ndarray:
    chunks = []
    n = len(verts)
    for idx in range(n):
        seg = ps.disk_geodesic_segment(verts[idx], verts[(idx + 1) % n], n_pts=pts_per_edge)
        chunks.append(seg[:-1] if idx < n - 1 else seg)
    return np.concatenate(chunks)


def make_f4_compact_quotient(out_dir: Path, preview_dir: Path | None) -> None:
    """F4: Periodic cocompact tessellation in D and finite-M quotient surface S."""
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 2.85))
    ax_d = fig.add_axes([0.012, 0.11, 0.440, 0.80])
    ax_s = fig.add_axes([0.520, 0.11, 0.470, 0.80])

    ps.setup_geometric_axes(ax_d, (-1.12, 1.12), (-1.12, 1.12))
    ps.setup_geometric_axes(ax_s, (-1.68, 1.68), (-1.05, 1.05))

    fig.text(0.012, 0.925, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.520, 0.925, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    # 1. Canonical regular octagon D_8 in D (interior angles pi/4, r8 = 2^{-1/4})
    r8 = 2.0 ** (-0.25)
    verts8 = [r8 * complex(math.cos((2 * m - 1) * math.pi / 8.0), math.sin((2 * m - 1) * math.pi / 8.0)) for m in range(8)]
    c_x = (r8 ** 2 + 1.0) / (2.0 * r8 * math.cos(math.pi / 8.0))
    r_mid = c_x - math.sqrt(c_x ** 2 - 1.0)
    mu_mag = 2.0 * r_mid / (1.0 + r_mid ** 2)
    mus = [mu_mag * complex(math.cos(j * math.pi / 4.0), math.sin(j * math.pi / 4.0)) for j in range(4)]

    gens = [_su11_from_boost(mu) for mu in mus] + [_su11_from_boost(-mu) for mu in mus]

    # BFS up to depth 2 in Gamma to populate surrounding fundamental domains in D
    visited_centers: list[complex] = [0j]
    group_mats: list[tuple[int, np.ndarray]] = [(0, np.eye(2, dtype=complex))]
    frontier: list[np.ndarray] = [np.eye(2, dtype=complex)]
    for depth in (1, 2):
        next_frontier: list[np.ndarray] = []
        for g_curr in frontier:
            for gen in gens:
                cand = gen @ g_curr
                c_pt = complex(_apply_su11(cand, 0j))
                if abs(c_pt) > 0.994:
                    continue
                if any(abs(c_pt - prev) < 1e-4 for prev in visited_centers):
                    continue
                visited_centers.append(c_pt)
                group_mats.append((depth, cand))
                next_frontier.append(cand)
        frontier = next_frontier

    # Draw surrounding translated octagons and their M = 8 internal triangular tiles
    for depth, mat in group_mats:
        if depth == 0:
            continue
        c_img = complex(_apply_su11(mat, 0j))
        v_imgs = [complex(_apply_su11(mat, v)) for v in verts8]
        oct_pts = _disk_polygon_pts(v_imgs, pts_per_edge=24)
        span_pt = max(np.ptp(oct_pts.real), np.ptp(oct_pts.imag)) * 110.0
        lw_sub = ps.adaptive_lw(span_pt, base_lw=0.42, min_lw=0.18, ref_span_pt=28.0)
        if depth == 1:
            ps.fill_complex_region(ax_d, oct_pts, facecolor=ps.FILL_LIGHT_GRAY, zorder=1)
        ax_d.plot(oct_pts.real, oct_pts.imag, color=ps.MUTED_GRAY, lw=lw_sub + 0.08, zorder=2)
        for m in range(8):
            rad_seg = ps.disk_geodesic_segment(c_img, v_imgs[m], n_pts=16)
            ax_d.plot(rad_seg.real, rad_seg.imag, color=ps.MUTED_GRAY, lw=lw_sub * 0.85, zorder=2)

    # Draw central compact fundamental domain: M = 8 congruent isosceles triangles
    for m in range(8):
        tri_pts = _disk_polygon_pts([0j, verts8[m], verts8[(m + 1) % 8]], pts_per_edge=36)
        f_col = ps.FILL_BLUE if (m % 2 == 0) else ps.FILL_APRICOT
        ps.fill_complex_region(ax_d, tri_pts, facecolor=f_col, zorder=3)

    # Radial interior edges of central domain
    for m in range(8):
        ax_d.plot([0.0, verts8[m].real], [0.0, verts8[m].imag], color=ps.CHARCOAL, lw=0.65, zorder=4)

    # Boundary edges of central octagon with highlighted opposite pairs:
    # Side 0 (m=0 -> m=1, right) paired by psi_1 from Side 4 (m=4 -> m=5, left) in BLUE
    # Side 2 (m=2 -> m=3, top) paired by psi_2 from Side 6 (m=6 -> m=7, bottom) in RED
    for m in range(8):
        seg = ps.disk_geodesic_segment(verts8[m], verts8[(m + 1) % 8], n_pts=48)
        if m in (0, 4):
            col, lw, zord = ps.BLUE, ps.LW_EMPH + 0.1, 6
        elif m in (2, 6):
            col, lw, zord = ps.RED, ps.LW_EMPH + 0.1, 6
        else:
            col, lw, zord = ps.CHARCOAL, 0.95, 5
        ax_d.plot(seg.real, seg.imag, color=col, lw=lw, zorder=zord)

    # Translation arrows across central octagon for psi_1 (left -> right) and psi_2 (bottom -> top)
    ax_d.add_artist(
        FancyArrowPatch(
            (-r_mid * 0.88, -0.06),
            (r_mid * 0.88, -0.06),
            connectionstyle="arc3,rad=-0.16",
            arrowstyle="->,head_length=4.0,head_width=2.5",
            lw=0.95,
            color=ps.BLUE,
            zorder=8,
        )
    )
    ax_d.add_artist(
        FancyArrowPatch(
            (0.06, -r_mid * 0.88),
            (0.06, r_mid * 0.88),
            connectionstyle="arc3,rad=-0.16",
            arrowstyle="->,head_length=4.0,head_width=2.5",
            lw=0.95,
            color=ps.RED,
            zorder=8,
        )
    )

    ps.draw_point(ax_d, 0j, color=ps.BOUNDARY_INK, size=3.0, zorder=8)
    for v_pt in verts8:
        ps.draw_point(ax_d, v_pt, color=ps.BOUNDARY_INK, size=2.5, zorder=8)

    ps.draw_disk_boundary(ax_d, label_angle_deg=44.0)
    ps.label_text(ax_d, -0.96, 0.96, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_d, 0.36, 0.16, r"$P$", color=ps.CHARCOAL, fontsize=ps.FONT_LABEL)
    ps.label_text(ax_d, -0.22, -0.26, r"$\psi_1$", color=ps.BLUE, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_d, 0.28, 0.42, r"$\psi_2$", color=ps.RED, fontsize=ps.FONT_SMALL)
    ps.label_text(
        ax_d,
        0.0,
        -1.13,
        r"Fundamental domain ($M = 8$ tiles)",
        color=ps.CHARCOAL,
        fontsize=ps.FONT_SMALL,
        va="top",
        clip_on=False,
    )

    # Mapping arrow between left (a) and right (b) panels
    fig.add_artist(
        FancyArrowPatch(
            (0.452, 0.50),
            (0.520, 0.50),
            transform=fig.transFigure,
            arrowstyle="->,head_length=4.4,head_width=2.7",
            lw=0.85,
            color=ps.CHARCOAL,
        )
    )
    fig.text(0.486, 0.542, r"$\Gamma\backslash\cdot$", ha="center", va="bottom", fontsize=ps.FONT_SMALL, color=ps.CHARCOAL)

    # 2. Panel (b): Closed orientable genus-2 surface S = Gamma \ H^2 with finite M = 8 tiles
    th = np.linspace(0.0, 2.0 * math.pi, 600)
    rx = 1.52
    ry_base = 0.62
    x_out = rx * np.cos(th)
    pinch = 1.0 - 0.26 * (np.sin(th) ** 4)
    y_out = ry_base * np.sin(th) * pinch
    outer_surf = x_out + 1j * y_out
    ps.assert_complete_in_viewport(outer_surf, (-1.68, 1.68), (-1.05, 1.05), margin_x=0.10, margin_y_top=0.15, name="F4b surface")

    # Fill surface body in soft pastel blue and use it as clip path so tile patches never bleed outside!
    surf_patch = ps.fill_complex_region(ax_s, outer_surf, facecolor=ps.FILL_BLUE, zorder=1)

    # Highlight 4 alternating surface tile regions clipped strictly to surf_patch
    p_apex = complex(0.0, 0.02)
    lobe_pts_R1 = np.array([p_apex, complex(0.45, 0.70), complex(1.15, 0.70), complex(1.45, 0.36), complex(0.75, 0.02)])
    lobe_pts_R2 = np.array([p_apex, complex(0.75, 0.02), complex(1.45, -0.34), complex(1.15, -0.70), complex(0.42, -0.70)])
    lobe_pts_L1 = np.array([p_apex, complex(-0.45, 0.70), complex(-1.15, 0.70), complex(-1.45, 0.36), complex(-0.75, 0.02)])
    lobe_pts_L2 = np.array([p_apex, complex(-0.75, 0.02), complex(-1.45, -0.34), complex(-1.15, -0.70), complex(-0.42, -0.70)])
    for patch_pts in (lobe_pts_R1, lobe_pts_R2, lobe_pts_L1, lobe_pts_L2):
        w_patch = ps.fill_complex_region(ax_s, patch_pts, facecolor=ps.FILL_APRICOT, zorder=2)
        w_patch.set_clip_path(surf_patch)

    # Geodesic tile seams on S (clipped strictly to surf_patch)
    seam_curves = [
        (np.linspace(-1.55, 1.55, 120), np.full(120, 0.02)),
        (np.linspace(-0.48, 0.48, 80), np.linspace(-0.70, 0.70, 80) + 0.02),
        (np.linspace(-0.48, 0.48, 80), np.linspace(0.70, -0.70, 80) + 0.02),
        (np.linspace(0.0, 1.45, 80), np.linspace(0.02, 0.36, 80)),
        (np.linspace(0.0, 1.45, 80), np.linspace(0.02, -0.34, 80)),
        (np.linspace(0.0, -1.45, 80), np.linspace(0.02, 0.36, 80)),
        (np.linspace(0.0, -1.45, 80), np.linspace(0.02, -0.34, 80)),
    ]
    for sx, sy in seam_curves:
        (ln,) = ax_s.plot(sx, sy, color=ps.CHARCOAL, lw=0.58, zorder=3)
        ln.set_clip_path(surf_patch)

    # Two smooth genus holes (left center x = -0.74, right center x = +0.74)
    for cx_h in (-0.74, 0.74):
        u_h = np.linspace(-0.34, 0.34, 120)
        y_low = -0.10 + 0.72 * (u_h ** 2)
        y_up = 0.14 - 0.78 * (u_h ** 2)
        mask = y_up >= y_low
        u_in = u_h[mask]
        hole_poly = np.concatenate(
            [
                (cx_h + u_in) + 1j * y_up[mask],
                (cx_h + u_in[::-1]) + 1j * y_low[mask][::-1],
            ]
        )
        ps.fill_complex_region(ax_s, hole_poly, facecolor=ps.BG_WHITE, zorder=5)
        u_crease = np.linspace(-0.41, 0.41, 140)
        ax_s.plot(cx_h + u_crease, -0.10 + 0.72 * (u_crease ** 2), color=ps.BOUNDARY_INK, lw=0.95, zorder=6)
        ax_s.plot(cx_h + u_in, y_up[mask], color=ps.BOUNDARY_INK, lw=0.95, zorder=6)

    # Highlighted glued handle cycles corresponding to psi_1 (blue) and psi_2 (red)
    t_loop = np.linspace(0.0, 2.0 * math.pi, 200)
    lx_loop = -0.74 + 0.51 * np.cos(t_loop)
    ly_loop = 0.02 + 0.27 * np.sin(t_loop)
    ax_s.plot(lx_loop, ly_loop, color=ps.BLUE, lw=1.20, zorder=4)

    u_m = np.linspace(0.0, math.pi, 100)
    mx_front = 1.29 + 0.23 * np.cos(u_m)
    my_front = 0.02 - 0.09 * np.sin(u_m)
    my_back = 0.02 + 0.09 * np.sin(u_m)
    ax_s.plot(mx_front, my_back, color=ps.RED, lw=0.85, dashes=ps.DASH_AUX, zorder=4)
    ax_s.plot(mx_front, my_front, color=ps.RED, lw=1.25, zorder=7)

    # Outer contour of S
    ax_s.plot(outer_surf.real, outer_surf.imag, color=ps.BOUNDARY_INK, lw=1.10, zorder=6)
    ps.draw_point(ax_s, p_apex, color=ps.BOUNDARY_INK, size=2.8, zorder=8)

    ps.label_text(
        ax_s,
        0.0,
        0.88,
        r"$S = \Gamma\backslash\mathbb{H}^2$ (closed, $g = 2$)",
        color=ps.BOUNDARY_INK,
        fontsize=ps.FONT_LABEL,
    )
    ps.label_text(ax_s, -0.78, 0.67, r"$\psi_1$-cycle", color=ps.BLUE, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_s, 1.22, -0.52, r"$\psi_2$-cycle", color=ps.RED, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_s, 0.30, 0.24, r"$P$", color=ps.CHARCOAL, fontsize=ps.FONT_LABEL)
    ps.label_text(
        ax_s,
        0.0,
        -0.88,
        r"$\mathrm{Area}(S) = -2\pi\chi(S) = 4\pi$ ($M = 8$ tiles)",
        color=ps.CHARCOAL,
        fontsize=ps.FONT_SMALL,
        clip_on=False,
    )

    pdf_out = out_dir / "fig_ch3_compact_quotient.pdf"
    png_out = (preview_dir / "F4_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F4 -> {pdf_out}")


# ---------------------------------------------------------------------------
# Helpers for F5: Architectural roadmap of Margulis & Mozes (1998)
# ---------------------------------------------------------------------------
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
    rounding: float = 0.06,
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


def make_f5_paper_roadmap(out_dir: Path, preview_dir: Path | None) -> None:
    """F5: Full-width planar logical roadmap of the two constructions and three criteria in MM98."""
    ps.apply_style()
    fig_h = 3.15
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, fig_h))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ps.setup_geometric_axes(ax, (0.0, ps.TEXTWIDTH_IN), (0.0, fig_h))

    # ---------------- Top Tier: Part I (Tessellating H^2, Section 3.2) ----------------
    ax.text(
        0.05,
        3.03,
        r"Part I: How a Convex $n$-gon Tessellates All of $\mathbb{H}^2$ (Section 3.2)",
        fontsize=10.1,
        fontweight="bold",
        color=ps.BOUNDARY_INK,
        ha="left",
        va="center",
    )

    # Route I container (left): x in [0.04, 3.37], y in [1.71, 2.92]
    _draw_card(ax, 0.04, 1.71, 3.33, 1.21, facecolor=ps.FILL_LIGHT_GRAY, edgecolor=ps.BLUE, lw=0.95, zorder=1)
    ax.text(
        0.14,
        2.79,
        r"Route I: Layer-by-Layer Growth ($n \geq 3$)",
        fontsize=9.5,
        fontweight="bold",
        color=ps.BLUE,
        ha="left",
        va="center",
    )

    c_y, c_h = 1.98, 0.68
    _draw_card(ax, 0.12, c_y, 0.95, c_h, facecolor=ps.BG_WHITE, edgecolor=ps.CHARCOAL, lw=0.75, zorder=3)
    ax.text(0.595, c_y + 0.52, "Prop. 2", fontsize=9.3, fontweight="bold", color=ps.BOUNDARY_INK, ha="center", va="center")
    ax.text(0.595, c_y + 0.22, "Equilateral,\nlocal $2\\pi$ sum", fontsize=8.5, color=ps.CHARCOAL, ha="center", va="center")

    _draw_card(ax, 1.19, c_y, 0.98, c_h, facecolor=ps.BG_WHITE, edgecolor=ps.CHARCOAL, lw=0.75, zorder=3)
    ax.text(1.68, c_y + 0.52, "Cor. 3", fontsize=9.3, fontweight="bold", color=ps.BOUNDARY_INK, ha="center", va="center")
    ax.text(1.68, c_y + 0.22, r"$\sum c_j\alpha_j = 2\pi$" + "\n" + r"$c_j \geq 3,\ \alpha_j \leq \frac{\pi}{2}$", fontsize=8.4, color=ps.CHARCOAL, ha="center", va="center")

    _draw_card(ax, 2.29, c_y, 1.00, c_h, facecolor=ps.FILL_BLUE, edgecolor=ps.BLUE, lw=0.95, zorder=3)
    ax.text(2.79, c_y + 0.52, "Thm. 4", fontsize=9.4, fontweight="bold", color=ps.BLUE, ha="center", va="center")
    ax.text(2.79, c_y + 0.22, "$n=3,4$: $P \\leftrightarrow Q$\n$n \\geq 5$: deform $Q'$", fontsize=8.4, color=ps.CHARCOAL, ha="center", va="center")

    for x_s, x_e in ((1.07, 1.19), (2.17, 2.29)):
        ax.add_artist(
            FancyArrowPatch(
                (x_s, c_y + 0.34),
                (x_e, c_y + 0.34),
                arrowstyle="->,head_length=3.8,head_width=2.4",
                lw=0.85,
                color=ps.CHARCOAL,
                zorder=5,
            )
        )

    ax.text(
        1.70,
        1.84,
        r"Sequential convex patches $\Omega_1 \subset \Omega_2 \subset \cdots \subset \Omega_r$ (Ch. 6)",
        fontsize=8.5,
        color=ps.CHARCOAL,
        ha="center",
        va="center",
    )

    # Route II container (right): x in [3.48, 5.96], y in [1.71, 2.92]
    _draw_card(ax, 3.48, 1.71, 2.48, 1.21, facecolor=ps.FILL_LIGHT_GRAY, edgecolor=ps.RED, lw=0.95, zorder=1)
    ax.text(
        3.58,
        2.79,
        r"Route II: Explicit Family $P_a \subset \mathbb{H}$ ($n \geq 5$)",
        fontsize=9.5,
        fontweight="bold",
        color=ps.RED,
        ha="left",
        va="center",
    )

    _draw_card(ax, 3.57, c_y, 2.30, c_h, facecolor=ps.FILL_APRICOT, edgecolor=ps.RED, lw=0.95, zorder=3)
    ax.text(4.72, c_y + 0.52, r"Thm. 5(i): Explicit $P_a$ ($a > 0$)", fontsize=9.4, fontweight="bold", color=ps.RED, ha="center", va="center")
    ax.text(
        4.72,
        c_y + 0.22,
        r"Vertices $A_1,\dots,A_n \in \mathbb{H}$ ($k = n - 3$);" + "\n" + r"tessellates $\mathbb{H}$ for every $a > 0$",
        fontsize=8.5,
        color=ps.CHARCOAL,
        ha="center",
        va="center",
    )
    ax.text(
        4.72,
        1.84,
        r"Closed-form $T^l S_a^m(P_a)$ & symmetry $\langle T\rangle$ (Ch. 4)",
        fontsize=8.5,
        color=ps.CHARCOAL,
        ha="center",
        va="center",
    )

    # ---------------- Bottom Tier: Part II (Finite-M Obstructions, Section 3.3) ----------------
    b_y, b_h = 0.27, 0.93
    # Card 1: Lemma 1 (Area)
    _draw_card(ax, 0.04, b_y, 1.89, b_h, facecolor=ps.FILL_BLUE, edgecolor=ps.BLUE, lw=0.90, zorder=3)
    ax.text(0.985, b_y + 0.73, "1. Counting Area (Lemma 1)", fontsize=9.1, fontweight="bold", color=ps.BLUE, ha="center", va="center")
    ax.text(
        0.985,
        b_y + 0.32,
        r"$M\cdot\mathrm{Area}(P) = -2\pi\chi(S) \in 2\pi\mathbb{Z}^+$"
        + "\n"
        + r"Rules out $\mathrm{Area}(P) \notin \mathbb{Q}\pi$",
        fontsize=8.5,
        color=ps.CHARCOAL,
        ha="center",
        va="center",
    )

    # Card 2: Penrose Red-Blue Edge Imbalance
    _draw_card(ax, 2.055, b_y, 1.89, b_h, facecolor=ps.FILL_APRICOT, edgecolor=ps.RED, lw=0.90, zorder=3)
    ax.text(3.00, b_y + 0.73, "2. Counting Edges (Penrose)", fontsize=9.1, fontweight="bold", color=ps.RED, ha="center", va="center")
    ax.text(
        3.00,
        b_y + 0.32,
        r"$1$ blue top vs. $k = n\!-\!3$ red bottom"
        + "\n"
        + r"($\ell_1 < \ell_2/5,\, a < a_5 \Rightarrow kM = M$)",
        fontsize=8.3,
        color=ps.CHARCOAL,
        ha="center",
        va="center",
    )

    # Card 3: Theorem 6 (Angle Frequency)
    _draw_card(ax, 4.07, b_y, 1.89, b_h, facecolor=ps.FILL_GREEN, edgecolor=ps.GREEN, lw=0.90, zorder=3)
    ax.text(5.015, b_y + 0.73, "3. Counting Angles (Thm. 6)", fontsize=9.1, fontweight="bold", color=ps.GREEN, ha="center", va="center")
    ax.text(
        5.015,
        b_y + 0.32,
        r"Tile hull $F$ vs. vertex hull $\mathrm{conv}(C)$"
        + "\n"
        + r"$F \cap \mathrm{conv}(C) = \emptyset$ (also for $Q$)",
        fontsize=8.5,
        color=ps.CHARCOAL,
        ha="center",
        va="center",
    )

    ax.text(
        3.00,
        0.11,
        r"Part II: Why Finitely Many ($M$) Tiles Cannot Tessellate Any Compact Quotient $S = \Gamma\backslash\mathbb{H}^2$ (Section 3.3)",
        fontsize=9.5,
        fontweight="bold",
        color=ps.BOUNDARY_INK,
        ha="center",
        va="center",
    )

    # ---------------- Planar Non-Crossing Connector Arrows (y = 1.71 -> y = 1.20) ----------------
    pill = dict(boxstyle="round,pad=0.08", facecolor=ps.BG_WHITE, edgecolor="none")
    # (1) Route I (Thm. 4) -> Card 1 (Lemma 1)
    ax.add_artist(
        FancyArrowPatch(
            (2.35, 1.71),
            (0.75, 1.21),
            arrowstyle="->,head_length=4.4,head_width=2.6",
            lw=1.05,
            color=ps.BLUE,
            zorder=4,
        )
    )
    ps.label_text(ax, 1.25, 1.50, r"all $n \geq 3$", color=ps.BLUE, fontsize=8.7, halo=False, bbox=pill)

    # (2) Route II (Thm. 5) -> Card 1 (Lemma 1)
    ax.add_artist(
        FancyArrowPatch(
            (3.78, 1.71),
            (1.48, 1.21),
            arrowstyle="->,head_length=4.4,head_width=2.6",
            lw=1.05,
            color=ps.RED,
            zorder=4,
        )
    )
    ps.label_text(ax, 2.66, 1.46, r"almost all $a > 0$", color=ps.RED, fontsize=8.7, halo=False, bbox=pill)

    # (3) Route II (Thm. 5) -> Card 2 (Red-Blue Edges)
    ax.add_artist(
        FancyArrowPatch(
            (4.42, 1.71),
            (3.05, 1.21),
            arrowstyle="->,head_length=4.4,head_width=2.6",
            lw=1.05,
            color=ps.RED,
            zorder=4,
        )
    )
    ps.label_text(ax, 3.84, 1.45, r"$0 < a < c_n$", color=ps.RED, fontsize=8.7, halo=False, bbox=pill)

    # (4) Route II (Thm. 5) -> Card 3 (Theorem 6, dashed: explicit in Ch. 5)
    ax.add_artist(
        FancyArrowPatch(
            (5.00, 1.71),
            (5.00, 1.21),
            arrowstyle="->,head_length=4.4,head_width=2.6",
            lw=1.05,
            linestyle="--",
            color=ps.GREEN,
            zorder=4,
        )
    )
    ps.label_text(ax, 5.08, 1.46, r"$a \notin \{a_N\}$ (Ch. 5)", color=ps.GREEN, fontsize=8.6, ha="left", halo_width=2.8)

    pdf_out = out_dir / "fig_ch3_paper_roadmap.pdf"
    png_out = (preview_dir / "F5_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F5 -> {pdf_out}")


# ---------------------------------------------------------------------------
# Helpers for F6: Penrose binary monotile vs. convex red-blue P_{0.05}
# ---------------------------------------------------------------------------
def _penrose_top_profile(n_pts: int = 240) -> np.ndarray:
    """Asymmetric smooth protrusion on top horocycle y = 2, x in [0, 2]."""
    t = np.linspace(0.0, 1.0, n_pts)
    delta = np.zeros_like(t)
    mask = (t >= 0.30) & (t <= 0.68)
    s = (t[mask] - 0.30) / 0.38
    # Slightly asymmetric bump so flips cannot match
    delta[mask] = 0.30 * (np.sin(math.pi * s) ** 2) * (1.0 + 0.28 * np.cos(math.pi * s))
    return 2.0 * t + 1j * (2.0 + delta)


def _penrose_left_side(n_pts: int = 120) -> np.ndarray:
    """Vertical side x = 0, y in [1, 2] with a small lateral notch (paired by z -> z + 2)."""
    y = np.linspace(2.0, 1.0, n_pts)
    dx = np.zeros_like(y)
    mask = (y >= 1.34) & (y <= 1.66)
    s = (y[mask] - 1.34) / 0.32
    dx[mask] = 0.11 * (np.sin(math.pi * s) ** 2)
    return dx + 1j * y


def _penrose_tile_boundary(scale: float = 1.0, shift_x: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (full_poly, top_curve, bottom_slot_L, bottom_slot_R) under z -> scale*z + shift_x."""
    top = _penrose_top_profile()
    slot_l = 0.5 * top
    slot_r = 0.5 * top + 1.0
    left_s = _penrose_left_side()         # y from 2 down to 1
    right_s = (_penrose_left_side() + 2.0)[::-1]  # y from 1 up to 2

    poly = np.concatenate([slot_l[:-1], slot_r[:-1], right_s[:-1], top[::-1][:-1], left_s])
    return (
        scale * poly + shift_x,
        scale * top + shift_x,
        scale * slot_l + shift_x,
        scale * slot_r + shift_x,
    )


def make_f6_penrose_imbalance(out_dir: Path, preview_dir: Path | None) -> None:
    """F6: Penrose's non-convex indentation imbalance vs. convex red-blue edges in P_{0.05}."""
    ps.apply_style()
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 2.80))
    ax_a = fig.add_axes([0.020, 0.13, 0.440, 0.77])
    ax_b = fig.add_axes([0.495, 0.13, 0.235, 0.77])
    ax_z = fig.add_axes([0.755, 0.17, 0.230, 0.68])

    fig.text(0.020, 0.925, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.495, 0.925, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    # ---------------- Panel (a): Penrose non-convex binary tile in H ----------------
    xlim_a = (-0.36, 2.42)
    ylim_a = (0.0, 2.62)
    ps.setup_geometric_axes(ax_a, xlim_a, ylim_a)

    for y_h in (0.5, 1.0, 2.0):
        ax_a.plot(xlim_a, [y_h, y_h], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)

    # Two half-scale child tiles on y in [0.5, 1.0] docking into the 2 bottom slots
    child_l_poly, child_l_top, _, _ = _penrose_tile_boundary(scale=0.5, shift_x=0.0)
    child_r_poly, child_r_top, _, _ = _penrose_tile_boundary(scale=0.5, shift_x=1.0)
    ps.fill_complex_region(ax_a, child_l_poly, facecolor=ps.FILL_APRICOT, zorder=2)
    ps.fill_complex_region(ax_a, child_r_poly, facecolor=ps.FILL_GREEN, zorder=2)
    ax_a.plot(child_l_poly.real, child_l_poly.imag, color=ps.MUTED_GRAY, lw=0.55, zorder=3)
    ax_a.plot(child_r_poly.real, child_r_poly.imag, color=ps.MUTED_GRAY, lw=0.55, zorder=3)

    # Mother Penrose tile on [0, 2] x [1, 2]
    m_poly, m_top, m_slot_l, m_slot_r = _penrose_tile_boundary(scale=1.0, shift_x=0.0)
    ps.assert_complete_in_viewport(m_poly, xlim_a, ylim_a, margin_x=0.18, margin_y_top=0.20, name="F6a Penrose tile")
    ps.fill_complex_region(ax_a, m_poly, facecolor=ps.FILL_BLUE, zorder=4)
    ax_a.plot(m_poly.real, m_poly.imag, color=ps.CHARCOAL, lw=0.80, zorder=5)

    # Highlight 1 blue top protrusion and 2 red bottom indentations
    ax_a.plot(m_top.real, m_top.imag, color=ps.BLUE, lw=ps.LW_EMPH + 0.1, zorder=7)
    ax_a.plot(m_slot_l.real, m_slot_l.imag, color=ps.RED, lw=ps.LW_EMPH + 0.1, zorder=7)
    ax_a.plot(m_slot_r.real, m_slot_r.imag, color=ps.RED, lw=ps.LW_EMPH + 0.1, zorder=7)

    ps.draw_uhp_boundary(
        ax_a,
        xlim_a,
        ticks=[(0.0, r"$0$"), (1.0, r"$1$"), (2.0, r"$2$")],
        label_pos=(2.38, 0.08),
    )

    ps.label_text(ax_a, 0.98, 2.45, "1 outgoing protrusion", color=ps.BLUE, fontsize=ps.FONT_SMALL)
    ps.label_text(ax_a, 1.00, 1.56, "Penrose non-convex tile", color=ps.CHARCOAL, fontsize=9.0)
    ps.label_text(ax_a, 1.00, 1.24, "2 ingoing indentations", color=ps.RED, fontsize=8.9)
    ps.label_text(ax_a, 1.00, 0.27, r"Finite $M$ tiles: $M \neq 2M$", color=ps.CHARCOAL, fontsize=8.9)
    ps.label_text(ax_a, -0.18, 2.11, r"$y\!=\!2$", color=ps.AUX_GRAY, fontsize=8.5)
    ps.label_text(ax_a, -0.18, 1.11, r"$y\!=\!1$", color=ps.AUX_GRAY, fontsize=8.5)

    # ---------------- Panel (b): Convex P_{0.05} (n = 5, a = 0.05) at 1:1 scale ----------------
    a_val = 0.05
    xlim_b = (-0.52, 0.62)
    ylim_b = (0.0, 2.38)
    ps.setup_geometric_axes(ax_b, xlim_b, ylim_b)

    for y_h in (0.5, 1.0, 2.0):
        ax_b.plot(xlim_b, [y_h, y_h], color=ps.AUX_GRAY, lw=0.45, dashes=ps.DASH_AUX, zorder=1)

    A1 = complex(0.0, 1.0)
    A2 = complex(a_val, 1.0)
    A3 = complex(2.0 * a_val, 1.0)
    A4 = complex(2.0 * a_val, 2.0)
    A5 = complex(0.0, 2.0)
    pa_verts = [A1, A2, A3, A4, A5]

    # Two child tiles T^{-1}(P_a) and T^{-1}S_a(P_a) on y in [0.5, 1.0]
    for idx_c, shift_c in enumerate((0.0, a_val)):
        c_verts = [0.5 * v + shift_c for v in pa_verts]
        c_pts = ps.polygon_boundary_uhp(c_verts, pts_per_edge=40)
        ps.fill_complex_region(
            ax_b,
            c_pts,
            facecolor=ps.FILL_APRICOT if idx_c == 0 else ps.FILL_GREEN,
            zorder=2,
        )
        ax_b.plot(c_pts.real, c_pts.imag, color=ps.MUTED_GRAY, lw=0.50, zorder=3)

    pa_pts = ps.polygon_boundary_uhp(pa_verts, pts_per_edge=60)
    ps.assert_complete_in_viewport(pa_pts, xlim_b, ylim_b, margin_x=0.20, margin_y_top=0.20, name="F6b P_{0.05}")
    ps.fill_complex_region(ax_b, pa_pts, facecolor=ps.FILL_BLUE, zorder=4)

    # Vertical uncolored sides (charcoal), 1 blue top arc, 2 red bottom arcs
    ax_b.plot([0.0, 0.0], [1.0, 2.0], color=ps.CHARCOAL, lw=0.95, zorder=5)
    ax_b.plot([2.0 * a_val, 2.0 * a_val], [1.0, 2.0], color=ps.CHARCOAL, lw=0.95, zorder=5)
    top_arc = ps.uhp_geodesic_segment(A5, A4, n_pts=50)
    bot_arc1 = ps.uhp_geodesic_segment(A1, A2, n_pts=50)
    bot_arc2 = ps.uhp_geodesic_segment(A2, A3, n_pts=50)
    ax_b.plot(top_arc.real, top_arc.imag, color=ps.BLUE, lw=ps.LW_EMPH + 0.2, zorder=7)
    ax_b.plot(bot_arc1.real, bot_arc1.imag, color=ps.RED, lw=ps.LW_EMPH + 0.2, zorder=7)
    ax_b.plot(bot_arc2.real, bot_arc2.imag, color=ps.RED, lw=ps.LW_EMPH + 0.2, zorder=7)

    ps.draw_uhp_boundary(
        ax_b,
        xlim_b,
        ticks=[(-0.4, r"$-0.4$"), (0.0, r"$0$"), (0.4, r"$0.4$")],
        show_label=False,
    )
    ps.label_text(ax_b, 0.59, 0.08, r"$\partial\mathbb{H}$", color=ps.BOUNDARY_INK, ha="right", va="bottom")

    ps.label_text(ax_b, 0.05, 2.18, r"1 blue ($A_5 A_4$)", color=ps.BLUE, fontsize=8.9)
    ps.label_text(ax_b, -0.26, 1.50, r"$\ell_2\!=\!\ln 2$", color=ps.CHARCOAL, fontsize=8.8)
    ps.label_text(ax_b, 0.36, 1.50, r"$P_{0.05}$", color=ps.BOUNDARY_INK, fontsize=9.4)
    ps.label_text(ax_b, 0.05, 0.24, r"$\ell_1 < \ell_2/5$", color=ps.RED, fontsize=8.9)

    # True-proportion zoom callout around bottom boundary [A1, A2, A3]
    zx0, zx1 = -0.025, 0.125
    zy0, zy1 = 0.915, 1.085
    ax_z.set_xlim(zx0, zx1)
    ax_z.set_ylim(zy0, zy1)
    ax_z.set_aspect("equal", adjustable="box")
    ax_z.set_xticks([])
    ax_z.set_yticks([])
    for sp in ax_z.spines.values():
        sp.set_edgecolor(ps.AUX_GRAY)
        sp.set_linewidth(0.55)

    # Fill mother bottom & two child tops inside zoom box
    mother_zoom_poly = np.concatenate(
        [
            bot_arc1[:-1],
            bot_arc2,
            np.array([complex(0.10, zy1), complex(0.0, zy1)]),
        ]
    )
    child1_zoom_poly = np.concatenate(
        [
            np.array([complex(0.0, zy0), complex(0.05, zy0)]),
            bot_arc1[::-1],
        ]
    )
    child2_zoom_poly = np.concatenate(
        [
            np.array([complex(0.05, zy0), complex(0.10, zy0)]),
            bot_arc2[::-1],
        ]
    )
    ps.fill_complex_region(ax_z, mother_zoom_poly, facecolor=ps.FILL_BLUE, zorder=1)
    ps.fill_complex_region(ax_z, child1_zoom_poly, facecolor=ps.FILL_APRICOT, zorder=1)
    ps.fill_complex_region(ax_z, child2_zoom_poly, facecolor=ps.FILL_GREEN, zorder=1)

    # Vertical edges in zoom
    ax_z.plot([0.0, 0.0], [1.0, zy1], color=ps.CHARCOAL, lw=1.0, zorder=4)
    ax_z.plot([0.10, 0.10], [1.0, zy1], color=ps.CHARCOAL, lw=1.0, zorder=4)
    for xv in (0.0, 0.05, 0.10):
        ax_z.plot([xv, xv], [zy0, 1.0], color=ps.MUTED_GRAY, lw=0.75, zorder=3)

    # Show red mother bottom arcs and adjacent blue child top arcs cleanly (slight normal offset for visibility)
    dy_sep = 0.0020
    ax_z.plot(bot_arc1.real, bot_arc1.imag + dy_sep, color=ps.RED, lw=1.45, zorder=6)
    ax_z.plot(bot_arc2.real, bot_arc2.imag + dy_sep, color=ps.RED, lw=1.45, zorder=6)
    ax_z.plot(bot_arc1.real, bot_arc1.imag - dy_sep, color=ps.BLUE, lw=1.25, dashes=(3.0, 1.6), zorder=6)
    ax_z.plot(bot_arc2.real, bot_arc2.imag - dy_sep, color=ps.BLUE, lw=1.25, dashes=(3.0, 1.6), zorder=6)

    for v_pt in (A1, A2, A3):
        ps.draw_point(ax_z, v_pt, color=ps.BOUNDARY_INK, size=3.2, zorder=8)

    ps.label_text(ax_z, -0.008, 1.018, r"$A_1$", color=ps.BOUNDARY_INK, fontsize=8.8, ha="right")
    ps.label_text(ax_z, 0.050, 1.022, r"$A_2$", color=ps.BOUNDARY_INK, fontsize=8.8)
    ps.label_text(ax_z, 0.108, 1.018, r"$A_3$", color=ps.BOUNDARY_INK, fontsize=8.8, ha="left")
    ps.label_text(ax_z, 0.050, 1.058, "2 red arcs", color=ps.RED, fontsize=8.8)
    ps.label_text(ax_z, 0.050, 0.946, "2 child blue arcs", color=ps.BLUE, fontsize=8.6)

    ax_z.text(
        0.5,
        1.04,
        "Bottom zoom",
        transform=ax_z.transAxes,
        ha="center",
        va="bottom",
        fontsize=ps.FONT_SMALL,
        fontweight="bold",
        color=ps.CHARCOAL,
    )
    ax_z.text(
        0.5,
        -0.06,
        r"$(n\!-\!3)M = M$ clash",
        transform=ax_z.transAxes,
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
    ax_b.add_patch(rect)
    conn = ConnectionPatch(
        xyA=(zx1, 1.0),
        coordsA=ax_b.transData,
        xyB=(zx0, 1.0),
        coordsB=ax_z.transData,
        color=ps.AUX_GRAY,
        lw=0.50,
        linestyle="--",
    )
    fig.add_artist(conn)

    pdf_out = out_dir / "fig_ch3_penrose_imbalance.pdf"
    png_out = (preview_dir / "F6_preview.png") if preview_dir else None
    ps.save_figure(fig, pdf_out, png_out)
    print(f"[OK] Saved F6 -> {pdf_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Chapter 3 vector PDF figures F4--F6.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()

    make_f4_compact_quotient(args.out_dir, args.preview_dir)
    make_f5_paper_roadmap(args.out_dir, args.preview_dir)
    make_f6_penrose_imbalance(args.out_dir, args.preview_dir)


if __name__ == "__main__":
    main()
