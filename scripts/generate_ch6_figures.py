"""Generate Chapter 6 vector figures F19--F22 (Theorem 4 contrast) at 1:1 textwidth scale.

All geometry is imported from verify_ch6_thm4_contrast.py (V1--V6 PASS), so every coordinate,
patch and deformation shown here is the verified one:
  F19 fig_ch6_triangle_rhombus.pdf   -- rhombus Q / isosceles P in D, Phi^{-1}(Q) in H, 13-rhombus star
  F20 fig_ch6_layer_growth.pdf       -- Omega_2, Omega_3, Omega_4 for n = 4, gamma = 0.5
  F21 fig_ch6_deformation.pdf        -- four-bar deformation Q' -> Q (n = 5, theta = 0.383) + excess curve
  F22 fig_ch6_disk_comparison.pdf    -- Omega_3 (n = 5) of Theorem 4 vs. Theorem 5 tiling (n = 5, a = 1)

Command: python scripts/generate_ch6_figures.py [--preview DIR]
"""

from __future__ import annotations

import argparse
import cmath
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_style as ps  # noqa: E402
import verify_ch6_thm4_contrast as v6  # noqa: E402

DEFAULT_OUT_DIR = SCRIPT_DIR.parent / "figures"

RING_FILLS = (ps.FILL_PURPLE, ps.FILL_BLUE, ps.FILL_APRICOT, ps.FILL_GREEN)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def disk_poly(verts: list[complex], pts: int = 40) -> np.ndarray:
    chunks = []
    n = len(verts)
    for i in range(n):
        seg = ps.disk_geodesic_segment(verts[i], verts[(i + 1) % n], n_pts=pts)
        chunks.append(seg[:-1])
    chunks.append(np.array([verts[0]]))
    return np.concatenate(chunks)


def disk_tangent(p: complex, q: complex) -> complex:
    """Unit Euclidean tangent at p of the geodesic p -> q in D (Mobius chart has real derivative)."""
    u = v6.disk_to_origin(p, q)
    return u / abs(u)


def draw_tiles(ax, tiles, *, fill_of, lw_base=0.5, min_span=0.0035, outline=True, zorder=2):
    for t in tiles:
        pos = t["pos"]
        xs = [w.real for w in pos]
        ys = [w.imag for w in pos]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        if span < min_span:
            poly = np.array(pos + [pos[0]])
            ps.fill_complex_region(ax, poly, facecolor=fill_of(t), edgecolor=fill_of(t), lw=0.2, zorder=zorder)
            continue
        pts = 28 if span > 0.2 else (12 if span > 0.05 else 5)
        poly = disk_poly(pos, pts)
        ps.fill_complex_region(ax, poly, facecolor=fill_of(t), zorder=zorder)
        if outline:
            lw = ps.adaptive_lw(span * 110.0, base_lw=lw_base, min_lw=0.10, ref_span_pt=26.0)
            ax.plot(poly.real, poly.imag, color=ps.CHARCOAL, lw=lw, zorder=zorder + 1)


def boundary_curve(bnd) -> np.ndarray:
    verts = [v.pos for v in bnd]
    if len(verts) > 3000:
        return np.array(verts + [verts[0]])
    return disk_poly(verts, 10)


def grow_n4(rounds: int):
    verts_q, beta, h1, h2, ell = v6.build_rhombus_disk(0.5)
    patch = v6.grow_proposition2_patch(verts_q, [0, 1, 0, 1], [7, 6], [0.5, 2.0 * beta], rounds=rounds)
    return patch


def grow_n5(rounds: int):
    _, W, _, _, _ = v6.solve_deformed_ngon(5, 0.383)
    angs = [v6.disk_angle_at(W[j], W[(j - 1) % 5], W[(j + 1) % 5]) for j in range(5)]
    return v6.grow_proposition2_patch(W, list(range(5)), [4, 3, 3, 3, 3], angs, rounds=rounds)


# ---------------------------------------------------------------------------
# F19
# ---------------------------------------------------------------------------
def make_f19(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    gamma = 0.5
    verts, beta, h1, h2, ell = v6.build_rhombus_disk(gamma)
    A1, A2, A3, A4 = verts
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 7.15))
    ax_a = fig.add_axes([0.025, 0.530, 0.520, 0.435])
    ax_b = fig.add_axes([0.600, 0.540, 0.375, 0.420])
    ax_c = fig.add_axes([0.140, 0.068, 0.720, 0.445])
    fig.text(0.020, 0.962, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.560, 0.962, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.495, "(c)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    leg_handles = [
        Patch(facecolor=ps.FILL_BLUE, edgecolor=ps.CHARCOAL, lw=0.6, label=r"Isosceles $P$ ($\gamma$-sector)"),
        Patch(facecolor=ps.FILL_APRICOT, edgecolor=ps.CHARCOAL, lw=0.6, label=r"Mirror copy ($2\beta$-sector)"),
        Line2D([0], [0], color=ps.RED, lw=1.1, label=r"Diagonal $A_2 A_4$ ($|z|=1$ in $\mathbb{H}$)"),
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

    # ---- (a) Q in D split into P and mirror copy
    ps.setup_geometric_axes(ax_a, (-1.09, 1.09), (-1.09, 1.09))
    tri_p = disk_poly([A1, A2, A4], 80)
    tri_m = disk_poly([A3, A4, A2], 80)
    ps.fill_complex_region(ax_a, tri_p, facecolor=ps.FILL_BLUE, zorder=2)
    ps.fill_complex_region(ax_a, tri_m, facecolor=ps.FILL_APRICOT, zorder=2)
    q_poly = disk_poly(verts, 80)
    ax_a.plot(q_poly.real, q_poly.imag, color=ps.CHARCOAL, lw=ps.LW_EMPH, zorder=5)
    ax_a.plot([A2.real, A4.real], [A2.imag, A4.imag], color=ps.RED, lw=0.9, zorder=5)
    ax_a.plot([A1.real, A3.real], [A1.imag, A3.imag], color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DASH_AUX, zorder=4)
    ps.draw_disk_boundary(ax_a, label_angle_deg=40.0)
    for p, q1, q2, lab, rad in (
        (A1, A2, A4, r"$\gamma$", 0.17),
        (A2, A1, A4, r"$\beta$", 0.13),
        (A4, A1, A2, r"$\beta$", 0.13),
        (A3, A2, A4, r"$\gamma$", 0.17),
    ):
        ps.draw_angle_sector(ax_a, p, disk_tangent(p, q1), disk_tangent(p, q2), rad,
                             fill_color=ps.BG_WHITE, edge_color=ps.CHARCOAL, lw=0.55,
                             label=lab, label_scale=1.85, fontsize=9.2)
    for p, lab, off in ((A1, "$A_1$", -0.13), (A3, "$A_3$", 0.13)):
        ps.label_text(ax_a, p.real + off, p.imag, lab, fontsize=9.4)
    ps.label_text(ax_a, A2.real, A2.imag - 0.12, "$A_2$", fontsize=9.4)
    ps.label_text(ax_a, A4.real, A4.imag + 0.12, "$A_4$", fontsize=9.4)
    for p in verts:
        ps.draw_point(ax_a, p, size=2.8)
    ps.draw_point(ax_a, 0j, color=ps.AUX_GRAY, size=2.2)
    ps.label_text(ax_a, -0.16, 0.20, "$P$", color=ps.BLUE, fontsize=10.2)
    ps.label_text(ax_a, 0.33, 0.19, r"$\ell$", fontsize=9.4)
    ps.label_text(ax_a, 0.11, -0.42, r"$2h_2$", color=ps.RED, fontsize=9.0)
    ps.label_text(ax_a, -0.92, 0.92, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)

    # ---- (b) Phi^{-1}(Q) in H
    xlim_b, ylim_b = (-1.45, 1.45), (0.0, 8.35)
    ps.setup_geometric_axes(ax_b, xlim_b, ylim_b)
    ax_b.set_aspect("auto")
    vh = [complex(ps.cayley_inv(w)) for w in verts]
    poly_h = ps.polygon_boundary_uhp(vh, pts_per_edge=200)
    ps.assert_complete_in_viewport(poly_h, xlim_b, ylim_b, margin_x=0.05, margin_y_top=0.1, name="F19 Q in H")
    ps.fill_complex_region(ax_b, poly_h, facecolor=ps.FILL_LIGHT_GRAY, zorder=2)
    ax_b.plot(poly_h.real, poly_h.imag, color=ps.CHARCOAL, lw=ps.LW_EMPH, zorder=5)
    th = np.linspace(0, math.pi, 200)
    ax_b.plot(np.cos(th), np.sin(th), color=ps.RED, lw=0.8, zorder=4)
    ax_b.plot([0, 0], [0, 8.2], color=ps.AUX_GRAY, lw=ps.LW_AUX, dashes=ps.DASH_AUX, zorder=3)
    ps.draw_uhp_boundary(ax_b, xlim_b, show_label=False)
    for p in vh:
        ps.draw_point(ax_b, p, size=2.4)
    ps.draw_point(ax_b, 1j, color=ps.AUX_GRAY, size=2.0)
    ps.label_text(ax_b, 0.0, vh[0].imag + 0.36, "$A_1$", fontsize=8.8)
    ps.label_text(ax_b, 0.15, vh[2].imag, "$A_3$", fontsize=8.8, ha="left")
    ps.label_text(ax_b, vh[1].real + 0.10, vh[1].imag + 0.75, "$A_2$", fontsize=8.8, ha="left")
    ps.label_text(ax_b, vh[3].real - 0.10, vh[3].imag + 0.75, "$A_4$", fontsize=8.8, ha="right")
    ps.label_text(ax_b, -0.22, 1.28, "$i$", fontsize=8.8, color=ps.AUX_GRAY)
    ps.label_text(ax_b, -1.2, 7.8, r"$\mathbb{H}$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_b, 0.62, 1.38, r"$|z|\!=\!1$", fontsize=8.4, color=ps.RED)

    # ---- (c) 13-rhombus vertex star (19 triangles)
    ps.setup_geometric_axes(ax_c, (-1.09, 1.09), (-1.09, 1.09))
    order = v6.corner_order_interleaved([7, 6])
    ang = math.pi / 2.0
    for t_type in order:
        c = 0 if t_type == 0 else 1
        iso = v6.disk_isometry_mapping_ray(verts[c], verts[(c + 1) % 4], 0j, cmath.exp(1j * ang))
        pos = [iso(p) for p in verts]
        poly = disk_poly(pos, 50)
        ps.fill_complex_region(ax_c, poly, facecolor=ps.FILL_BLUE if t_type == 0 else ps.FILL_APRICOT, zorder=2)
        ax_c.plot(poly.real, poly.imag, color=ps.CHARCOAL, lw=0.55, zorder=4)
        diag = ps.disk_geodesic_segment(pos[1], pos[3], n_pts=50)
        ax_c.plot(diag.real, diag.imag, color=ps.AUX_GRAY, lw=0.45, dashes=(2.0, 1.6), zorder=3)
        ang += gamma if t_type == 0 else 2.0 * beta
    assert abs(ang - math.pi / 2.0 - 2.0 * math.pi) < 1e-12
    ps.draw_disk_boundary(ax_c, label_angle_deg=40.0)
    ps.draw_point(ax_c, 0j, color=ps.RED, size=3.0)
    ps.label_text(ax_c, -0.95, 0.95, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)

    ps.save_figure(fig, out_dir / "fig_ch6_triangle_rhombus.pdf",
                   (preview_dir / "F19.png") if preview_dir else None)
    print("[OK] F19")


# ---------------------------------------------------------------------------
# F20
# ---------------------------------------------------------------------------
def make_f20(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    patch = grow_n4(3)
    rec = v6.exact_patch_recurrence(4, 13, 4)
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 7.35))
    panel_boxes = [
        (0.020, 0.545, 0.460, 0.375, 0.250, 0.525, 0.500, 0.020, 0.910),
        (0.520, 0.545, 0.460, 0.375, 0.750, 0.525, 0.500, 0.520, 0.910),
        (0.140, 0.072, 0.720, 0.405, 0.500, 0.044, 0.014, 0.020, 0.462),
    ]

    leg_handles = [
        Patch(facecolor=RING_FILLS[0], edgecolor=ps.RED, lw=1.0, label=r"Initial $\Omega_1$"),
        Patch(facecolor=RING_FILLS[1], edgecolor=ps.CHARCOAL, lw=0.6, label=r"Round $2$"),
        Patch(facecolor=RING_FILLS[2], edgecolor=ps.CHARCOAL, lw=0.6, label=r"Round $3$"),
        Patch(facecolor=RING_FILLS[3], edgecolor=ps.CHARCOAL, lw=0.6, label=r"Round $4$"),
        Line2D([0], [0], color=ps.BLUE, lw=1.2, label=r"Boundary $\partial\Omega_r$"),
    ]
    leg = fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.996),
        ncol=5,
        fontsize=8.6,
        handlelength=1.4,
        columnspacing=0.95,
    )
    ps.style_legend(leg)

    def fmt(x: int) -> str:
        return f"{x:,}".replace(",", r"\,")

    # Recentering isometry for panel (c): move a boundary vertex of Omega_2 to the origin
    piv = patch.bnds[1][len(patch.bnds[1]) // 8].pos
    for idx, r_show in enumerate((2, 3, 4)):
        bx, by, bw, bh, cx_lbl, y_title, y_stat, tx, ty = panel_boxes[idx]
        ax = fig.add_axes([bx, by, bw, bh])
        ps.setup_geometric_axes(ax, (-1.07, 1.07), (-1.07, 1.07))
        recentre = idx == 2
        f_map = (lambda z: v6.disk_to_origin(piv, z)) if recentre else (lambda z: z)
        tiles = [{"pos": [f_map(p) for p in t["pos"]], "ring": t["ring"]}
                 for t in patch.tiles if t["ring"] <= r_show - 1]
        draw_tiles(ax, tiles, fill_of=lambda t: RING_FILLS[t["ring"]], lw_base=0.45,
                   outline=True, min_span=0.004)
        bnd_ids = (1, 2) if recentre else (r_show - 1,)
        for b_id in bnd_ids:
            if recentre and b_id == 2:
                pts = [f_map(v.pos) for v in patch.bnds[b_id]]
                bc = np.array(pts + [pts[0]])
            else:
                bc = disk_poly([f_map(v.pos) for v in patch.bnds[b_id]], 10)
            ax.plot(bc.real, bc.imag, color=ps.BLUE, lw=1.0, zorder=6)
        mother = disk_poly([f_map(p) for p in patch.tiles[0]["pos"]], 60)
        ax.plot(mother.real, mother.imag, color=ps.RED, lw=1.0, zorder=7)
        ps.draw_disk_boundary(ax, show_label=(idx == 0), label_angle_deg=42.0)
        M, V, B = rec[r_show - 1]
        if recentre:
            ps.draw_point(ax, 0j, color=ps.RED, size=3.0, zorder=9)
            fig.text(cx_lbl, y_title, r"$\Omega_4$ re-centered at $\partial\Omega_2$",
                     ha="center", fontsize=9.6)
        else:
            fig.text(cx_lbl, y_title, rf"$\Omega_{r_show}$", ha="center", fontsize=ps.FONT_LABEL)
        fig.text(cx_lbl, y_stat,
                 rf"$M_{r_show}={fmt(M)},\ V_{r_show}={fmt(V)},\ B_{r_show}={fmt(B)}$",
                 ha="center", fontsize=8.9)
        fig.text(tx, ty, f"({'abc'[idx]})", fontsize=ps.FONT_PANEL, fontweight="bold",
                 color=ps.BOUNDARY_INK)
    ps.save_figure(fig, out_dir / "fig_ch6_layer_growth.pdf", (preview_dir / "F20.png") if preview_dir else None)
    print("[OK] F20")


# ---------------------------------------------------------------------------
# F21
# ---------------------------------------------------------------------------
def make_f21(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    n, theta = 5, 0.383
    V0, W, ell, phi0, phi_star = v6.solve_deformed_ngon(n, theta)
    A2, A5 = V0[1], V0[4]
    u_dir = v6.disk_to_origin(A2, A5)
    u_dir /= abs(u_dir)
    sgn = 1.0 if (v6.disk_to_origin(A2, V0[2]) / u_dir).imag >= 0.0 else -1.0
    diag = v6.d_disk(A2, A5)
    cos_deg = (math.cosh(2 * ell) * math.cosh(diag) - math.cosh(ell)) / (math.sinh(2 * ell) * math.sinh(diag))
    phi_deg = math.acos(max(-1.0, min(1.0, cos_deg)))

    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 7.05))
    ax_a = fig.add_axes([0.140, 0.515, 0.720, 0.455])
    ax_b = fig.add_axes([0.145, 0.125, 0.805, 0.340])
    fig.text(0.020, 0.962, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.468, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    leg_handles = [
        Line2D([0], [0], color=ps.CHARCOAL, lw=0.85, dashes=ps.DASH_AUX, label=r"Regular $Q'$ ($\varphi_0$)"),
        Line2D([0], [0], color=ps.BLUE, lw=ps.LW_EMPH, label=r"Deformed $Q$ ($\varphi_*$)"),
        Line2D([0], [0], color=ps.RED, lw=1.0, label=r"Fold moves $A_3'\!\to\!A_3,\ A_4'\!\to\!A_4$"),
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

    # ---- (a)
    ps.setup_geometric_axes(ax_a, (-1.08, 1.08), (-1.08, 1.08))
    q_poly = disk_poly(W, 120)
    ps.fill_complex_region(ax_a, q_poly, facecolor=ps.FILL_BLUE, zorder=2)
    ax_a.plot(q_poly.real, q_poly.imag, color=ps.BLUE, lw=ps.LW_EMPH, zorder=5)
    qp_poly = disk_poly(V0, 120)
    ax_a.plot(qp_poly.real, qp_poly.imag, color=ps.CHARCOAL, lw=0.7, dashes=ps.DASH_AUX, zorder=4)
    chord = ps.disk_geodesic_segment(A2, A5, n_pts=120)
    ax_a.plot(chord.real, chord.imag, color=ps.AUX_GRAY, lw=0.6, zorder=3)
    for src, dst in ((V0[2], W[2]), (V0[3], W[3])):
        ax_a.add_artist(FancyArrowPatch((src.real, src.imag), (dst.real, dst.imag),
                                        arrowstyle="-|>,head_length=3.2,head_width=1.8",
                                        color=ps.RED, lw=0.8, zorder=8, shrinkA=1.5, shrinkB=1.5))
    ps.draw_disk_boundary(ax_a, label_angle_deg=42.0)
    labels = ["$A_1$", "$A_2$", "$A_3$", "$A_4$", "$A_5$"]
    for j, p in enumerate(W):
        ps.draw_point(ax_a, p, size=2.5, color=ps.BLUE if j in (2, 3) else ps.BOUNDARY_INK)
        d = p / abs(p)
        rot = 1.0
        if j in (2, 3):
            # Put A_3, A_4 labels inside, A_3', A_4' outside
            ps.label_text(ax_a, p.real - 0.16 * d.real, p.imag - 0.16 * d.imag, labels[j], fontsize=9.2, color=ps.BLUE)
        else:
            ps.label_text(ax_a, p.real + 0.13 * d.real * rot, p.imag + 0.13 * d.imag, labels[j], fontsize=9.2)
    for j in (2, 3):
        p = V0[j]
        d = p / abs(p)
        ps.draw_point(ax_a, p, size=2.6, color=ps.CHARCOAL, facecolor=ps.BG_WHITE)
        ps.label_text(ax_a, p.real + 0.15 * d.real, p.imag + 0.15 * d.imag, f"$A_{j + 1}'$", fontsize=9.2)
    ps.draw_angle_sector(ax_a, W[0], disk_tangent(W[0], W[4]), disk_tangent(W[0], W[1]), 0.17,
                         fill_color=ps.FILL_APRICOT, label=r"$\theta$", label_scale=2.3, fontsize=9.2)
    ps.label_text(ax_a, -0.92, 0.92, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)
    ps.label_text(ax_a, 0.0, 0.0, "$Q$", color=ps.BLUE, fontsize=10.4)

    # ---- (b) weighted excess curve
    def excess(phi_val: float) -> float:
        Wt = v6.move_a3_a4_disk(V0, ell, phi_val, sgn)
        angs = [v6.disk_angle_at(Wt[j], Wt[(j - 1) % n], Wt[(j + 1) % n]) for j in range(n)]
        return 4.0 * angs[0] + 3.0 * sum(angs[1:]) - 2.0 * math.pi

    phi_lo = math.radians(6.0)
    grid = np.linspace(phi_lo, phi0, 220)
    vals = np.array([math.degrees(excess(float(p))) for p in grid])
    xg = np.degrees(grid)
    ax_b.plot(xg, vals, color=ps.BLUE, lw=1.35, zorder=4)
    ax_b.axhline(0.0, color=ps.CHARCOAL, lw=0.70, zorder=2)
    ax_b.plot([math.degrees(phi_star)], [0.0], marker="o", ms=4.5, color=ps.RED, zorder=6)
    ax_b.plot([math.degrees(phi0)], [math.degrees(excess(phi0))], marker="o", ms=4.2,
              markerfacecolor=ps.BG_WHITE, markeredgecolor=ps.CHARCOAL, zorder=6)
    ax_b.set_xlim(math.degrees(phi0) + 0.4, 6.0)  # folding inward = decreasing varphi to the right
    ax_b.set_xlabel(r"hinge angle $\varphi$ (degrees, decreasing $\rightarrow$)", fontsize=9.4)
    ax_b.set_ylabel(r"$4\alpha_1 + 3\sum_{j\geq 2}\alpha_j - 2\pi$ (deg)", fontsize=9.2)
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(False)
    ax_b.tick_params(labelsize=8.8, width=0.6, length=3.0)
    ax_b.annotate(r"$\varphi_* \approx %.2f^\circ$" % math.degrees(phi_star),
                  xy=(math.degrees(phi_star), 0.0), xytext=(math.degrees(phi_star) - 0.5, -8.5),
                  fontsize=9.2, color=ps.RED, arrowprops=dict(arrowstyle="-", lw=0.6, color=ps.RED))
    ax_b.annotate(r"$Q'$: $16\theta - 2\pi \approx %.2f^\circ$" % math.degrees(excess(phi0)),
                  xy=(math.degrees(phi0), math.degrees(excess(phi0))),
                  xytext=(math.degrees(phi0) + 0.15, math.degrees(excess(phi0)) + 22.0),
                  fontsize=8.9, color=ps.CHARCOAL, arrowprops=dict(arrowstyle="-", lw=0.6, color=ps.CHARCOAL))
    ps.save_figure(fig, out_dir / "fig_ch6_deformation.pdf", (preview_dir / "F21.png") if preview_dir else None)
    print(f"[OK] F21 (phi0={math.degrees(phi0):.2f}, phi*={math.degrees(phi_star):.2f}, phi_deg={math.degrees(phi_deg):.2f},"
          f" excess(6deg)={math.degrees(excess(phi_lo)):.1f})")


# ---------------------------------------------------------------------------
# F22
# ---------------------------------------------------------------------------
def pa_vertices_uhp(n: int, a: float, scale: float = 1.0, shift_x: float = 0.0) -> list[complex]:
    k = n - 3
    base = [complex((j - 1) * a, 1.0) for j in range(1, n - 1)]
    base.append(complex(k * a, float(k)))
    base.append(complex(0.0, float(k)))
    return [scale * (v + shift_x) for v in base]


def make_f22(out_dir: Path, preview_dir: Path | None) -> None:
    ps.apply_style()
    patch = grow_n5(2)
    fig = plt.figure(figsize=(ps.TEXTWIDTH_IN, 7.45))
    ax_l = fig.add_axes([0.140, 0.530, 0.720, 0.425])
    ax_r = fig.add_axes([0.140, 0.042, 0.720, 0.425])
    fig.text(0.020, 0.962, "(a)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.020, 0.478, "(b)", fontsize=ps.FONT_PANEL, fontweight="bold", color=ps.BOUNDARY_INK)

    ax_l.text(0.5, 1.02, r"Theorem 4: $\Omega_3$ ($2\,871$ tiles)", transform=ax_l.transAxes,
              ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=ps.BOUNDARY_INK)
    ax_r.text(0.5, 1.02, r"Theorem 5: $\{g_{l,m}(P_1)\}$ ($a = 1$)", transform=ax_r.transAxes,
              ha="center", va="bottom", fontsize=10.0, fontweight="bold", color=ps.BOUNDARY_INK)
    fig.text(0.50, 0.506, "Radially isotropic toward all of $\\partial\\mathbb{D}$", ha="center", fontsize=9.2, color=ps.CHARCOAL)
    fig.text(0.50, 0.012, "Horocyclic bands funneling to $\\zeta = 1$", ha="center", fontsize=9.2, color=ps.CHARCOAL)

    ps.setup_geometric_axes(ax_l, (-1.08, 1.08), (-1.08, 1.08))
    draw_tiles(ax_l, patch.tiles, fill_of=lambda t: RING_FILLS[t["ring"]], lw_base=0.5, min_span=0.004)
    mother = disk_poly(patch.tiles[0]["pos"], 60)
    ax_l.plot(mother.real, mother.imag, color=ps.RED, lw=1.1, zorder=7)
    ps.draw_disk_boundary(ax_l, label_angle_deg=42.0)
    ps.label_text(ax_l, -0.97, 0.97, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)

    ps.setup_geometric_axes(ax_r, (-1.08, 1.14), (-1.08, 1.08))
    n_val, a_val, k_val = 5, 1.0, 2
    for l_val in range(-7, 7):
        sc = float(k_val) ** l_val
        w_tile = sc * k_val * a_val
        x_cut = max(12.0, 180.0 * max(1.0, sc))
        m_max = min(450, int(math.ceil(x_cut / w_tile)))
        f_col = ps.LAYER_FILLS[l_val % 4]
        for m_val in range(-m_max, m_max):
            vu = pa_vertices_uhp(n_val, a_val, scale=sc, shift_x=m_val * k_val * a_val)
            vd = [complex(ps.cayley(z)) for z in vu]
            xs = [w.real for w in vd]
            ys = [w.imag for w in vd]
            span = max(max(xs) - min(xs), max(ys) - min(ys))
            if span < 0.0065:
                continue
            pts = 36 if span > 0.18 else (16 if span > 0.04 else 8)
            poly = disk_poly(vd, pts)
            ps.fill_complex_region(ax_r, poly, facecolor=f_col, zorder=2)
            ax_r.plot(poly.real, poly.imag, color=ps.CHARCOAL,
                      lw=ps.adaptive_lw(span * 115.0, base_lw=0.55, min_lw=0.14, ref_span_pt=24.0), zorder=3)
    mother_d = disk_poly([complex(ps.cayley(z)) for z in pa_vertices_uhp(n_val, a_val)], 48)
    ax_r.plot(mother_d.real, mother_d.imag, color=ps.RED, lw=1.1, zorder=7)
    ps.draw_disk_boundary(ax_r, show_label=False)
    ps.draw_point(ax_r, complex(1.0, 0.0), color=ps.RED, facecolor=ps.BG_WHITE, size=3.5, lw=0.95, zorder=9)
    ps.label_text(ax_r, 1.05, -0.09, r"$\zeta\!=\!1$", color=ps.RED, fontsize=9.2, ha="left")
    ps.label_text(ax_r, -0.94, 0.94, r"$\mathbb{D}$", color=ps.BOUNDARY_INK)
    ps.save_figure(fig, out_dir / "fig_ch6_disk_comparison.pdf", (preview_dir / "F22.png") if preview_dir else None)
    print("[OK] F22")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--preview", default=None)
    ap.add_argument("--only", default="19,20,21,22")
    args = ap.parse_args()
    out_dir = Path(args.out)
    prev = Path(args.preview) if args.preview else None
    todo = set(args.only.split(","))
    if "19" in todo:
        make_f19(out_dir, prev)
    if "20" in todo:
        make_f20(out_dir, prev)
    if "21" in todo:
        make_f21(out_dir, prev)
    if "22" in todo:
        make_f22(out_dir, prev)


if __name__ == "__main__":
    main()
