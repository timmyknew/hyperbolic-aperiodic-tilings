"""Shared textbook vector plotting style and hyperbolic geometry primitives for the FYP thesis.

Implements the unified illustration specification across Figures F1--F23:
  - Pure white background, flat fills only (no gradients, shadows, textures, or decorative frames).
  - Ordinary tile boundaries / vertical edges in charcoal (#2B2B2B, ~0.6 pt);
    highlighted main object / mother tile in emphasized stroke (~1.2 pt);
    auxiliary circles, radii, and reference heights in fine gray dashed lines (~0.5 pt).
  - Edge-pairing palette: top arc in deep blue (#1F4E9C), bottom arcs in crimson (#C8102E),
    vertical edges in charcoal (#2B2B2B), with direct text/symbol labels for grayscale readability.
  - Layer fills: pastel blue (#DBE7F5), apricot (#F6E3C6), green (#D9ECDC), purple (#ECDCEF).
  - Typography: Times New Roman for English text and STIX ('stix') for Unicode-clean LaTeX math,
    sized 1:1 to xmumthesis textwidth = 6.0 in (labels 9--10 pt, no post-scaling distortion).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Wedge
import numpy as np

# ---------------------------------------------------------------------------
# Physical print dimensions (matched 1:1 to xmumthesis.cls \textwidth = 6.0in)
# ---------------------------------------------------------------------------
TEXTWIDTH_IN: float = 6.0

# ---------------------------------------------------------------------------
# Unified textbook color palette (aligned with Theorem 4/5 HTML light mode)
# ---------------------------------------------------------------------------
BG_WHITE: str = "#FFFFFF"
BOUNDARY_INK: str = "#18202B"   # Ideal boundaries \partial\mathbb{H} and \partial\mathbb{D}
CHARCOAL: str = "#2B2B2B"       # Ordinary tile boundaries, vertical sides, standard ink
AUX_GRAY: str = "#6E7785"       # Auxiliary circles, radii, reference heights (dashed)
MUTED_GRAY: str = "#9BA4B2"     # De-emphasized context objects / secondary grid lines
OUTSIDE_TINT: str = "#F4F6F9"   # Subtle exterior indication outside ideal boundary if needed

BLUE: str = "#1F4E9C"           # Top arc in edge pairing / primary highlighted object
RED: str = "#C8102E"            # Bottom arcs in edge pairing / primary contrast object
GREEN: str = "#2B7A4B"          # Secondary geometric contrast (e.g., ultraparallel / third class)
AMBER: str = "#B87800"          # Warm accent annotation

# Flat layer & sector fills (pure flat colors, zero alpha compositing artifacts in PDF)
FILL_BLUE: str = "#DBE7F5"      # Layer 0 / primary region fill
FILL_APRICOT: str = "#F6E3C6"   # Layer 1 / angle sector highlight
FILL_GREEN: str = "#D9ECDC"     # Layer 2 / secondary region fill
FILL_PURPLE: str = "#ECDCEF"    # Layer 3 / tertiary region fill
FILL_LIGHT_GRAY: str = "#EEF1F5"

LAYER_FILLS: tuple[str, ...] = (FILL_BLUE, FILL_APRICOT, FILL_GREEN, FILL_PURPLE)

# ---------------------------------------------------------------------------
# Stroke weights & dash patterns (in points at 1:1 print scale)
# ---------------------------------------------------------------------------
LW_AUX: float = 0.55            # Auxiliary dashed circles, radii, reference horocycles
LW_NORMAL: float = 0.65         # Ordinary tile outlines & background geodesics
LW_BOUNDARY: float = 0.95       # Ideal boundary \partial\mathbb{H}, \partial\mathbb{D}
LW_EMPH: float = 1.35           # Featured geometric object / mother tile outline

DASH_AUX: tuple[float, float] = (3.6, 2.2)
DASH_ULTRA: tuple[float, float] = (5.0, 2.5)
DOTTED_AUX: tuple[float, float] = (1.4, 1.9)

# ---------------------------------------------------------------------------
# Font sizes (1:1 at 6.0 in width, harmonized with 12 pt thesis body text)
# ---------------------------------------------------------------------------
FONT_PANEL: float = 11.0        # Panel tags (a), (b)
FONT_LABEL: float = 10.2        # Primary geometric & math labels
FONT_SMALL: float = 9.2         # Secondary coordinate ticks / legend entries / compact callouts


def apply_style() -> None:
    """Configure Matplotlib rcParams for modern mathematical textbook vector output."""
    mpl.rcParams.update(
        {
            "figure.facecolor": BG_WHITE,
            "axes.facecolor": BG_WHITE,
            "savefig.facecolor": BG_WHITE,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "font.size": FONT_LABEL,
            "mathtext.fontset": "stix",  # Times-matched Unicode math (avoids legacy CM Type 1 CMap garbling)
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": LW_NORMAL,
            "xtick.labelsize": FONT_SMALL,
            "ytick.labelsize": FONT_SMALL,
            "lines.linewidth": LW_NORMAL,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "pdf.fonttype": 42,        # Embed TrueType fonts cleanly in PDF
            "ps.fonttype": 42,
        }
    )


def adaptive_lw(
    euclid_span_pt: float,
    base_lw: float = LW_NORMAL,
    min_lw: float = 0.18,
    ref_span_pt: float = 24.0,
) -> float:
    """Smoothly attenuate stroke width for tiny tiles crowding near \\partial\\mathbb{D}."""
    if euclid_span_pt >= ref_span_pt:
        return base_lw
    ratio = max(0.0, euclid_span_pt / ref_span_pt)
    return max(min_lw, min_lw + (base_lw - min_lw) * math.sqrt(ratio))


# ---------------------------------------------------------------------------
# Exact hyperbolic geometry & dual-model curve builders
# ---------------------------------------------------------------------------
def cayley(z: complex | np.ndarray) -> complex | np.ndarray:
    """Cayley conformal isometry Phi: H -> D, Phi(z) = (z - i)/(z + i)."""
    return (z - 1j) / (z + 1j)


def cayley_inv(w: complex | np.ndarray) -> complex | np.ndarray:
    """Inverse Cayley isometry Phi^{-1}: D -> H, Phi^{-1}(w) = i*(1 + w)/(1 - w)."""
    return 1j * (1.0 + w) / (1.0 - w)


def uhp_circle_params(z1: complex, z2: complex) -> tuple[float, float] | None:
    """Return (x0, rho) of the orthogonal semicircle through z1, z2 in H, or None if vertical."""
    dx = z1.real - z2.real
    if abs(dx) < 1e-11:
        return None
    x0 = ((z1.real ** 2 + z1.imag ** 2) - (z2.real ** 2 + z2.imag ** 2)) / (2.0 * dx)
    rho = abs(z1 - x0)
    return x0, rho


def uhp_geodesic_segment(z1: complex, z2: complex, n_pts: int = 200) -> np.ndarray:
    """Sample exact points along the unique hyperbolic geodesic segment [z1, z2] in H."""
    params = uhp_circle_params(z1, z2)
    if params is None:
        return z1.real + 1j * np.linspace(z1.imag, z2.imag, n_pts)
    x0, rho = params
    t1 = math.atan2(z1.imag, z1.real - x0)
    t2 = math.atan2(z2.imag, z2.real - x0)
    return x0 + rho * np.exp(1j * np.linspace(t1, t2, n_pts))


def uhp_complete_geodesic(
    *,
    x0: float | None = None,
    rho: float | None = None,
    x_vert: float | None = None,
    y_min: float = 0.0,
    y_max: float = 4.0,
    n_pts: int = 256,
) -> np.ndarray:
    """Sample a complete geodesic in H: either vertical ray x = x_vert or semicircle |z - x0| = rho."""
    if x_vert is not None:
        return x_vert + 1j * np.linspace(y_min, y_max, n_pts)
    assert x0 is not None and rho is not None and rho > 0.0
    return x0 + rho * np.exp(1j * np.linspace(0.0, math.pi, n_pts))


def disk_circle_params(w1: complex, w2: complex) -> tuple[complex, float] | None:
    """Return (center, radius) of the circle orthogonal to |w|=1 through w1, w2, or None if diameter."""
    det = 2.0 * (w1.real * w2.imag - w2.real * w1.imag)
    if abs(det) < 1e-11:
        return None
    rhs1 = abs(w1) ** 2 + 1.0
    rhs2 = abs(w2) ** 2 + 1.0
    cx = (rhs1 * w2.imag - rhs2 * w1.imag) / (det / 2.0) / 2.0
    cy = (w1.real * rhs2 - w2.real * rhs1) / (det / 2.0) / 2.0
    c = complex(cx, cy)
    r_sq = max(0.0, abs(c) ** 2 - 1.0)
    return c, math.sqrt(r_sq)


def disk_geodesic_segment(w1: complex, w2: complex, n_pts: int = 200) -> np.ndarray:
    """Sample exact points along the hyperbolic geodesic segment [w1, w2] in D (or ideal closure)."""
    params = disk_circle_params(w1, w2)
    if params is None:
        return np.linspace(w1, w2, n_pts)
    c, r = params
    t1 = math.atan2(w1.imag - c.imag, w1.real - c.real)
    t2 = math.atan2(w2.imag - c.imag, w2.real - c.real)
    dt = (t2 - t1 + math.pi) % (2.0 * math.pi) - math.pi
    return c + r * np.exp(1j * np.linspace(t1, t1 + dt, n_pts))


def disk_complete_geodesic(w1: complex, w2: complex, n_pts: int = 256) -> np.ndarray:
    """Sample the complete geodesic in D passing through distinct points w1, w2 in D union partial D."""
    params = disk_circle_params(w1, w2)
    if params is None:
        direction = w2 - w1
        u = direction / abs(direction)
        return np.linspace(-u, u, n_pts)
    c, r = params
    theta0 = math.atan2(-c.imag, -c.real)
    alpha = math.asin(min(1.0, 1.0 / abs(c)))
    return c + r * np.exp(1j * np.linspace(theta0 - alpha, theta0 + alpha, n_pts))


def polygon_boundary_uhp(vertices: Iterable[complex], pts_per_edge: int = 120) -> np.ndarray:
    """Build closed Euclidean polyline approximating exact geodesic edges of a polygon in H."""
    verts = list(vertices)
    chunks = []
    n = len(verts)
    for idx in range(n):
        seg = uhp_geodesic_segment(verts[idx], verts[(idx + 1) % n], n_pts=pts_per_edge)
        chunks.append(seg[:-1] if idx < n - 1 else seg)
    return np.concatenate(chunks)


# ---------------------------------------------------------------------------
# Textbook Axes & Annotation Helpers
# ---------------------------------------------------------------------------
def setup_geometric_axes(
    ax: plt.Axes,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    """Lock 1:1 conformal aspect ratio and hide decorative Matplotlib box spines."""
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_uhp_boundary(
    ax: plt.Axes,
    xlim: tuple[float, float],
    ticks: Iterable[tuple[float, str]] = (),
    show_label: bool = True,
    label_pos: tuple[float, float] | None = None,
) -> None:
    """Draw the ideal boundary Im(z) = 0 in H with optional clean textbook coordinate ticks."""
    ax.plot(
        [xlim[0], xlim[1]],
        [0.0, 0.0],
        color=BOUNDARY_INK,
        lw=LW_BOUNDARY,
        solid_capstyle="butt",
        zorder=5,
    )
    tick_h = 0.045 * (ax.get_ylim()[1] - ax.get_ylim()[0]) / 2.2
    for x_val, tick_str in ticks:
        ax.plot([x_val, x_val], [0.0, -tick_h], color=BOUNDARY_INK, lw=0.6, zorder=5, clip_on=False)
        ax.text(
            x_val,
            -2.1 * tick_h,
            tick_str,
            ha="center",
            va="top",
            fontsize=FONT_SMALL,
            color=CHARCOAL,
            clip_on=False,
        )
    if show_label:
        lx, ly = label_pos if label_pos is not None else (xlim[1] - 0.05, 0.09)
        label_text(
            ax,
            lx,
            ly,
            r"$\partial\mathbb{H}$",
            color=BOUNDARY_INK,
            fontsize=FONT_LABEL,
            ha="right",
            va="bottom",
        )


def draw_disk_boundary(
    ax: plt.Axes,
    show_label: bool = True,
    label_angle_deg: float = 48.0,
) -> None:
    """Draw the unit circle ideal boundary |zeta| = 1 of the Poincare disk model D."""
    th = np.linspace(0.0, 2.0 * math.pi, 512)
    ax.plot(np.cos(th), np.sin(th), color=BOUNDARY_INK, lw=LW_BOUNDARY, zorder=5)
    if show_label:
        ang = math.radians(label_angle_deg)
        r_lbl = 1.11
        label_text(
            ax,
            r_lbl * math.cos(ang),
            r_lbl * math.sin(ang),
            r"$\partial\mathbb{D}$",
            color=BOUNDARY_INK,
            fontsize=FONT_LABEL,
            ha="left" if math.cos(ang) >= 0 else "right",
            va="bottom" if math.sin(ang) >= 0 else "top",
        )


def label_text(
    ax: plt.Axes,
    x: float,
    y: float,
    text: str,
    *,
    color: str = CHARCOAL,
    fontsize: float = FONT_LABEL,
    ha: str = "center",
    va: str = "center",
    halo: bool = True,
    halo_width: float = 2.4,
    zorder: int = 9,
    **kwargs,
) -> mpl.text.Text:
    """Place crisp label text with an optional pure-white stroke halo for legibility over lines."""
    txt = ax.text(
        x,
        y,
        text,
        color=color,
        fontsize=fontsize,
        ha=ha,
        va=va,
        zorder=zorder,
        **kwargs,
    )
    if halo:
        txt.set_path_effects([pe.withStroke(linewidth=halo_width, foreground=BG_WHITE)])
    return txt


def panel_label(ax: plt.Axes, text: str, x: float = 0.0, y: float = 1.03) -> None:
    """Place a standardized bold panel identifier such as '(a)' or '(b)' in axes fraction coords."""
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        fontsize=FONT_PANEL,
        fontweight="bold",
        color=BOUNDARY_INK,
        ha="left",
        va="bottom",
        clip_on=False,
    )


def draw_point(
    ax: plt.Axes,
    z: complex,
    *,
    color: str = BOUNDARY_INK,
    facecolor: str | None = None,
    size: float = 3.2,
    lw: float = 0.75,
    zorder: int = 8,
    clip_on: bool = True,
) -> None:
    """Draw a clean vertex or ideal endpoint dot (filled for interior points, open for ideal points)."""
    fc = color if facecolor is None else facecolor
    ax.plot(
        [z.real],
        [z.imag],
        marker="o",
        markersize=size,
        markeredgecolor=color,
        markerfacecolor=fc,
        markeredgewidth=lw,
        linestyle="None",
        zorder=zorder,
        clip_on=clip_on,
    )


def draw_right_angle(
    ax: plt.Axes,
    vertex: complex,
    u1: complex,
    u2: complex,
    size: float,
    *,
    color: str = AUX_GRAY,
    lw: float = LW_AUX,
    zorder: int = 4,
) -> None:
    """Draw an orthogonal right-angle corner marker at vertex spanned by unit vectors u1, u2."""
    u1_n = u1 / abs(u1)
    u2_n = u2 / abs(u2)
    p1 = vertex + size * u1_n
    p12 = vertex + size * (u1_n + u2_n)
    p2 = vertex + size * u2_n
    ax.plot(
        [p1.real, p12.real, p2.real],
        [p1.imag, p12.imag, p2.imag],
        color=color,
        lw=lw,
        zorder=zorder,
    )


def draw_angle_sector(
    ax: plt.Axes,
    vertex: complex,
    u1: complex,
    u2: complex,
    radius: float,
    *,
    fill_color: str = FILL_APRICOT,
    edge_color: str = CHARCOAL,
    lw: float = 0.55,
    label: str | None = None,
    label_scale: float = 1.75,
    label_color: str = CHARCOAL,
    fontsize: float = FONT_LABEL,
    zorder: int = 4,
) -> None:
    """Draw a flat-filled circular angle sector between tangent rays u1 and u2 (shortest < pi sweep)."""
    th1 = math.degrees(math.atan2(u1.imag, u1.real))
    th2 = math.degrees(math.atan2(u2.imag, u2.real))
    diff = (th2 - th1 + 180.0) % 360.0 - 180.0
    if diff >= 0:
        start_deg, end_deg = th1, th1 + diff
        mid_rad = math.radians(th1 + 0.5 * diff)
    else:
        start_deg, end_deg = th1 + diff, th1
        mid_rad = math.radians(th1 + 0.5 * diff)
    wedge = Wedge(
        (vertex.real, vertex.imag),
        radius,
        start_deg,
        end_deg,
        facecolor=fill_color,
        edgecolor=edge_color,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(wedge)
    if label is not None:
        lx = vertex.real + label_scale * radius * math.cos(mid_rad)
        ly = vertex.imag + label_scale * radius * math.sin(mid_rad)
        label_text(ax, lx, ly, label, color=label_color, fontsize=fontsize, zorder=zorder + 5)


def fill_complex_region(
    ax: plt.Axes,
    pts: np.ndarray,
    *,
    facecolor: str = FILL_BLUE,
    edgecolor: str = "none",
    lw: float = 0.0,
    zorder: int = 1,
) -> MplPolygon:
    """Add a flat pure-color polygon patch from a 1D array of complex boundary points."""
    xy = np.column_stack([pts.real, pts.imag])
    poly = MplPolygon(xy, closed=True, facecolor=facecolor, edgecolor=edgecolor, linewidth=lw, zorder=zorder)
    ax.add_patch(poly)
    return poly


def style_legend(
    leg: mpl.legend.Legend,
    *,
    edgecolor: str = "#B8C0CC",
    lw: float = 0.65,
) -> mpl.legend.Legend:
    """Apply clean, high-contrast textbook framing to a Matplotlib legend."""
    frame = leg.get_frame()
    frame.set_facecolor(BG_WHITE)
    frame.set_edgecolor(edgecolor)
    frame.set_linewidth(lw)
    frame.set_alpha(0.96)
    return leg


def save_figure(
    fig: plt.Figure,
    pdf_path: str | Path,
    preview_png_path: str | Path | None = None,
    dpi: int = 300,
) -> None:
    """Export exact 1:1 physical-width vector PDF (and optional high-DPI PNG preview)."""
    out_pdf = Path(pdf_path)
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf")
    if preview_png_path is not None:
        out_png = Path(preview_png_path)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, format="png", dpi=dpi)
    plt.close(fig)


def assert_complete_in_viewport(
    pts: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    *,
    margin_x: float = 0.05,
    margin_y_top: float = 0.05,
    name: str = "curve",
) -> None:
    """Ensure a bounded geometric curve/polygon lies strictly inside the axes viewport (never clipped)."""
    xmin, xmax = float(np.min(pts.real)), float(np.max(pts.real))
    ymin, ymax = float(np.min(pts.imag)), float(np.max(pts.imag))
    assert xmin >= xlim[0] + margin_x and xmax <= xlim[1] - margin_x, (
        f"{name} clipped horizontally: x-span [{xmin:.3f}, {xmax:.3f}] vs xlim {xlim}"
    )
    assert ymin >= ylim[0] - 1e-9 and ymax <= ylim[1] - margin_y_top, (
        f"{name} clipped vertically: y-span [{ymin:.3f}, {ymax:.3f}] vs ylim {ylim}"
    )

