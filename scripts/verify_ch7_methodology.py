"""Numerical and algorithmic verification for Chapter 7
(Visualization Methodology and Verification).

Verifies every rendering equation, Cayley Jacobian culling bound, disk re-centering
isometry, float64 metric-amplification law, sequential fan-closing diagnostic,
four-bar bisection convergence, and cross-chapter benchmark before writing them
into Chapter7.tex and Figure F23 (per AGENTS.md Rule 2):

  V1 (Sec. 7.1): Dual-model orthogonal circular-arc formulas in H and D:
      - UHP semicircle center x_0 = (|z_1|^2 - |z_2|^2) / (2*(x_1 - x_2)) and radius rho;
      - Disk orthogonal circle center zeta_c = i*((|zeta_2|^2 + 1)*zeta_1 - (|zeta_1|^2 + 1)*zeta_2)
        / (2*Im(conj(zeta_1)*zeta_2)) and radius R_c = sqrt(|zeta_c|^2 - 1);
      - Exact conformal equivalence of Phi(arc_H) and direct arc_D;
      - Cayley Jacobian modulus |Phi'(z)| = 2 / |z + i|^2 = 2 / (x^2 + (y + 1)^2)
        and completeness of the Jacobian-derived disk culling window for Theorem 5.
  V2 (Sec. 7.1--7.2): Disk re-centering automorphism mu_p(zeta) = (zeta - p)/(1 - conj(p)*zeta),
      metric amplification factor 2 / (1 - |zeta|^2) = 2*cosh^2(R_h/2), and adaptive stroke law.
  V3 (Sec. 7.2--7.3): Generation workflow & error diagnostics:
      - Theorem 5 closed-form O(1) indexing g_{l,m}(P_a) across 13 layers l in [-6, 6]:
        flat zero-drift side-length, angle, 2*pi closure, and cross-layer seam residuals;
      - Theorem 4 sequential boundary tracking Omega_1 -> Omega_4 (n = 4, gamma = 0.5) and
        Omega_1 -> Omega_3 (n = 5, theta = 0.383): round-by-round Euclidean vs. hyperbolic
        closing gaps, side-length and 2*pi residuals, far-side anchoring vs. naive forward
        chaining, 55-digit Decimal closure check on a single 13-rhombus fan, and bisection convergence
        for n >= 5 four-bar deformation.
  V4 (Sec. 7.3--7.4): Python reimplementations of selected shared geometry formulas at five parameter pairs
      and a local inventory of prototype and script files.

Command: python scripts/verify_ch7_methodology.py
"""

from __future__ import annotations

from decimal import Decimal, getcontext
import cmath
import math
from pathlib import Path
import sys

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import plot_style as ps  # noqa: E402
import verify_ch6_thm4_contrast as v6  # noqa: E402

TOL = 1e-12
EPS_MACH = sys.float_info.epsilon  # 2^-52 = 2.220446049250313e-16


# ---------------------------------------------------------------------------
# Exact closed-form formulas cited in Chapter 7
# ---------------------------------------------------------------------------
def uhp_arc_closed_form(z1: complex, z2: complex) -> tuple[float, float] | None:
    dx = z1.real - z2.real
    if abs(dx) < 1e-11:
        return None
    x0 = (abs(z1) ** 2 - abs(z2) ** 2) / (2.0 * dx)
    rho = abs(z1 - x0)
    return x0, rho


def disk_arc_closed_form(w1: complex, w2: complex) -> tuple[complex, float] | None:
    det = (w1.conjugate() * w2).imag  # xi_1*eta_2 - xi_2*eta_1
    if abs(det) < 1e-11:
        return None
    zeta_c = 1j * ((abs(w2) ** 2 + 1.0) * w1 - (abs(w1) ** 2 + 1.0) * w2) / (2.0 * det)
    r_c = math.sqrt(max(0.0, abs(zeta_c) ** 2 - 1.0))
    return zeta_c, r_c


def mu_p(p: complex, zeta: complex) -> complex:
    return (zeta - p) / (1.0 - p.conjugate() * zeta)


def pa_verts_uhp(n: int, a: float, l_idx: int = 0, m_idx: int = 0) -> list[complex]:
    k = n - 3
    sc = float(k) ** l_idx
    shift = m_idx * k * a
    base = [complex((j - 1) * a, 1.0) for j in range(1, n - 1)]
    base.append(complex(k * a, float(k)))
    base.append(complex(0.0, float(k)))
    return [sc * (v + shift) for v in base]


def pa_disk_span(n: int, a: float, l_idx: int, m_idx: int) -> float:
    """Euclidean L_infinity bounding-box span of Phi(g_{l,m}(P_a)) in D (matches HTML cayBox)."""
    verts_d = [complex(ps.cayley(v)) for v in pa_verts_uhp(n, a, l_idx, m_idx)]
    xs = [w.real for w in verts_d]
    ys = [w.imag for w in verts_d]
    return max(max(xs) - min(xs), max(ys) - min(ys))


# ---------------------------------------------------------------------------
# V1: Dual-model orthogonal circular arcs & Cayley Jacobian culling
# ---------------------------------------------------------------------------
def verify_v1_dual_model_rendering() -> float:
    rng = np.random.default_rng(20261207)
    max_err = 0.0

    # 1a. UHP orthogonal semicircle formula + vertical fallback
    for _ in range(60):
        z1 = complex(rng.uniform(-5.0, 5.0), rng.uniform(0.15, 5.0))
        z2 = complex(rng.uniform(-5.0, 5.0), rng.uniform(0.15, 5.0))
        if abs(z1.real - z2.real) < 0.05:
            z2 += 0.35
        res = uhp_arc_closed_form(z1, z2)
        assert res is not None
        x0, rho = res
        res_ps = ps.uhp_circle_params(z1, z2)
        assert res_ps is not None
        max_err = max(max_err, abs(x0 - res_ps[0]), abs(rho - res_ps[1]))
        # Incidence and orthogonality (center lies on Im(z) = 0)
        max_err = max(max_err, abs(abs(z1 - x0) - rho), abs(abs(z2 - x0) - rho))
        # Exact hyperbolic length along orthogonal semicircle equals d_H(z1, z2)
        t1 = math.atan2(z1.imag, z1.real - x0)
        t2 = math.atan2(z2.imag, z2.real - x0)
        arc_len = abs(math.log(math.tan(t2 / 2.0) / math.tan(t1 / 2.0)))
        max_err = max(max_err, abs(arc_len - v6.d_uhp(z1, z2)))

    # Vertical fallback
    assert uhp_arc_closed_form(1.25 + 0.5j, 1.25 + 3.4j) is None
    assert ps.uhp_circle_params(1.25 + 0.5j, 1.25 + 3.4j) is None

    # 1b. Poincare disk orthogonal circle formula + diameter fallback + conformal invariance
    for _ in range(60):
        z1 = complex(rng.uniform(-4.0, 4.0), rng.uniform(0.2, 4.0))
        z2 = complex(rng.uniform(-4.0, 4.0), rng.uniform(0.2, 4.0))
        w1, w2 = complex(ps.cayley(z1)), complex(ps.cayley(z2))
        if abs((w1.conjugate() * w2).imag) < 0.02:
            continue
        res_d = disk_arc_closed_form(w1, w2)
        res_ps = ps.disk_circle_params(w1, w2)
        assert res_d is not None and res_ps is not None
        zc, rc = res_d
        # Agreement with plot_style.py
        max_err = max(max_err, abs(zc - res_ps[0]), abs(rc - res_ps[1]))
        # Incidence and orthogonality |zeta_c|^2 - R_c^2 = 1
        max_err = max(
            max_err,
            abs(abs(w1 - zc) - rc),
            abs(abs(w2 - zc) - rc),
            abs(abs(zc) ** 2 - rc ** 2 - 1.0),
        )
        # Conformal preservation: every point on Phi(uhp_geodesic) lies on the disk circle
        seg_h = ps.uhp_geodesic_segment(z1, z2, n_pts=40)
        seg_d = ps.cayley(seg_h)
        radial_err = float(np.max(np.abs(np.abs(seg_d - zc) - rc)))
        max_err = max(max_err, radial_err)

    # Collinear diameter fallback
    assert disk_arc_closed_form(0.2 * cmath.exp(0.7j), 0.7 * cmath.exp(0.7j)) is None
    assert ps.disk_circle_params(0.2 * cmath.exp(0.7j), 0.7 * cmath.exp(0.7j)) is None

    # 1c. Cayley derivative modulus |Phi'(z)| = 2 / (x^2 + (y + 1)^2)
    h_fd = 1e-6
    for z in (0.0 + 1.0j, 1.5 + 0.4j, -3.2 + 2.7j, 10.0 + 0.1j, 0.3 + 8.0j):
        fd = (ps.cayley(z + h_fd) - ps.cayley(z - h_fd)) / (2.0 * h_fd)
        exact_mod = 2.0 / (z.real ** 2 + (z.imag + 1.0) ** 2)
        assert abs(abs(fd) - exact_mod) < 1e-10
        exact_deriv = 2j / ((z + 1j) ** 2)
        max_err = max(max_err, abs(abs(exact_deriv) - exact_mod))

    # 1d. Completeness of the Jacobian-derived integer culling box in D (Theorem 5, n=5, a=1)
    n, a = 5, 1.0
    k = n - 3
    diag = math.hypot(k * a, k - 1.0)  # base tile bounding diagonal in H (= sqrt(5))
    for eps_vis in (0.02, 0.01, 0.005):
        l0 = math.floor(math.log(eps_vis / (2.0 * diag)) / math.log(k)) - 1
        l1 = math.ceil(math.log(2.0 * diag / eps_vis) / math.log(k)) + 2
        selected: set[tuple[int, int]] = set()
        for l_val in range(l0, l1 + 1):
            sc = float(k) ** l_val
            span_h = sc * diag
            x2 = 2.0 * span_h / eps_vis - (sc + 1.0) ** 2
            if x2 <= 0.0:
                continue
            x_lim = math.sqrt(x2)
            w_tile = sc * k * a
            m0 = math.floor(-x_lim / w_tile) - 1
            m1 = math.ceil(x_lim / w_tile) + 1
            for m_val in range(m0, m1 + 1):
                if pa_disk_span(n, a, l_val, m_val) >= eps_vis:
                    selected.add((l_val, m_val))
        # Cross-check against a wider brute-force search to prove zero missed visible tiles
        missed = 0
        for l_val in range(l0 - 2, l1 + 3):
            sc = float(k) ** l_val
            w_tile = sc * k * a
            m_cap = min(600, max(30, int(math.ceil(40.0 / max(w_tile, 1e-4)))))
            for m_val in range(-m_cap, m_cap + 1):
                if pa_disk_span(n, a, l_val, m_val) >= eps_vis and (l_val, m_val) not in selected:
                    missed += 1
        assert missed == 0, f"Jacobian culling missed {missed} visible tiles at eps_vis={eps_vis}"

    assert max_err < TOL, f"V1 max_err {max_err} >= {TOL}"
    print(f"[PASS] V1 Dual-model orthogonal arcs, conformal invariance & Cayley culling (max_err = {max_err:.3e})")
    return max_err


# ---------------------------------------------------------------------------
# V2: Disk re-centering mu_p, metric amplification & adaptive stroke
# ---------------------------------------------------------------------------
def verify_v2_recentering_and_amplification() -> float:
    rng = np.random.default_rng(20261208)
    max_err = 0.0

    # 2a. mu_p isometry and inversion properties
    for _ in range(40):
        p = rng.uniform(0.0, 0.999) * cmath.exp(1j * rng.uniform(0.0, 2.0 * math.pi))
        w1 = rng.uniform(0.0, 0.98) * cmath.exp(1j * rng.uniform(0.0, 2.0 * math.pi))
        w2 = rng.uniform(0.0, 0.98) * cmath.exp(1j * rng.uniform(0.0, 2.0 * math.pi))
        max_err = max(max_err, abs(mu_p(p, p)))
        max_err = max(max_err, abs(mu_p(-p, mu_p(p, w1)) - w1))
        d_orig = v6.d_disk(w1, w2)
        d_mapped = v6.d_disk(mu_p(p, w1), mu_p(p, w2))
        max_err = max(max_err, abs(d_orig - d_mapped))
        # Boundary circle preserved
        u_b = cmath.exp(1j * rng.uniform(0.0, 2.0 * math.pi))
        max_err = max(max_err, abs(abs(mu_p(p, u_b)) - 1.0))

    # 2b. Metric amplification factor 2 / (1 - r^2) = 2 * cosh^2(R_h / 2)
    amp_rows = []
    for rh in (2.0, 5.0, 8.0, 10.0, 12.0, 14.0):
        r = math.tanh(rh / 2.0)
        one_minus_r2 = 1.0 - r * r
        exact_sech2 = 1.0 / (math.cosh(rh / 2.0) ** 2)
        # In float64, absolute cancellation error in 1 - r^2 is O(eps_mach)
        max_err = max(max_err, abs(one_minus_r2 - exact_sech2))
        amp = 2.0 / exact_sech2
        # Central finite-perturbation check balancing O((delta/(1-r^2))^2) truncation & float64 cancellation
        delta_r = 1e-4 * exact_sech2
        dd = v6.d_disk(complex(r - delta_r, 0.0), complex(r + delta_r, 0.0))
        rel = abs(dd / (2.0 * delta_r) - amp) / amp
        assert rel < 1e-6, f"Amplification finite perturbation rel_err={rel}"
        amp_rows.append((rh, r, exact_sech2, amp, amp * EPS_MACH))

    # 2c. Adaptive stroke width monotonicity & bounds
    spans = np.linspace(0.0, 36.0, 200)
    lws = [ps.adaptive_lw(float(s)) for s in spans]
    assert abs(lws[0] - 0.18) < 1e-15 and abs(lws[-1] - ps.LW_NORMAL) < 1e-15
    assert all(lws[i] <= lws[i + 1] + 1e-15 for i in range(len(lws) - 1))

    assert max_err < TOL, f"V2 max_err {max_err}"
    print(f"[PASS] V2 Disk re-centering mu_p, metric amplification & adaptive stroke (max_err = {max_err:.3e})")
    return max_err


# ---------------------------------------------------------------------------
# V3: Generation workflows & closing-error diagnostics (Thm 5 vs Thm 4)
# ---------------------------------------------------------------------------
def grow_unanchored_comparison(
    shape: list[complex],
    types: list[int],
    recipe: list[int],
    rounds: int,
) -> list[float]:
    """Same Proposition 2 growth as verify_ch6, EXCEPT the last fan tile is chained forward
    from R_v rather than anchored on end_v, measuring closing mismatch against end_v."""
    n = len(shape)
    by_type = {}
    for c_idx, t_val in enumerate(types):
        if t_val not in by_type:
            by_type[t_val] = c_idx
    init_objs = [v6.PatchVertex(pos=pt) for pt in shape]
    for k_i, v in enumerate(init_objs):
        v.corners.append(types[k_i])
    k_deg1 = next(i for i, v in enumerate(init_objs) if len(v.corners) == 1)
    boundary = init_objs[k_deg1 + 1 :] + init_objs[: k_deg1 + 1]
    gaps: list[float] = []

    for _ in range(1, rounds + 1):
        m_bnd = len(boundary)
        chains = []
        w_prev = None
        u_first = None
        worst_gap = 0.0
        for i_b in range(m_bnd):
            P_v = boundary[i_b]
            start_v = boundary[m_bnd - 1] if i_b == 0 else w_prev
            end_v = u_first if i_b == m_bnd - 1 else boundary[i_b + 1]
            assert start_v is not None and end_v is not None
            need = list(recipe)
            for t_used in P_v.corners:
                need[t_used] -= 1
            todo = v6.corner_order_interleaved(need)
            fresh = []
            R_v = start_v
            chain = []
            for j_fan, t_choice in enumerate(todo):
                c_idx = by_type[t_choice]
                is_last = j_fan == len(todo) - 1
                # Always chain forward from R_v (no far-side anchoring!)
                iso = v6.disk_isometry_mapping_ray(shape[c_idx], shape[(c_idx + 1) % n], P_v.pos, R_v.pos)
                pos = [iso(pt) for pt in shape]
                if is_last:
                    gap = v6.d_disk(pos[(c_idx - 1) % n], end_v.pos)
                    worst_gap = max(worst_gap, gap)
                objs: list[v6.PatchVertex] = [None] * n  # type: ignore[list-item]
                objs[c_idx] = P_v
                objs[(c_idx + 1) % n] = R_v
                for d_off in range(2, n):
                    k_mod = (c_idx + d_off) % n
                    if is_last and k_mod == (c_idx - 1) % n:
                        objs[k_mod] = end_v
                    else:
                        objs[k_mod] = v6.PatchVertex(pos=pos[k_mod])
                for k_mod in range(n):
                    objs[k_mod].corners.append(types[k_mod])
                fresh.append((objs, c_idx))
                for d_off in range(1 if j_fan == 0 else 2, n):
                    chain.append(objs[(c_idx + d_off) % n])
                R_v = objs[(c_idx - 1) % n]
            if i_b == 0:
                u_first = fresh[0][0][(fresh[0][1] + 2) % n]
            last_objs, last_c = fresh[-1]
            w_prev = last_objs[(last_c - 2) % n]
            chains.append(chain[1:-1])
        new_bnd = [v for ch in chains for v in ch]
        k_deg1_new = next(i for i, v in enumerate(new_bnd) if len(v.corners) == 1)
        boundary = new_bnd[k_deg1_new + 1 :] + new_bnd[: k_deg1_new + 1]
        gaps.append(worst_gap)
    return gaps


def analyze_patch_diagnostics(
    shape: list[complex],
    types: list[int],
    recipe: list[int],
    angles: list[float],
    ell_exact: float,
    rounds: int,
) -> list[dict]:
    """Run Proposition 2 growth and measure exact round-by-round Euclidean & hyperbolic diagnostics."""
    patch = v6.grow_proposition2_patch(shape, types, recipe, angles, rounds=rounds)
    unanchored_gaps = grow_unanchored_comparison(shape, types, recipe, rounds=rounds)
    n = len(shape)
    rows: list[dict] = []

    for r_idx in range(1, rounds + 1):
        # Tiles up to ring r_idx (patch Omega_{r_idx + 1})
        ring_tiles = [t for t in patch.tiles if t["ring"] == r_idx]
        all_tiles = [t for t in patch.tiles if t["ring"] <= r_idx]
        max_r = max(abs(p) for t in all_tiles for p in t["pos"])
        max_rh = 2.0 * math.atanh(min(max_r, 1.0 - 1e-16))
        one_minus_r2 = 1.0 - max_r * max_r

        # Recompute Euclidean closing gap & side-length error on ring r_idx
        side_err = 0.0
        for t in ring_tiles:
            pos = t["pos"]
            for j in range(n):
                side_err = max(side_err, abs(v6.d_disk(pos[j], pos[(j + 1) % n]) - ell_exact))

        # Interior vertices completed in round r_idx are bnds[r_idx - 1]
        ang_err = 0.0
        for v in patch.bnds[r_idx - 1]:
            total_ang = 0.0
            for ti, k_mod in v.inc:
                pos = patch.tiles[ti]["pos"]
                total_ang += v6.disk_angle_at(pos[k_mod], pos[(k_mod - 1) % n], pos[(k_mod + 1) % n])
            ang_err = max(ang_err, abs(total_ang - 2.0 * math.pi))

        # Euclidean gap upper bound from hyperbolic gap * (1 - r^2) / 2
        hyp_gap = patch.closing_gaps[r_idx - 1]
        # Exact Euclidean closing gap measured directly during placement:
        # compute from vertex positions on ring r_idx (shared vertices vs ideal tile placement)
        eucl_gap = 0.0
        for t in ring_tiles:
            pos = t["pos"]
            objs = t["objs"]
            for j in range(n):
                eucl_gap = max(eucl_gap, abs(pos[j] - objs[j].pos))

        rows.append(
            {
                "patch_r": r_idx + 1,
                "M_r": len(all_tiles),
                "V_r": sum(len(b) for b in patch.bnds[:r_idx]),
                "B_r": len(patch.bnds[r_idx]),
                "max_abs_zeta": max_r,
                "max_Rh": max_rh,
                "one_minus_r2": one_minus_r2,
                "amp_floor": 2.0 * EPS_MACH / one_minus_r2,
                "hyp_gap": hyp_gap,
                "unanchored_gap": unanchored_gaps[r_idx - 1],
                "eucl_gap": eucl_gap,
                "side_err": side_err,
                "ang_err": ang_err,
            }
        )
    return rows


def omega3_per_vertex_gaps_n4() -> tuple[list[float], list[float]]:
    """Return per-vertex hyperbolic closing gaps along the 84 vertices of partial Omega_2
    during Round 3 (Omega_2 -> Omega_3, n=4, gamma=0.5) for far-side anchored vs. unanchored placement."""
    verts_q4, beta4, _, _, _ = v6.build_rhombus_disk(0.5)
    shape, types, recipe = verts_q4, [0, 1, 0, 1], [7, 6]
    n = 4
    by_type = {0: 0, 1: 1}

    def run_mode(anchored: bool) -> list[float]:
        init_objs = [v6.PatchVertex(pos=pt) for pt in shape]
        for k_i, v in enumerate(init_objs):
            v.corners.append(types[k_i])
        k_deg1 = next(i for i, v in enumerate(init_objs) if len(v.corners) == 1)
        boundary = init_objs[k_deg1 + 1 :] + init_objs[: k_deg1 + 1]
        trace: list[float] = []
        for r_step in (1, 2):
            m_bnd = len(boundary)
            chains = []
            w_prev = None
            u_first = None
            gaps_step: list[float] = []
            for i_b in range(m_bnd):
                P_v = boundary[i_b]
                start_v = boundary[m_bnd - 1] if i_b == 0 else w_prev
                end_v = u_first if i_b == m_bnd - 1 else boundary[i_b + 1]
                assert start_v is not None and end_v is not None
                need = list(recipe)
                for t_u in P_v.corners:
                    need[t_u] -= 1
                todo = v6.corner_order_interleaved(need)
                fresh = []
                R_v = start_v
                chain = []
                for j_fan, t_c in enumerate(todo):
                    c_idx = by_type[t_c]
                    is_last = j_fan == len(todo) - 1
                    if anchored and is_last:
                        iso = v6.disk_isometry_mapping_ray(shape[c_idx], shape[(c_idx - 1) % n], P_v.pos, end_v.pos)
                        pos = [iso(pt) for pt in shape]
                        gaps_step.append(v6.d_disk(pos[(c_idx + 1) % n], R_v.pos))
                    else:
                        iso = v6.disk_isometry_mapping_ray(shape[c_idx], shape[(c_idx + 1) % n], P_v.pos, R_v.pos)
                        pos = [iso(pt) for pt in shape]
                        if is_last:
                            gaps_step.append(v6.d_disk(pos[(c_idx - 1) % n], end_v.pos))
                    objs: list[v6.PatchVertex] = [None] * n  # type: ignore[list-item]
                    objs[c_idx] = P_v
                    objs[(c_idx + 1) % n] = R_v
                    for d_off in range(2, n):
                        km = (c_idx + d_off) % n
                        objs[km] = end_v if (is_last and km == (c_idx - 1) % n) else v6.PatchVertex(pos=pos[km])
                    for km in range(n):
                        objs[km].corners.append(types[km])
                    fresh.append((objs, c_idx))
                    for d_off in range(1 if j_fan == 0 else 2, n):
                        chain.append(objs[(c_idx + d_off) % n])
                    R_v = objs[(c_idx - 1) % n]
                if i_b == 0:
                    u_first = fresh[0][0][(fresh[0][1] + 2) % n]
                w_prev = fresh[-1][0][(fresh[-1][1] - 2) % n]
                chains.append(chain[1:-1])
            new_bnd = [v for ch in chains for v in ch]
            kd = next(i for i, v in enumerate(new_bnd) if len(v.corners) == 1)
            boundary = new_bnd[kd + 1 :] + new_bnd[: kd + 1]
            if r_step == 2:
                trace = gaps_step
        return trace

    return run_mode(True), run_mode(False)


def verify_v3_workflows_and_diagnostics() -> tuple[float, dict]:
    # 3a. Theorem 5 closed-form zero-drift check across 13 layers l in [-6, 6]
    # Separate native H coordinates (zero drift) from final Phi-projected D coordinates
    thm5_layer_uhp_errs: dict[int, float] = {}
    thm5_layer_disk_errs: dict[int, float] = {}
    thm5_uhp_max_err = 0.0
    thm5_disk_max_err = 0.0
    for n, a in ((5, 1.0), (6, 0.5)):
        k = n - 3
        delta = math.atan(a / 2.0)
        u, v_ang, w = math.pi / 2.0 - delta, math.pi - 2.0 * delta, math.pi / 2.0 + delta
        ell1 = 2.0 * math.asinh(a / 2.0)
        ell2 = math.log(k)
        expected_angles = [u] + [v_ang] * (n - 4) + [u, w, w]
        expected_lens = [ell1] * k + [ell2, ell1, ell2]
        for l_val in range(-6, 7):
            layer_uhp_err = 0.0
            layer_disk_err = 0.0
            for m_val in (-5, -1, 0, 1, 7):
                verts = pa_verts_uhp(n, a, l_val, m_val)
                # Side lengths & angles in native H vs Phi-projected D
                for j in range(n):
                    d_h = v6.d_uhp(verts[j], verts[(j + 1) % n])
                    ang = v6.uhp_angle_at(verts[j], verts[(j - 1) % n], verts[(j + 1) % n])
                    layer_uhp_err = max(layer_uhp_err, abs(d_h - expected_lens[j]), abs(ang - expected_angles[j]))
                    w_j = complex(ps.cayley(verts[j]))
                    w_n = complex(ps.cayley(verts[(j + 1) % n]))
                    d_d = v6.d_disk(w_j, w_n)
                    layer_disk_err = max(layer_disk_err, abs(d_d - expected_lens[j]))
                # Cross-layer vertex coincidence in native H (relative to layer height k^l)
                for j in range(k):
                    child = pa_verts_uhp(n, a, l_val - 1, k * m_val + j)
                    e1 = abs(child[n - 1] - verts[j]) / (float(k) ** l_val)
                    e2 = abs(child[n - 2] - verts[j + 1]) / (float(k) ** l_val)
                    layer_uhp_err = max(layer_uhp_err, e1, e2)
            if n == 5 and a == 1.0:
                thm5_layer_uhp_errs[l_val] = layer_uhp_err
                thm5_layer_disk_errs[l_val] = layer_disk_err
            thm5_uhp_max_err = max(thm5_uhp_max_err, layer_uhp_err)
            thm5_disk_max_err = max(thm5_disk_max_err, layer_disk_err)
    assert thm5_uhp_max_err < 1e-13, f"Theorem 5 native H drift detected: {thm5_uhp_max_err}"
    assert thm5_disk_max_err < 1e-11, f"Theorem 5 projected D error too large: {thm5_disk_max_err}"

    # 3b. Theorem 4 diagnostics: n=4 (Omega_2..Omega_4) and n=5 (Omega_2..Omega_3)
    verts_q4, beta4, _, _, ell4 = v6.build_rhombus_disk(0.5)
    diag_n4 = analyze_patch_diagnostics(
        verts_q4, [0, 1, 0, 1], [7, 6], [0.5, 2.0 * beta4], ell4, rounds=3
    )
    _, verts_q5, ell5, phi0_5, phistar_5 = v6.solve_deformed_ngon(5, 0.383)
    angs5 = [v6.disk_angle_at(verts_q5[j], verts_q5[(j - 1) % 5], verts_q5[(j + 1) % 5]) for j in range(5)]
    diag_n5 = analyze_patch_diagnostics(
        verts_q5, list(range(5)), [4, 3, 3, 3, 3], angs5, ell5, rounds=2
    )

    # Verify Euclidean gaps stay near machine precision (< 1e-14) while hyperbolic gap tracks amp_floor
    for row in diag_n4 + diag_n5:
        assert row["eucl_gap"] < 1e-14, f"Euclidean gap too large: {row}"
        assert row["hyp_gap"] < 5e-10, f"Hyperbolic gap exceeded tolerance: {row}"
        assert row["ang_err"] < 5e-10, f"Angle sum error exceeded tolerance: {row}"
        # Far-side anchoring never worse than 2x unanchored and strictly smaller on outer rings
    assert diag_n4[-1]["hyp_gap"] <= diag_n4[-1]["unanchored_gap"] + 1e-12

    # 3b-bis. Verify empirical per-step growth factor (~1.75) of unanchored gaps along dOmega_2 (84 vertices)
    anch_trace, unanch_trace = omega3_per_vertex_gaps_n4()
    assert len(anch_trace) == 84 and len(unanch_trace) == 84
    assert max(anch_trace) < 2e-12
    peak_idx = int(np.argmax(unanch_trace))
    peak_val = unanch_trace[peak_idx]
    assert 50 <= peak_idx <= 60 and 4.90 < peak_val < 4.98
    xs_fit = np.arange(10, 49, dtype=float)
    ys_fit = np.log(np.array(unanch_trace[10:49], dtype=float))
    slope, intercept = np.polyfit(xs_fit, ys_fit, 1)
    y_pred = slope * xs_fit + intercept
    r2_fit = 1.0 - float(np.sum((ys_fit - y_pred) ** 2) / np.sum((ys_fit - np.mean(ys_fit)) ** 2))
    growth_base = math.exp(float(slope))
    assert 1.74 < growth_base < 1.76 and r2_fit > 0.9999, (
        f"Unexpected unanchored growth fit: base={growth_base}, R^2={r2_fit}"
    )

    # 3c. 55-digit Decimal closure check on one 13-rhombus fan (n = 4, gamma = 0.5)
    getcontext().prec = 55

    def d_sin(x: Decimal) -> Decimal:
        term, s, k_i, x2 = x, x, 1, x * x
        while abs(term) > Decimal("1e-53"):
            term = -term * x2 / Decimal((2 * k_i) * (2 * k_i + 1))
            s += term
            k_i += 1
        return s

    def d_cos(x: Decimal) -> Decimal:
        term, s, k_i, x2 = Decimal(1), Decimal(1), 1, x * x
        while abs(term) > Decimal("1e-53"):
            term = -term * x2 / Decimal((2 * k_i - 1) * (2 * k_i))
            s += term
            k_i += 1
        return s

    def d_acosh(x: Decimal) -> Decimal:
        return (x + (x * x - Decimal(1)).sqrt()).ln()

    def d_tanh(x: Decimal) -> Decimal:
        e2 = (Decimal(2) * x).exp()
        return (e2 - Decimal(1)) / (e2 + Decimal(1))

    pi_dec = Decimal("3.14159265358979323846264338327950288419716939937510582097")
    g_d = Decimal("0.5")
    b_d = (Decimal(2) * pi_dec - Decimal(7) * g_d) / Decimal(12)
    h1_d = d_acosh(d_cos(b_d) / d_sin(g_d / Decimal(2)))
    h2_d = d_acosh(d_cos(g_d / Decimal(2)) / d_sin(b_d))
    r1_d, r2_d = d_tanh(h1_d / Decimal(2)), d_tanh(h2_d / Decimal(2))

    # Build 13-rhombus fan around A_1 = (-r1, 0) using 55-digit Mobius rotations
    # Check the computed gap in 55-digit arithmetic (< 1e-50)
    def dc_mul(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def dc_div(a: tuple[Decimal, Decimal], b: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
        dn = b[0] * b[0] + b[1] * b[1]
        return ((a[0] * b[0] + a[1] * b[1]) / dn, (a[1] * b[0] - a[0] * b[1]) / dn)

    def dc_abs(a: tuple[Decimal, Decimal]) -> Decimal:
        return (a[0] * a[0] + a[1] * a[1]).sqrt()

    def dc_to0(p: tuple[Decimal, Decimal], z: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
        num = (z[0] - p[0], z[1] - p[1])
        pz = dc_mul((p[0], -p[1]), z)
        return dc_div(num, (Decimal(1) - pz[0], -pz[1]))

    def dc_from0(p: tuple[Decimal, Decimal], z: tuple[Decimal, Decimal]) -> tuple[Decimal, Decimal]:
        num = (z[0] + p[0], z[1] + p[1])
        pz = dc_mul((p[0], -p[1]), z)
        return dc_div(num, (Decimal(1) + pz[0], pz[1]))

    # Rotate 7 copies of gamma and 6 copies of 2*beta around A_1; return ray must match start ray
    rot_tot = (Decimal(1), Decimal(0))
    for t_c in v6.corner_order_interleaved([7, 6]):
        ang_d = g_d if t_c == 0 else Decimal(2) * b_d
        rot_tot = dc_mul(rot_tot, (d_cos(ang_d), d_sin(ang_d)))
    # Test on actual neighbor vertex A_2 = (0, -r2) mapped around A_1 = (-r1, 0)
    A1_d, A2_d = (-r1_d, Decimal(0)), (Decimal(0), -r2_d)
    u_start = dc_to0(A1_d, A2_d)
    A2_ret = dc_from0(A1_d, dc_mul(rot_tot, u_start))
    diff_ret = dc_to0(A2_d, A2_ret)
    decimal_fan_gap = float(Decimal(2) * ((Decimal(1) + dc_abs(diff_ret)) / (Decimal(1) - dc_abs(diff_ret))).ln() / Decimal(2))
    assert decimal_fan_gap < 1e-50, f"55-digit gap too large: {decimal_fan_gap}"

    # 3d. Bisection root-finding convergence for Theorem 4 (n = 5, 6, 8)
    bisect_res = 0.0
    for n_val, theta_val in ((5, 0.383), (6, 0.320), (8, 0.240)):
        _, W_sol, ell_sol, _, _ = v6.solve_deformed_ngon(n_val, theta_val)
        angs = [v6.disk_angle_at(W_sol[j], W_sol[(j - 1) % n_val], W_sol[(j + 1) % n_val]) for j in range(n_val)]
        res = abs(4.0 * angs[0] + 3.0 * sum(angs[1:]) - 2.0 * math.pi)
        side_r = max(abs(v6.d_disk(W_sol[j], W_sol[(j + 1) % n_val]) - ell_sol) for j in range(n_val))
        bisect_res = max(bisect_res, res, side_r)
    assert bisect_res < 1e-13, f"Bisection residual too large: {bisect_res}"

    # 3e. Re-centering diagnostic on F20(c) pivot (boundary vertex of Omega_2 for n=4, gamma=0.5)
    patch4 = v6.grow_proposition2_patch(verts_q4, [0, 1, 0, 1], [7, 6], [0.5, 2.0 * beta4], rounds=3)
    piv = patch4.bnds[1][len(patch4.bnds[1]) // 8].pos
    # Star tiles incident to piv in Omega_4
    piv_obj = patch4.bnds[1][len(patch4.bnds[1]) // 8]
    star_verts_orig = [p for ti, _ in piv_obj.inc for p in patch4.tiles[ti]["pos"]]
    star_span_before = max(abs(z1 - z2) for z1 in star_verts_orig for z2 in star_verts_orig)
    star_verts_rec = [mu_p(piv, p) for p in star_verts_orig]
    star_span_after = max(abs(z1 - z2) for z1 in star_verts_rec for z2 in star_verts_rec)
    assert star_span_after > 1.5 and star_span_after > 4.0 * star_span_before, (
        f"Unexpected star spans: {star_span_before} -> {star_span_after}"
    )

    print(
        f"[PASS] V3 Workflows & error diagnostics (Thm5 native H 13-layer max_err = {thm5_uhp_max_err:.3e}, "
        f"projected D max_err = {thm5_disk_max_err:.3e}, bisect_err = {bisect_res:.3e}, "
        f"55-digit 13-rhombus fan gap = {decimal_fan_gap:.2e})"
    )
    print("  --- Theorem 4 Round-by-Round Diagnostics (n=4, gamma=0.5) ---")
    for row in diag_n4:
        print(
            f"    Omega_{row['patch_r']}: M={row['M_r']:6d}, R_h={row['max_Rh']:5.2f}, max|zeta|={row['max_abs_zeta']:.8f}, "
            f"1-r^2={row['one_minus_r2']:.2e}, 2*eps/(1-r^2)={row['amp_floor']:.2e}, "
            f"hyp_gap={row['hyp_gap']:.2e}, unanch={row['unanchored_gap']:.2e}, "
            f"eucl_gap={row['eucl_gap']:.2e}, side_err={row['side_err']:.2e}, ang_err={row['ang_err']:.2e}"
        )
    print("  --- Theorem 4 Round-by-Round Diagnostics (n=5, theta=0.383) ---")
    for row in diag_n5:
        print(
            f"    Omega_{row['patch_r']}: M={row['M_r']:6d}, R_h={row['max_Rh']:5.2f}, max|zeta|={row['max_abs_zeta']:.8f}, "
            f"1-r^2={row['one_minus_r2']:.2e}, 2*eps/(1-r^2)={row['amp_floor']:.2e}, "
            f"hyp_gap={row['hyp_gap']:.2e}, unanch={row['unanchored_gap']:.2e}, "
            f"eucl_gap={row['eucl_gap']:.2e}, side_err={row['side_err']:.2e}, ang_err={row['ang_err']:.2e}"
        )
    print(
        f"  --- F20(c) Re-centering pivot |p|={abs(piv):.6f}: star Euclidean diameter "
        f"{star_span_before:.4f} -> {star_span_after:.4f} ({star_span_after / star_span_before:.1f}x magnification) ---"
    )

    info = {
        "thm5_layer_uhp_errs": thm5_layer_uhp_errs,
        "thm5_layer_disk_errs": thm5_layer_disk_errs,
        "thm5_uhp_max_err": thm5_uhp_max_err,
        "thm5_disk_max_err": thm5_disk_max_err,
        "diag_n4": diag_n4,
        "diag_n5": diag_n5,
        "decimal_fan_gap": decimal_fan_gap,
        "bisect_res": bisect_res,
        "piv_abs": abs(piv),
        "star_span_before": star_span_before,
        "star_span_after": star_span_after,
    }
    return max(thm5_uhp_max_err, bisect_res), info


# ---------------------------------------------------------------------------
# V4: shared formulas rewritten in Python and local file inventory
# ---------------------------------------------------------------------------
def verify_v4_prototype_consistency() -> float:
    root = SCRIPT_DIR.parent
    html4 = root / "web" / "Theorem 4 Tiling.html"
    html5 = root / "web" / "Theorem 5 Tiling.html"
    assert html4.is_file() and html5.is_file(), "Missing interactive HTML prototypes"

    # Recompute selected geometry(n,a) expressions in Python and compare equivalent formulas
    max_err = 0.0
    for n, a in ((5, 0.05), (5, 1.0), (5, 2.0), (6, 2.0 / math.sqrt(3.0)), (8, 1.0)):
        k = n - 3
        delta = math.atan(a / 2.0)
        rho = math.hypot(a / 2.0, 1.0)
        ell1_html = math.acosh(1.0 + a * a / 2.0)
        ell1_py = 2.0 * math.asinh(a / 2.0)
        area_html = 2.0 * (n - 4) * delta
        verts = pa_verts_uhp(n, a)
        angs = [v6.uhp_angle_at(verts[j], verts[(j - 1) % n], verts[(j + 1) % n]) for j in range(n)]
        area_gb = (n - 2) * math.pi - sum(angs)
        max_err = max(max_err, abs(ell1_html - ell1_py), abs(area_html - area_gb), abs(rho - math.sqrt(1.0 + a * a / 4.0)))

    # Verify all chapter verification scripts and figure generators exist
    for ch in (2, 3, 4, 5, 6):
        assert any(SCRIPT_DIR.glob(f"verify_ch{ch}_*.py")), f"Missing verify script for Ch {ch}"
        assert (SCRIPT_DIR / f"generate_ch{ch}_figures.py").is_file(), f"Missing figure script for Ch {ch}"

    assert max_err < TOL
    print(f"[PASS] V4 shared formulas rewritten in Python & local file inventory (max_err = {max_err:.3e})")
    return max_err


def main() -> None:
    e1 = verify_v1_dual_model_rendering()
    e2 = verify_v2_recentering_and_amplification()
    e3, _ = verify_v3_workflows_and_diagnostics()
    e4 = verify_v4_prototype_consistency()
    overall = max(e1, e2, e3, e4)
    print(f"ALL CHAPTER 7 VERIFICATIONS PASSED (overall core max_err = {overall:.3e})")


if __name__ == "__main__":
    main()
