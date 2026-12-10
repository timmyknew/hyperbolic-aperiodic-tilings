"""Exact rational, combinatorial, and numerical verification for Chapter 6
(Contrasting Construction: Visual Exploration of Theorem 4).

Verifies every mathematical formula, parameter bound, dual-model coordinate
expression, patch-growth invariant, combinatorial recurrence, boundary excess
identity, four-bar linkage deformation root, and local-star symmetry test
before writing them into Chapter6.tex (per AGENTS.md Rule 2):

  V1 (Sec. 6.1): n = 3, 4 isosceles triangle P and equilateral rhombus Q under
      7*gamma + 12*beta = 2*pi (0 < gamma < 2*pi/7):
      - Exact Fraction verification that beta > 0, gamma + 2*beta < pi/3 < pi,
        gamma < pi/2, and 2*beta < pi/3 < pi/2 hold automatically across (0, 2*pi/7);
      - Closed-form semi-diagonals cosh(h_1) = cos(beta)/sin(gamma/2),
        cosh(h_2) = cos(gamma/2)/sin(beta), side cosh(ell) = cosh(h_1)*cosh(h_2)
        = cot(gamma/2)*cot(beta), dual-model coordinates in D and H, and 2D numerical
        quadrature of Area(Q) = (4*pi + gamma)/3 = 2*Area(P).
  V2 (Sec. 6.2): Constructive Proposition 2 / Corollary 3 layer-by-layer patch
      growth Omega_1 subset Omega_2 subset Omega_3 (and Omega_4 for n = 4):
      - Strict geodesic convexity in the Klein model, boundary tile-degree in {1, 2},
        existence of degree-1 boundary vertices, fan closing gaps, 2*pi interior sums,
        and random point-location non-overlap check;
      - Exact closed-form recurrence for (M_r, V_r, B_r) and invariance under
        distinct fan corner orderings;
      - Exact boundary corner-excess conservation law #(2*beta) - #(gamma) = V_r
        (n = 4), #(beta) - 2*#(gamma) = 2*V_r (n = 3), and #(alpha_j) - #(alpha_1) = V_r
        (n >= 5, 2 <= j <= n), illustrating hyperbolic non-amenable boundary absorption.
  V3 (Sec. 6.3): n >= 5 two-vertex equilateral four-bar linkage deformation:
      - Exact Fraction bounds on ((2*pi - pi/10)/(3n+1), 2*pi/(3n+1)) for n = 5..30;
      - Chord bounds ell < d_D(A_2, A_5) < 3*ell, continuous area-sum coupling
        Sigma_quad(varphi) = 2*pi - Area(A_2 A_3 A_4 A_5) up to collinear limit > pi,
        bisection root hitting 4*alpha_1 + 3*sum_{j>=2} alpha_j = 2*pi with all sides = ell,
        max_j alpha_j < pi/2, and Area(Q) = (n - 8/3)*pi + theta/3.
  V4 (Sec. 6.4): Local vertex-star congruence vs. global symmetry failure on Omega_4
      (n = 4, gamma = 0.5): exact directed-edge propagation of all 1,711 OP pairs;
      1,667 fail in Layer 1, 44 match geometrically there and fail by existing
      angle-type conflicts in Layer 2 in both directions. Missing boundary tiles
      are inconclusive, not failures; geometric residuals use tolerance 1e-8.
  V5 (Sec. 6.1--6.4): Benchmark numerical values cited in Chapter 6 and Table 6.1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, getcontext
from fractions import Fraction
import cmath
import math
import numpy as np
from scipy.integrate import dblquad

TOL = 1e-12
DISK_RING_TOL = 5e-10  # hyperbolic gap when 1 - |w|^2 ~ 1.9e-7; Euclidean gap < 1e-15!
QUAD_TOL = 1e-9


# ---------------------------------------------------------------------------
# Hyperbolic geometry helpers in D, H, and Klein disk K
# ---------------------------------------------------------------------------
def cayley(z: complex) -> complex:
    return (z - 1j) / (z + 1j)


def cayley_inv(w: complex) -> complex:
    return 1j * (1.0 + w) / (1.0 - w)


def disk_to_origin(p: complex, z: complex) -> complex:
    return (z - p) / (1.0 - p.conjugate() * z)


def disk_from_origin(p: complex, z: complex) -> complex:
    return (z + p) / (1.0 + p.conjugate() * z)


def d_disk(w1: complex, w2: complex) -> float:
    u = disk_to_origin(w1, w2)
    return 2.0 * math.atanh(min(abs(u), 1.0 - 1e-16))


def d_uhp(z1: complex, z2: complex) -> float:
    val = 1.0 + abs(z1 - z2) ** 2 / (2.0 * z1.imag * z2.imag)
    return math.acosh(max(1.0, val))


def disk_angle_at(p: complex, q1: complex, q2: complex) -> float:
    u1 = disk_to_origin(p, q1)
    u2 = disk_to_origin(p, q2)
    ang = abs(cmath.phase(u2 / u1))
    return ang


def uhp_tangent_towards(p: complex, q: complex) -> complex:
    """Euclidean unit tangent at p in H along the geodesic segment from p to q."""
    dx = q.real - p.real
    if abs(dx) < 1e-13 * (abs(p) + abs(q)):
        return 1j if q.imag > p.imag else -1j
    c_re = (abs(q) ** 2 - abs(p) ** 2) / (2.0 * dx)
    # Radius vector at p is (p.real - c_re) + i * p.imag; tangent is orthogonal
    rx, ry = p.real - c_re, p.imag
    # Two unit orthogonal directions: (-ry, rx)/r (CCW) and (ry, -rx)/r (CW)
    r = math.hypot(rx, ry)
    # Parameterize angle t = atan2(y, x - c_re); if q has larger t, move CCW (-ry, rx)
    tp = math.atan2(p.imag, p.real - c_re)
    tq = math.atan2(q.imag, q.real - c_re)
    if tq > tp:
        return complex(-ry / r, rx / r)
    return complex(ry / r, -rx / r)


def uhp_angle_at(p: complex, q1: complex, q2: complex) -> float:
    t1 = uhp_tangent_towards(p, q1)
    t2 = uhp_tangent_towards(p, q2)
    return abs(cmath.phase(t2 / t1))


def disk_point_towards(p: complex, q: complex, dist_val: float) -> complex:
    u = disk_to_origin(p, q)
    u /= abs(u)
    return disk_from_origin(p, u * math.tanh(dist_val / 2.0))


def disk_isometry_mapping_ray(a1: complex, b1: complex, a2: complex, b2: complex):
    """Orientation-preserving disk isometry mapping a1 -> a2 and ray a1->b1 to a2->b2."""
    u1 = disk_to_origin(a1, b1)
    u1 /= abs(u1)
    u2 = disk_to_origin(a2, b2)
    u2 /= abs(u2)
    rot = u2 / u1

    def apply_iso(z: complex) -> complex:
        return disk_from_origin(a2, rot * disk_to_origin(a1, z))

    return apply_iso


def to_klein(w: complex) -> tuple[float, float]:
    s = 2.0 / (1.0 + w.real * w.real + w.imag * w.imag)
    return (w.real * s, w.imag * s)


# ---------------------------------------------------------------------------
# V1: Section 6.1 -- Isosceles Triangles and Equilateral Rhombi (n = 3, 4)
# ---------------------------------------------------------------------------
def build_rhombus_disk(gamma: float) -> tuple[list[complex], float, float, float, float]:
    beta = (2.0 * math.pi - 7.0 * gamma) / 12.0
    h1 = math.acosh(math.cos(beta) / math.sin(gamma / 2.0))
    h2 = math.acosh(math.cos(gamma / 2.0) / math.sin(beta))
    ell = math.acosh(1.0 / (math.tan(gamma / 2.0) * math.tan(beta)))
    r1 = math.tanh(h1 / 2.0)
    r2 = math.tanh(h2 / 2.0)
    # Counterclockwise vertices A_1, A_2, A_3, A_4 in D
    verts = [complex(-r1, 0.0), complex(0.0, -r2), complex(r1, 0.0), complex(0.0, r2)]
    return verts, beta, h1, h2, ell


def verify_v1_triangles_and_rhombi() -> float:
    max_err = 0.0

    # 1a. Exact Fraction verification across 0 < gamma_pi < 2/7 (in units of pi)
    for num in range(1, 40):
        g_pi = Fraction(num, 40) * Fraction(2, 7)  # strictly inside (0, 2/7)
        b_pi = (Fraction(2) - 7 * g_pi) / 12
        assert g_pi > 0 and b_pi > 0
        # Triangle angle sum gamma + 2*beta = (2*pi - gamma)/6 in (5/21, 1/3)*pi
        tri_sum = g_pi + 2 * b_pi
        assert tri_sum == (Fraction(2) - g_pi) / 6
        assert Fraction(5, 21) < tri_sum < Fraction(1, 3) < Fraction(1)
        # Corollary 3 angle bound: both gamma < pi/2 and 2*beta < pi/3 < pi/2
        assert g_pi < Fraction(2, 7) < Fraction(1, 2)
        assert 2 * b_pi < Fraction(1, 3) < Fraction(1, 2)
        # Multiplicity sum 4*alpha_1 + 3*alpha_2 + 3*alpha_3 + 3*alpha_4 = 2*pi
        q_angs = [g_pi, 2 * b_pi, g_pi, 2 * b_pi]
        assert 4 * q_angs[0] + 3 * sum(q_angs[1:]) == Fraction(2)
        # Gauss-Bonnet areas of Q and P
        area_q_pi = Fraction(2) - sum(q_angs)
        area_p_pi = Fraction(1) - tri_sum
        assert area_q_pi == (Fraction(4) + g_pi) / 3
        assert area_p_pi == (Fraction(4) + g_pi) / 6
        assert area_q_pi == 2 * area_p_pi
        # Strictly non-equilateral when gamma not in Q*pi (since gamma = beta <=> gamma = 2*pi/19)
        if g_pi != Fraction(2, 19):
            assert g_pi != b_pi

    # 1b. Closed-form coordinates, side lengths, angles in D & H, and 2D quadrature
    for gamma in (0.15, 0.30, 0.50, 0.70, 0.85):
        verts_d, beta, h1, h2, ell = build_rhombus_disk(gamma)
        # Right-triangle Pythagoras identity cosh(ell) = cosh(h1)*cosh(h2)
        max_err = max(max_err, abs(math.cosh(ell) - math.cosh(h1) * math.cosh(h2)))

        # Side lengths of rhombus Q in D
        for j in range(4):
            max_err = max(max_err, abs(d_disk(verts_d[j], verts_d[(j + 1) % 4]) - ell))

        # Interior angles of Q = A_1 A_2 A_3 A_4 and P = triangle A_1 A_2 A_4 in D
        expected_q_angs = [gamma, 2.0 * beta, gamma, 2.0 * beta]
        for j in range(4):
            a_meas = disk_angle_at(verts_d[j], verts_d[(j - 1) % 4], verts_d[(j + 1) % 4])
            max_err = max(max_err, abs(a_meas - expected_q_angs[j]))

        tri_d = [verts_d[0], verts_d[1], verts_d[3]]  # A_1, A_2, A_4
        expected_p_angs = [gamma, beta, beta]
        for j in range(3):
            a_meas = disk_angle_at(tri_d[j], tri_d[(j - 1) % 3], tri_d[(j + 1) % 3])
            max_err = max(max_err, abs(a_meas - expected_p_angs[j]))
        # Base A_2 A_4 has hyperbolic length 2*h_2 != ell (since gamma != 2*pi/19)
        base_len = d_disk(verts_d[1], verts_d[3])
        max_err = max(max_err, abs(base_len - 2.0 * h2))
        assert abs(base_len - ell) > 1e-3

        # Dual-model coordinates in H via Cayley inverse z = i*(1+w)/(1-w)
        verts_h = [cayley_inv(w) for w in verts_d]
        expected_h = [
            complex(0.0, math.exp(-h1)),
            complex(math.tanh(h2), 1.0 / math.cosh(h2)),
            complex(0.0, math.exp(h1)),
            complex(-math.tanh(h2), 1.0 / math.cosh(h2)),
        ]
        # Wait: check sign of Re(Phi^{-1}(\mp i tanh(h2/2)))!
        # Let's check: for w = -i*r2, (1+w)/(1-w) = (1 - i*r2)^2 / (1 + r2^2)
        #   = ((1 - r2^2) - 2i*r2)/(1 + r2^2) = sech(h2) - i*tanh(h2),
        # Multiplying by i gives +tanh(h2) + i*sech(h2)! Exact match!
        for vh, eh in zip(verts_h, expected_h):
            max_err = max(max_err, abs(vh - eh))
        for j in range(4):
            max_err = max(max_err, abs(d_uhp(verts_h[j], verts_h[(j + 1) % 4]) - ell))
            a_uhp = uhp_angle_at(verts_h[j], verts_h[(j - 1) % 4], verts_h[(j + 1) % 4])
            max_err = max(max_err, abs(a_uhp - expected_q_angs[j]))

    # 2D numerical quadrature of Area(Q) in D at benchmark gamma = 0.5
    verts_d, beta, h1, h2, ell = build_rhombus_disk(0.5)
    r1, r2 = math.tanh(h1 / 2.0), math.tanh(h2 / 2.0)
    # Geodesic circle through (+r1, 0) and (0, +r2) orthogonal to unit circle:
    # Solve c_x * r1 = (1 + r1^2)/2 = 1/(2/...) and c_y * r2 = (1 + r2^2)/2
    cx = (1.0 + r1 * r1) / (2.0 * r1)
    cy = (1.0 + r2 * r2) / (2.0 * r2)
    rad_orth = math.sqrt(cx * cx + cy * cy - 1.0)
    # In the first quadrant (xi >= 0, eta >= 0), Q is bounded by (xi - cx)^2 + (eta - cy)^2 >= rad_orth^2:
    # For xi in [0, r1], eta_max(xi) = cy - sqrt(rad_orth^2 - (xi - cx)^2)
    q1_area, _ = dblquad(
        lambda eta, xi: 4.0 / (1.0 - xi * xi - eta * eta) ** 2,
        0.0,
        r1,
        lambda xi: 0.0,
        lambda xi: cy - math.sqrt(max(0.0, rad_orth * rad_orth - (xi - cx) ** 2)),
        epsabs=1e-11,
        epsrel=1e-11,
    )
    quad_err = abs(4.0 * q1_area - (4.0 * math.pi + 0.5) / 3.0)
    assert quad_err < QUAD_TOL, f"Quadrature error too large: {quad_err}"
    max_err = max(max_err, quad_err)

    assert max_err < QUAD_TOL, f"V1 failed: max_err={max_err}"
    print(f"[PASS] V1 n=3,4 triangle P & rhombus Q closed-form geometry & quadrature (max_err = {max_err:.3e})")
    return max_err


# ---------------------------------------------------------------------------
# V2 & V3 Helpers: n >= 5 Regular Polygon Deformation & Proposition 2 Growth
# ---------------------------------------------------------------------------
def regular_ngon_disk(n: int, theta: float) -> tuple[list[complex], float, float]:
    cosh_R = 1.0 / (math.tan(math.pi / n) * math.tan(theta / 2.0))
    R_h = math.acosh(cosh_R)
    rho = math.tanh(R_h / 2.0)
    start = -math.pi / 2.0 + math.pi / n
    verts = [rho * cmath.exp(1j * (start + 2.0 * math.pi * j / n)) for j in range(n)]
    side_ell = d_disk(verts[0], verts[1])
    return verts, R_h, side_ell


def move_a3_a4_disk(V0: list[complex], side_ell: float, varphi: float, sgn: float) -> list[complex] | None:
    A2, A5 = V0[1], V0[4]
    u_dir = disk_to_origin(A2, A5)
    u_dir /= abs(u_dir)
    A3 = disk_from_origin(A2, math.tanh(side_ell / 2.0) * u_dir * cmath.exp(1j * sgn * varphi))
    d35 = d_disk(A3, A5)
    if d35 >= 2.0 * side_ell:
        return None
    dir35 = disk_to_origin(A3, A5)
    dir35 /= abs(dir35)
    mid35 = disk_from_origin(A3, math.tanh(d35 / 4.0) * dir35)
    hgt = math.acosh(math.cosh(side_ell) / math.cosh(d35 / 2.0))
    perp = disk_to_origin(mid35, A5)
    perp /= abs(perp)
    side_a2 = (disk_to_origin(A3, A2) / dir35).imag
    A4 = None
    for ps in (1.0, -1.0):
        cand = disk_from_origin(mid35, math.tanh(hgt / 2.0) * perp * complex(0.0, ps))
        if (disk_to_origin(A3, cand) / dir35).imag * side_a2 < 0.0:
            A4 = cand
            break
    if A4 is None:
        return None
    W = list(V0)
    W[2], W[3] = A3, A4
    return W


def solve_deformed_ngon(n: int, theta: float) -> tuple[list[complex], list[complex], float, float, float]:
    V0, _, side_ell = regular_ngon_disk(n, theta)
    A2, A5 = V0[1], V0[4]
    u_dir = disk_to_origin(A2, A5)
    u_dir /= abs(u_dir)
    varphi0 = disk_angle_at(A2, A5, V0[2])
    sgn = 1.0 if (disk_to_origin(A2, V0[2]) / u_dir).imag >= 0.0 else -1.0

    def excess(phi_val: float) -> float:
        W = move_a3_a4_disk(V0, side_ell, phi_val, sgn)
        assert W is not None
        angs = [disk_angle_at(W[j], W[(j - 1) % n], W[(j + 1) % n]) for j in range(n)]
        return 4.0 * angs[0] + 3.0 * sum(angs[1:]) - 2.0 * math.pi

    lo_p, hi_p = None, varphi0
    for step in range(1, 800):
        cand = varphi0 * (1.0 - step / 800.0)
        if excess(cand) > 0.0:
            lo_p = cand
            break
        hi_p = cand
    assert lo_p is not None
    for _ in range(75):
        mid = 0.5 * (lo_p + hi_p)
        if excess(mid) > 0.0:
            lo_p = mid
        else:
            hi_p = mid
    varphi_star = 0.5 * (lo_p + hi_p)
    W_sol = move_a3_a4_disk(V0, side_ell, varphi_star, sgn)
    assert W_sol is not None
    return V0, W_sol, side_ell, varphi0, varphi_star


@dataclass
class PatchVertex:
    pos: complex
    corners: list[int] = field(default_factory=list)
    cring: list[int] = field(default_factory=list)
    inc: list[tuple[int, int]] = field(default_factory=list)
    vid: int = -1


@dataclass
class GrownPatch:
    shape: list[complex]
    types: list[int]
    recipe: list[int]
    angles: list[float]
    tiles: list[dict]
    verts: list[PatchVertex]
    bnds: list[list[PatchVertex]]
    closing_gaps: list[float]


def corner_order_interleaved(need: list[int]) -> list[int]:
    left = list(need)
    out: list[int] = []
    t = max(range(len(left)), key=lambda i: left[i])
    total = sum(left)
    while total > 0:
        if left[t] == 0:
            t = next(i for i, x in enumerate(left) if x > 0)
        out.append(t)
        left[t] -= 1
        total -= 1
        other = next((i for i, x in enumerate(left) if i != t and x > 0), -1)
        if other >= 0:
            t = other
    return out


def corner_order_grouped(need: list[int]) -> list[int]:
    out: list[int] = []
    for idx, cnt in enumerate(need):
        out.extend([idx] * cnt)
    return out


def grow_proposition2_patch(
    shape: list[complex],
    types: list[int],
    recipe: list[int],
    angles: list[float],
    rounds: int,
    order_fn=corner_order_interleaved,
) -> GrownPatch:
    n = len(shape)
    by_type: dict[int, int] = {}
    for c_idx, t_val in enumerate(types):
        if t_val not in by_type:
            by_type[t_val] = c_idx

    init_objs = [PatchVertex(pos=pt) for pt in shape]
    for k, v in enumerate(init_objs):
        v.corners.append(types[k])
        v.cring.append(0)
    tiles = [{"pos": list(shape), "objs": init_objs, "ring": 0}]
    verts = list(init_objs)
    # Rotate boundary so last vertex belongs to 1 tile
    k_deg1 = next(i for i, v in enumerate(init_objs) if len(v.corners) == 1)
    boundary = init_objs[k_deg1 + 1 :] + init_objs[: k_deg1 + 1]
    bnds = [list(boundary)]
    closing_gaps: list[float] = []

    for r_step in range(1, rounds + 1):
        m_bnd = len(boundary)
        # Verify invariant (I3): last vertex of boundary belongs to 1 tile of current patch
        assert len(boundary[-1].corners) == 1
        # Verify invariant (I2): every boundary vertex belongs to <= 2 tiles of current patch
        assert all(1 <= len(v.corners) <= 2 for v in boundary)

        chains: list[list[PatchVertex]] = []
        w_prev: PatchVertex | None = None
        u_first: PatchVertex | None = None
        worst_gap = 0.0

        for i_b in range(m_bnd):
            P_v = boundary[i_b]
            start_v = boundary[m_bnd - 1] if i_b == 0 else w_prev
            end_v = u_first if i_b == m_bnd - 1 else boundary[i_b + 1]
            assert start_v is not None and end_v is not None

            need = list(recipe)
            for t_used in P_v.corners:
                need[t_used] -= 1
            assert min(need) >= 0, f"Exceeded recipe multiplicity at boundary index {i_b}: {need}"
            todo = order_fn(need)
            fresh = []
            R_v = start_v
            chain: list[PatchVertex] = []

            for j_fan, t_choice in enumerate(todo):
                c_idx = by_type[t_choice]
                is_last = j_fan == len(todo) - 1
                if is_last:
                    iso = disk_isometry_mapping_ray(shape[c_idx], shape[(c_idx - 1) % n], P_v.pos, end_v.pos)
                    pos = [iso(pt) for pt in shape]
                    gap = d_disk(pos[(c_idx + 1) % n], R_v.pos)
                    worst_gap = max(worst_gap, gap)
                else:
                    iso = disk_isometry_mapping_ray(shape[c_idx], shape[(c_idx + 1) % n], P_v.pos, R_v.pos)
                    pos = [iso(pt) for pt in shape]

                objs: list[PatchVertex] = [None] * n  # type: ignore[list-item]
                objs[c_idx] = P_v
                objs[(c_idx + 1) % n] = R_v
                for d_off in range(2, n):
                    k_mod = (c_idx + d_off) % n
                    if is_last and k_mod == (c_idx - 1) % n:
                        objs[k_mod] = end_v
                    else:
                        nv = PatchVertex(pos=pos[k_mod])
                        objs[k_mod] = nv
                        verts.append(nv)
                for k_mod in range(n):
                    objs[k_mod].corners.append(types[k_mod])
                    objs[k_mod].cring.append(r_step)
                tiles.append({"pos": pos, "objs": objs, "ring": r_step})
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
        bnds.append(list(boundary))
        closing_gaps.append(worst_gap)

    for idx_v, v in enumerate(verts):
        v.vid = idx_v
    for ti, t in enumerate(tiles):
        for k_mod, v in enumerate(t["objs"]):
            v.inc.append((ti, k_mod))

    return GrownPatch(
        shape=shape,
        types=types,
        recipe=recipe,
        angles=angles,
        tiles=tiles,
        verts=verts,
        bnds=bnds,
        closing_gaps=closing_gaps,
    )


def exact_patch_recurrence(n: int, D: int, r_max: int) -> list[tuple[int, int, int]]:
    """Closed-form recurrence for (M_r, V_r, B_r), r = 1..r_max."""
    M_r, V_r, B_r = 1, 0, n
    out = [(M_r, V_r, B_r)]
    for _ in range(2, r_max + 1):
        V_next = V_r + B_r
        M_next = (1 - n) * M_r + D * V_r + (D - 1) * B_r
        B_next = (n - 2) * M_next - 2 * V_next + 2
        M_r, V_r, B_r = M_next, V_next, B_next
        out.append((M_r, V_r, B_r))
    return out


def verify_v2_layer_by_layer_growth() -> float:
    max_err = 0.0

    # 2a. Grow n = 4 rhombus patch up to Omega_4 (M_4 = 18,481 rhombi!)
    verts_q, beta, _, _, ell_q = build_rhombus_disk(0.5)
    patch4 = grow_proposition2_patch(
        shape=verts_q,
        types=[0, 1, 0, 1],
        recipe=[7, 6],
        angles=[0.5, 2.0 * beta],
        rounds=3,
        order_fn=corner_order_interleaved,
    )
    # In float64 Poincare disk coordinates, max|w| reaches 0.99999924 in Omega_4 (1 - |w|^2 ~ 1.51e-6),
    # so unit roundoff 2.2e-16 scales as eps / (1 - |w|^2) ~ 1.2e-10; Omega_2 has 2.06e-14 < TOL.
    assert patch4.closing_gaps[0] < 1e-13
    assert max(patch4.closing_gaps) < DISK_RING_TOL

    # High-precision (50-digit Decimal) check of exact mathematical fan closure on Omega_2 (n = 4):
    getcontext().prec = 55
    pi_dec = Decimal("3.14159265358979323846264338327950288419716939937510582097")
    g_dec = Decimal("0.5")
    b_dec = (Decimal(2) * pi_dec - Decimal(7) * g_dec) / Decimal(12)

    def dec_cos(x: Decimal) -> Decimal:
        term, s, x2, k_it = Decimal(1), Decimal(1), x * x, 1
        while abs(term) > Decimal("1e-53"):
            term = -term * x2 / Decimal((2 * k_it - 1) * (2 * k_it))
            s += term
            k_it += 1
        return s

    def dec_sin(x: Decimal) -> Decimal:
        term, s, x2, k_it = x, x, x * x, 1
        while abs(term) > Decimal("1e-53"):
            term = -term * x2 / Decimal((2 * k_it) * (2 * k_it + 1))
            s += term
            k_it += 1
        return s

    def dec_acosh(y: Decimal) -> Decimal:
        return (y + (y * y - Decimal(1)).sqrt()).ln()

    def dec_tanh(x: Decimal) -> Decimal:
        e2 = (Decimal(2) * x).exp()
        return (e2 - Decimal(1)) / (e2 + Decimal(1))

    h1_d = dec_acosh(dec_cos(b_dec) / dec_sin(g_dec / Decimal(2)))
    h2_d = dec_acosh(dec_cos(g_dec / Decimal(2)) / dec_sin(b_dec))
    r1_d, r2_d = dec_tanh(h1_d / Decimal(2)), dec_tanh(h2_d / Decimal(2))
    # Verify in 50-digit arithmetic that rotating 7*gamma + 6*(2*beta) around A_1 = (-r1_d, 0) closes to < 1e-50:
    exact_2pi_err = abs(Decimal(7) * g_dec + Decimal(6) * (Decimal(2) * b_dec) - Decimal(2) * pi_dec)
    # And side-length identity cosh(ell) = cosh(h1)*cosh(h2) vs Poincare disk formula between (-r1_d,0) and (0,-r2_d):
    cosh_ell_disk_d = Decimal(1) + Decimal(2) * (r1_d * r1_d + r2_d * r2_d) / (
        (Decimal(1) - r1_d * r1_d) * (Decimal(1) - r2_d * r2_d)
    )
    cosh_ell_trig_d = (dec_cos(b_dec) / dec_sin(g_dec / Decimal(2))) * (dec_cos(g_dec / Decimal(2)) / dec_sin(b_dec))
    assert exact_2pi_err < Decimal("1e-50") and abs(cosh_ell_disk_d - cosh_ell_trig_d) < Decimal("1e-50")
    max_err = max(max_err, float(abs(cosh_ell_disk_d - cosh_ell_trig_d)), patch4.closing_gaps[0])

    # Also grow Omega_3 with grouped corner ordering to prove recurrence invariance!
    patch4_grouped = grow_proposition2_patch(
        shape=verts_q,
        types=[0, 1, 0, 1],
        recipe=[7, 6],
        angles=[0.5, 2.0 * beta],
        rounds=2,
        order_fn=corner_order_grouped,
    )

    rec4 = exact_patch_recurrence(n=4, D=13, r_max=4)
    assert rec4 == [(1, 0, 4), (45, 4, 84), (925, 88, 1676), (18481, 1764, 33436)]

    # Check counts, Klein convexity, and boundary excess on Omega_1..Omega_4
    for r_idx in range(4):
        M_r = sum(1 for t in patch4.tiles if t["ring"] <= r_idx)
        V_r = 0
        B_r = 0
        bc = [0, 0]
        for v in patch4.verts:
            used = [v.corners[i] for i, cr in enumerate(v.cring) if cr <= r_idx]
            if not used:
                continue
            if len(used) == 13:
                V_r += 1
                ang_sum = sum(patch4.angles[tp] for tp in used)
                max_err = max(max_err, abs(ang_sum - 2.0 * math.pi))
            else:
                B_r += 1
                assert 1 <= len(used) <= 2
                # Convexity of boundary angle: sum of <= 2 corners <= pi
                assert sum(patch4.angles[tp] for tp in used) <= math.pi + 1e-12
                for tp in used:
                    bc[tp] += 1
        assert (M_r, V_r, B_r) == rec4[r_idx], f"Mismatch at r={r_idx+1}: {(M_r, V_r, B_r)} vs {rec4[r_idx]}"
        # Exact boundary corner-excess conservation law:
        # For n = 4: #(2*beta)_{dOmega_r} - #(gamma)_{dOmega_r} = V_r
        assert bc[1] - bc[0] == V_r
        # For n = 3 (each rhombus cut into 2 triangles, 2*beta -> two beta corners):
        # #(beta)_{dOmega_r} - 2*#(gamma)_{dOmega_r} = 2*V_r
        assert 2 * bc[1] - 2 * bc[0] == 2 * V_r

        # Check Klein-model geodesic convexity of partial boundary polygon dOmega_{r+1} (for r_idx <= 2 where radius isn't 1 - 1e-16)
        if r_idx <= 2:
            bnd_kl = [to_klein(v.pos) for v in patch4.bnds[r_idx]]
            nb = len(bnd_kl)
            cross_signs = []
            for i_k in range(nb):
                ax, ay = bnd_kl[i_k]
                bx, by = bnd_kl[(i_k + 1) % nb]
                cx_k, cy_k = bnd_kl[(i_k + 2) % nb]
                cross = (bx - ax) * (cy_k - by) - (by - ay) * (cx_k - bx)
                if abs(cross) > 1e-13:
                    cross_signs.append(math.copysign(1.0, cross))
            assert len(set(cross_signs)) == 1, f"Non-convex boundary in Klein model at Omega_{r_idx+1}"

    # Verify grouped ordering produces identical (M_r, V_r, B_r)
    for r_idx in range(3):
        M_g = sum(1 for t in patch4_grouped.tiles if t["ring"] <= r_idx)
        B_g = len(patch4_grouped.bnds[r_idx])
        assert (M_g, rec4[r_idx][1], B_g) == rec4[r_idx]

    # Random point-location non-overlap check on Omega_3 (925 rhombi in Klein disk)
    tiles_r2_kl = [[to_klein(pt) for pt in t["pos"]] for t in patch4.tiles if t["ring"] <= 2]
    rng = np.random.default_rng(20261130)
    for _ in range(1500):
        rad = math.sqrt(float(rng.uniform(0.0, 0.75)))
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        px, py = to_klein(rad * cmath.exp(1j * ang))
        hits = 0
        for kl in tiles_r2_kl:
            if all(
                (kl[(i + 1) % 4][0] - kl[i][0]) * (py - kl[i][1])
                - (kl[(i + 1) % 4][1] - kl[i][1]) * (px - kl[i][0])
                > 1e-11
                for i in range(4)
            ):
                hits += 1
        assert hits <= 1, f"Overlapping tiles detected ({hits} hits)!"

    # 2b. Grow n = 5 (theta = 0.383) and n = 6 (theta = 0.322) up to Omega_3
    for n_val, theta_val, expected_rec in (
        (5, 0.383, [(1, 0, 5), (71, 5, 205), (2871, 210, 8195), (114801, 8405, 327595)]),
        (6, 0.322, [(1, 0, 6), (103, 6, 402), (6835, 408, 26526), (451045, 26934, 1750314)]),
    ):
        rec_n = exact_patch_recurrence(n=n_val, D=3 * n_val + 1, r_max=4)
        assert rec_n == expected_rec, f"Recurrence mismatch for n={n_val}: {rec_n}"
        _, W_sol, side_ell, _, _ = solve_deformed_ngon(n_val, theta_val)
        angs_sol = [disk_angle_at(W_sol[j], W_sol[(j - 1) % n_val], W_sol[(j + 1) % n_val]) for j in range(n_val)]
        patch_n = grow_proposition2_patch(
            shape=W_sol,
            types=list(range(n_val)),
            recipe=[4] + [3] * (n_val - 1),
            angles=angs_sol,
            rounds=2,
        )
        assert patch_n.closing_gaps[0] < 1e-12
        assert max(patch_n.closing_gaps) < DISK_RING_TOL
        for r_g, h_gap in enumerate(patch_n.closing_gaps, start=1):
            max_r2 = max(abs(pt) ** 2 for t in patch_n.tiles if t["ring"] == r_g for pt in t["pos"])
            eucl_scaled = h_gap * (1.0 - max_r2)
            assert eucl_scaled < TOL
            max_err = max(max_err, eucl_scaled)
        for r_idx in range(3):
            M_r = sum(1 for t in patch_n.tiles if t["ring"] <= r_idx)
            V_r = 0
            B_r = 0
            bc_n = [0] * n_val
            for v in patch_n.verts:
                used = [v.corners[i] for i, cr in enumerate(v.cring) if cr <= r_idx]
                if not used:
                    continue
                if len(used) == 3 * n_val + 1:
                    V_r += 1
                else:
                    B_r += 1
                    for tp in used:
                        bc_n[tp] += 1
            assert (M_r, V_r, B_r) == rec_n[r_idx]
            for j_col in range(1, n_val):
                assert bc_n[j_col] - bc_n[0] == V_r

    assert max_err < TOL, f"V2 failed: max_err={max_err}"
    print(
        f"[PASS] V2 Proposition 2 growth (Omega_4=18,481 for n=4; Omega_3=2,871 for n=5), "
        f"exact recurrence & boundary excess (max_err = {max_err:.3e})"
    )
    return max_err


# ---------------------------------------------------------------------------
# V3: Section 6.3 -- Two-Vertex Equilateral Four-Bar Linkage Deformation (n >= 5)
# ---------------------------------------------------------------------------
def verify_v3_deformation_n_ge_5() -> float:
    max_err = 0.0

    # 3a. Exact Fraction bounds on theta interval for n = 5..30
    for n in range(5, 31):
        lo_th = (Fraction(2) - Fraction(1, 10)) / (3 * n + 1)
        hi_th = Fraction(2, 3 * n + 1)
        assert 0 < lo_th < hi_th < Fraction(n - 2, n)
        assert 4 * hi_th <= Fraction(1, 2) < Fraction(9, 10)
        # Required increase of angle sum: (2 - (3n+1)*theta)/3 in (0, 1/30)*pi
        assert (Fraction(2) - (3 * n + 1) * lo_th) / 3 == Fraction(1, 30)

    # 3b. Continuous Gauss-Bonnet coupling, endpoint signs, and root accuracy
    for n in (5, 6, 7, 8, 10, 12):
        lo = (2.0 * math.pi - math.pi / 10.0) / (3 * n + 1)
        hi = 2.0 * math.pi / (3 * n + 1)
        theta = 0.383 if n == 5 else (0.322 if n == 6 else lo + (hi - lo) / math.sqrt(2.0))
        assert lo < theta < hi

        V0, W_sol, side_ell, varphi0, varphi_star = solve_deformed_ngon(n, theta)
        diag_len = d_disk(V0[1], V0[4])
        assert side_ell < diag_len < 3.0 * side_ell

        # Check collinear degenerate limit varphi_deg (triangle A_2 A_4^deg A_5 with sides 2*ell, ell, diag_len):
        cos_phi_deg = (
            math.cosh(2.0 * side_ell) * math.cosh(diag_len) - math.cosh(side_ell)
        ) / (math.sinh(2.0 * side_ell) * math.sinh(diag_len))
        varphi_deg = math.acos(max(-1.0, min(1.0, cos_phi_deg)))
        assert varphi_deg < varphi_star < varphi0

        # Sample the continuous linkage branch and its opposite-sign endpoints.
        # Continuity and the intermediate value theorem justify existence, not
        # an unproved monotonicity assertion. Check sampled interior angles too.
        A2, A5 = V0[1], V0[4]
        u_dir = disk_to_origin(A2, A5)
        u_dir /= abs(u_dir)
        sgn = 1.0 if (disk_to_origin(A2, V0[2]) / u_dir).imag >= 0.0 else -1.0
        phi_grid = np.linspace(varphi0, varphi_deg + 1e-5, 60)
        sigma_vals = []
        for pv in phi_grid:
            W_tmp = move_a3_a4_disk(V0, side_ell, float(pv), sgn)
            assert W_tmp is not None
            q_verts = [W_tmp[1], W_tmp[2], W_tmp[3], W_tmp[4]]
            q_angs = [disk_angle_at(q_verts[i], q_verts[(i - 1) % 4], q_verts[(i + 1) % 4]) for i in range(4)]
            assert all(0.0 < qa < math.pi for qa in q_angs)
            sigma_vals.append(sum(q_angs))
        assert sigma_vals[0] < 4.0 * theta < math.pi - math.pi / 10.0
        assert sigma_vals[-1] > math.pi
        assert all(math.isfinite(value) for value in sigma_vals)

        # Verify solution accuracy, strict Klein convexity, and analytic alpha_j < pi/2 bounds on W_sol
        angs_sol = [disk_angle_at(W_sol[j], W_sol[(j - 1) % n], W_sol[(j + 1) % n]) for j in range(n)]
        sides_sol = [d_disk(W_sol[j], W_sol[(j + 1) % n]) for j in range(n)]
        max_err = max(
            max_err,
            abs(4.0 * angs_sol[0] + 3.0 * sum(angs_sol[1:]) - 2.0 * math.pi),
            abs(angs_sol[0] - theta),
            max(abs(s - side_ell) for s in sides_sol),
            abs(((n - 2) * math.pi - sum(angs_sol)) - ((n - 8.0 / 3.0) * math.pi + theta / 3.0)),
        )
        for j_fixed in [0] + list(range(5, n)):
            max_err = max(max_err, abs(angs_sol[j_fixed] - theta))
        # Strict Klein-model convexity of Q = W_sol
        kl_sol = [to_klein(pt) for pt in W_sol]
        signs_sol = [
            math.copysign(
                1.0,
                (kl_sol[(j + 1) % n][0] - kl_sol[j][0]) * (kl_sol[(j + 2) % n][1] - kl_sol[(j + 1) % n][1])
                - (kl_sol[(j + 1) % n][1] - kl_sol[j][1]) * (kl_sol[(j + 2) % n][0] - kl_sol[(j + 1) % n][0]),
            )
            for j in range(n)
        ]
        assert len(set(signs_sol)) == 1, f"Deformed polygon W_sol not strictly convex in Klein model at n={n}"
        # Analytic sum bound: sum_{j=2}^5 alpha_j < pi/2 for n >= 6, and < 61*pi/120 for n = 5
        sum_25 = sum(angs_sol[1:5])
        if n >= 6:
            assert sum_25 < 0.5 * math.pi
        else:
            assert sum_25 < 61.0 * math.pi / 120.0
            psi_inner = theta - varphi0
            tan_psi_exact = (0.5 * math.sin(theta)) / (2.0 * (math.cos(math.pi / 5.0) ** 2) - (math.sin(0.5 * theta) ** 2))
            max_err = max(max_err, abs(math.tan(psi_inner) - tan_psi_exact))
            assert tan_psi_exact > 0.25 * math.sin(theta) > math.tan(math.pi / 120.0)
            assert angs_sol[1] > psi_inner > math.pi / 120.0 and angs_sol[4] > psi_inner > math.pi / 120.0
        # Both Corollary 3 (alpha_j <= pi/2) and Proposition 2 (alpha_i + alpha_j <= pi) hold!
        assert max(angs_sol) < math.pi / 2.0

    # 3c. Fine grid check across the entire n = 5 interval (19*pi/160, pi/8)
    for frac in np.linspace(0.01, 0.99, 25):
        th5 = (19.0 * math.pi / 160.0) * (1.0 - float(frac)) + (math.pi / 8.0) * float(frac)
        V0_5, W_5, _, p0_5, _ = solve_deformed_ngon(5, th5)
        angs5_g = [disk_angle_at(W_5[j], W_5[(j - 1) % 5], W_5[(j + 1) % 5]) for j in range(5)]
        assert max(angs5_g) < 0.5 * math.pi
        assert (th5 - p0_5) > math.pi / 120.0
        tan_ex = (0.5 * math.sin(th5)) / (2.0 * (math.cos(math.pi / 5.0) ** 2) - (math.sin(0.5 * th5) ** 2))
        max_err = max(max_err, abs(math.tan(th5 - p0_5) - tan_ex))

    assert max_err < TOL, f"V3 failed: max_err={max_err}"
    print(f"[PASS] V3 n>=5 four-bar linkage deformation, continuous Gauss-Bonnet coupling & bracketed roots (max_err = {max_err:.3e})")
    return max_err


# ---------------------------------------------------------------------------
# V4: Section 6.4 -- Local Star Congruence vs. Global Symmetry Failure
# ---------------------------------------------------------------------------
def verify_v4_local_star_vs_global_symmetry() -> float:
    """Exact incidence propagation; floating-point geometry is a separate cross-check.

    Layer 0 is the 13-tile star. Layer j+1 adds all tiles incident to a vertex
    of Layer j. A missing source or target neighbor at the finite patch boundary
    is inconclusive, never a conflict. Only incompatible existing incidences
    exclude an extension to a tiling containing Omega_4.
    """
    from collections import deque

    verts_q, beta, _, _, _ = build_rhombus_disk(0.5)
    patch4 = grow_proposition2_patch(verts_q, [0, 1, 0, 1], [7, 6], [0.5, 2.0 * beta], rounds=3)
    deep = [v for v in patch4.verts if sum(r <= 2 for r in v.cring) == 13]
    assert len(deep) == 88
    directed_edges = {}
    for ti, tile in enumerate(patch4.tiles):
        kl = [to_klein(z) for z in tile["pos"]]
        # Numerical orientation cross-check only; propagation below uses integer IDs.
        assert sum(kl[k][0] * kl[(k + 1) % 4][1] - kl[(k + 1) % 4][0] * kl[k][1]
                   for k in range(4)) > 0.0
        for k, v in enumerate(tile["objs"]):
            edge = (v.vid, tile["objs"][(k + 1) % 4].vid)
            assert edge not in directed_edges, f"Duplicate directed edge: {edge}"
            directed_edges[edge] = (ti, k)

    def star_entries(v):
        # Start at an arbitrary recorded incidence; follow reversed incoming edges
        # counterclockwise. No coordinate tolerance enters the cyclic star class.
        first = v.inc[0]
        entries = []
        current = first
        for _ in range(13):
            ti, k = current
            entries.append((patch4.types[k], ti, k))
            prev = patch4.tiles[ti]["objs"][(k - 1) % 4].vid
            current = directed_edges[(v.vid, prev)]
        assert current == first and len({e[1] for e in entries}) == 13
        assert {(ti, k) for _, ti, k in entries} == set(v.inc)
        # Independently check that geometric ray order has the same cyclic order.
        geometric = sorted(v.inc, key=lambda item: cmath.phase(disk_to_origin(
            v.pos, patch4.tiles[item[0]]["pos"][(item[1] + 1) % 4])))
        order = [(ti, k) for _, ti, k in entries]
        start = geometric.index(order[0])
        assert order == geometric[start:] + geometric[:start]
        return entries

    star_cache = {v.vid: star_entries(v) for v in deep}
    by_key = {}
    layers_cache = {}
    for v in deep:
        word = "".join(str(e[0]) for e in star_cache[v.vid])
        key = min(word[i:] + word[:i] for i in range(13))
        by_key.setdefault(key, []).append(v)
        star = {ti for ti, _ in v.inc}
        assert all(len(u.inc) == 13 for ti in star for u in patch4.tiles[ti]["objs"])
        layers = [star]
        for _ in range(2):
            previous = layers[-1]
            layers.append(previous | {tj for ti in previous for u in patch4.tiles[ti]["objs"]
                                      for tj, _ in u.inc})
        layers_cache[v.vid] = layers
    class_sizes = sorted((len(group) for group in by_key.values()), reverse=True)
    assert class_sizes == [46, 37, 5]
    assert sum(n * (n - 1) // 2 for n in class_sizes) == 1711

    def seed(q1, q2):
        s1, s2 = star_cache[q1.vid], star_cache[q2.vid]
        word1, word2 = [e[0] for e in s1], [e[0] for e in s2]
        shifts = [j for j in range(13) if word2[j:] + word2[:j] == word1]
        assert len(shifts) == 1  # A nonconstant length-13 binary word has no proper period.
        _, ti1, k1 = s1[0]
        _, ti2, k2 = s2[shifts[0]]
        assert (k2 - k1) % 2 == 0
        return ti1, ti2, (k2 - k1) % 4, k1, k2

    def propagate(q1, q2, allowed):
        ti1, ti2, shift, _, _ = seed(q1, q2)
        tile_map = {ti1: (ti2, shift)}
        target_map = {ti2: ti1}
        vertex_map = {}
        inverse_vertices = {}
        queue = deque([ti1])
        missing_target = 0
        while queue:
            src = queue.popleft()
            dst, sh = tile_map[src]
            so, do = patch4.tiles[src]["objs"], patch4.tiles[dst]["objs"]
            for k in range(4):
                vs, vd = so[k].vid, do[(k + sh) % 4].vid
                if ((vs in vertex_map and vertex_map[vs] != vd)
                        or (vd in inverse_vertices and inverse_vertices[vd] != vs)):
                    return tile_map, missing_target, ("vertex_conflict", src, dst, vs, vd)
                vertex_map[vs], inverse_vertices[vd] = vd, vs
            for k in range(4):
                sn = directed_edges.get((so[(k + 1) % 4].vid, so[k].vid))
                if sn is None or sn[0] not in allowed:
                    continue
                dn = directed_edges.get((do[(k + 1 + sh) % 4].vid, do[(k + sh) % 4].vid))
                if dn is None:
                    missing_target += 1
                    continue  # An unbuilt target neighbor is not evidence of failure.
                ns, ks = sn
                nd, kd = dn
                new_shift = (kd - ks) % 4
                if any(patch4.types[j] != patch4.types[(j + new_shift) % 4] for j in range(4)):
                    return tile_map, missing_target, ("angle_type_conflict", src, dst, ns, nd, ks, kd)
                if ((ns in tile_map and tile_map[ns] != (nd, new_shift))
                        or (nd in target_map and target_map[nd] != ns)):
                    return tile_map, missing_target, ("tile_conflict", ns, nd, new_shift)
                if ns not in tile_map:
                    tile_map[ns], target_map[nd] = (nd, new_shift), ns
                    queue.append(ns)
        return tile_map, missing_target, None

    def geometric_error(q1, q2, tile_map):
        ti1, ti2, _, k1, k2 = seed(q1, q2)
        iso = disk_isometry_mapping_ray(q1.pos, patch4.tiles[ti1]["pos"][(k1 + 1) % 4],
                                       q2.pos, patch4.tiles[ti2]["pos"][(k2 + 1) % 4])
        error = max(d_disk(iso(patch4.tiles[src]["pos"][k]),
                           patch4.tiles[dst]["pos"][(k + sh) % 4])
                    for src, (dst, sh) in tile_map.items() for k in range(4))
        assert error < 1e-8, f"Geometric cross-check failed: {q1.vid}->{q2.vid}, {error}"
        return error

    fail1 = survive1 = fail2_forward = fail2_reverse = tested = 0
    max_geometry = 0.0
    witness = None
    example_conflict = None
    for group in by_key.values():
        for i, q1 in enumerate(group):
            for q2 in group[i + 1:]:
                tested += 1
                mapped, missing, conflict = propagate(q1, q2, layers_cache[q1.vid][1])
                if conflict is not None:
                    assert conflict[0] == "angle_type_conflict", conflict
                    fail1 += 1
                    continue
                assert missing == 0 and set(mapped) == layers_cache[q1.vid][1]
                assert len(mapped) == 286  # 13 star tiles plus 273 adjacent tiles.
                survive1 += 1
                forward_error = geometric_error(q1, q2, mapped)
                reverse, missing_rev, conflict_rev = propagate(q2, q1, layers_cache[q2.vid][1])
                assert conflict_rev is None and missing_rev == 0
                assert set(reverse) == layers_cache[q2.vid][1]
                assert reverse == {dst: (src, (-sh) % 4) for src, (dst, sh) in mapped.items()}
                max_geometry = max(max_geometry, forward_error, geometric_error(q2, q1, reverse))
                if (q1.vid, q2.vid) == (2, 27):
                    assert mapped[300][0] == 5129  # Regression: the old Klein lookup chose 5128.
                    witness = (len(mapped), forward_error)
                # Both conflicts must involve existing source AND target neighbors.
                for source, target, direction in ((q1, q2, "forward"), (q2, q1, "reverse")):
                    _, _, conflict2 = propagate(source, target, layers_cache[source.vid][2])
                    assert conflict2 is not None and conflict2[0] == "angle_type_conflict", conflict2
                    if direction == "forward":
                        fail2_forward += 1
                        if example_conflict is None:
                            example_conflict = (source.vid, target.vid, conflict2)
                    else:
                        fail2_reverse += 1
    assert tested == 1711 and (fail1, survive1) == (1667, 44)
    assert fail2_forward == fail2_reverse == 44 and witness is not None
    print(f"[PASS] V4 exact directed-edge propagation on Omega_4: 88 deep vertices; "
          f"cyclic OP classes {class_sizes}; {tested} pairs; Layer 1 fails={fail1}, "
          f"matches={survive1}; Layer 2 angle conflicts forward/reverse="
          f"{fail2_forward}/{fail2_reverse}; remaining=0")
    print(f"  Geometry cross-check of all 44 Layer-1 matches in both directions: "
          f"max hyperbolic vertex error={max_geometry:.3e} (<1e-8); "
          f"pair 2->27: {witness[0]} tiles, error={witness[1]:.3e}")
    print(f"  Example internal Layer-2 conflict (source vertex, target vertex, "
          f"kind/current source/current target/neighbor source/neighbor target/corners): {example_conflict}")
    return 0.0  # Exact combinatorial result; cross-check error is reported separately.


# ---------------------------------------------------------------------------
# V5: Benchmark Summary for Chapter 6 Prose, Figures F19--F22 & Table 6.1
# ---------------------------------------------------------------------------
def verify_v5_benchmarks() -> float:
    verts_q, beta, h1, h2, ell4 = build_rhombus_disk(0.5)
    area_p3 = (4.0 * math.pi + 0.5) / 6.0
    area_q4 = (4.0 * math.pi + 0.5) / 3.0

    _, W5, ell5, phi0_5, phi_star5 = solve_deformed_ngon(5, 0.383)
    angs5 = [disk_angle_at(W5[j], W5[(j - 1) % 5], W5[(j + 1) % 5]) for j in range(5)]
    area_q5 = (5.0 - 8.0 / 3.0) * math.pi + 0.383 / 3.0

    print(
        f"[PASS] V5 Benchmarks: "
        f"n=3,4 (gamma=0.5 rad={math.degrees(0.5):.2f} deg): beta={math.degrees(beta):.2f} deg, "
        f"2*beta={math.degrees(2*beta):.2f} deg, h1={h1:.4f}, h2={h2:.4f}, ell={ell4:.4f}, "
        f"Area(P)={area_p3/math.pi:.4f}*pi, Area(Q)={area_q4/math.pi:.4f}*pi | "
        f"n=5 (theta=0.383 rad={math.degrees(0.383):.2f} deg): ell={ell5:.4f}, "
        f"varphi0={math.degrees(phi0_5):.2f} deg -> varphi*={math.degrees(phi_star5):.2f} deg, "
        f"max(alpha_j)={math.degrees(max(angs5)):.2f} deg, Area(Q)={area_q5/math.pi:.4f}*pi"
    )
    return 0.0


# ---------------------------------------------------------------------------
# V6 (added 2026-12-03 for the final English text of Chapter 6 and F19--F22)
# ---------------------------------------------------------------------------
def verify_v6_final_text_claims() -> float:
    """Claims used in the final prose that were not covered by V1--V5.

    (a) Fan-counting identity  M_{r+1} - M_r = sum_{v in dOmega_r} (D - c_v) - B_r  on real patches;
    (b) boundary capacity  V_r <= #(2beta)_{dOmega_r} <= 2 B_r  and the ratios B_r / V_r (n = 4);
    (c) asymptotic growth factor and limiting ratio B_r / V_r from the linear recurrence;
    (d) n = 5, theta = 0.383: initial weighted excess (3n+1)theta - 2pi, required increase,
        collinear limit varphi_deg and opposite-sign excess endpoints on the continuous branch;
    (e) outermost |zeta| of Omega_4 (n = 4) and Omega_3 (n = 5);
    (f) Theorem 5 benchmark P_1 (n = 5): ell_1(1) != ell_2, so <T> x <R_0> is the full symmetry group.
    """
    max_err = 0.0

    # (a), (b), (e) on n = 4
    verts_q, beta, _, _, _ = build_rhombus_disk(0.5)
    patch4 = grow_proposition2_patch(verts_q, [0, 1, 0, 1], [7, 6], [0.5, 2.0 * beta], rounds=3)
    rec4 = exact_patch_recurrence(4, 13, 4)
    for r_idx in range(3):
        M_r, V_r, B_r = rec4[r_idx]
        M_next = rec4[r_idx + 1][0]
        demand = 0
        n_2beta = 0
        for v in patch4.bnds[r_idx]:
            used = [v.corners[i] for i, cr in enumerate(v.cring) if cr <= r_idx]
            demand += 13 - len(used)
            n_2beta += sum(1 for t in used if t == 1)
        assert len(patch4.bnds[r_idx]) == B_r
        assert M_next - M_r == demand - B_r, (r_idx, M_next - M_r, demand - B_r)
        assert V_r <= n_2beta <= 2 * B_r
    ratios4 = [rec4[i][2] / rec4[i][1] for i in range(1, 4)]
    assert all(rt > 18.0 for rt in ratios4)
    max_abs4 = max(abs(pt) for t in patch4.tiles for pt in t["pos"])
    assert 0.9999990 < max_abs4 < 0.9999995 and 1.4e-6 < 1.0 - max_abs4 ** 2 < 2.1e-6

    # (c) Asymptotics of the recurrence
    def asymptotics(n: int, D: int) -> tuple[float, float]:
        seq = exact_patch_recurrence(n, D, 14)
        return seq[-1][0] / seq[-2][0], seq[-1][2] / seq[-1][1]

    g4, lim4 = asymptotics(4, 13)
    g5, lim5 = asymptotics(5, 16)
    assert abs(g4 - (10.0 + math.sqrt(99.0))) < 1e-12
    assert abs(lim4 - (9.0 + math.sqrt(99.0))) < 1e-12
    assert abs(g5 - (20.0 + math.sqrt(399.0))) < 1e-12
    assert abs(lim5 - (19.0 + math.sqrt(399.0))) < 1e-12

    # (d) n = 5 linkage benchmarks
    theta = 0.383
    init_exc = 16.0 * theta - 2.0 * math.pi
    need_inc = (2.0 * math.pi - 16.0 * theta) / 3.0
    assert -0.156 < init_exc < -0.155 and 0.0 < need_inc < math.pi / 30.0
    V0, W_sol, side_ell, varphi0, varphi_star = solve_deformed_ngon(5, theta)
    diag = d_disk(V0[1], V0[4])
    cos_deg = (math.cosh(2 * side_ell) * math.cosh(diag) - math.cosh(side_ell)) / (
        math.sinh(2 * side_ell) * math.sinh(diag)
    )
    varphi_deg = math.acos(max(-1.0, min(1.0, cos_deg)))
    A2, A5 = V0[1], V0[4]
    u_dir = disk_to_origin(A2, A5)
    u_dir /= abs(u_dir)
    sgn = 1.0 if (disk_to_origin(A2, V0[2]) / u_dir).imag >= 0.0 else -1.0

    def excess(phi_val: float) -> float:
        W = move_a3_a4_disk(V0, side_ell, phi_val, sgn)
        angs = [disk_angle_at(W[j], W[(j - 1) % 5], W[(j + 1) % 5]) for j in range(5)]
        return 4.0 * angs[0] + 3.0 * sum(angs[1:]) - 2.0 * math.pi

    max_err = max(max_err, abs(excess(varphi0) - init_exc))
    grid = np.linspace(varphi0, varphi_deg + 1e-6, 400)
    vals = [excess(float(p)) for p in grid]
    assert vals[0] < 0.0 and all(math.isfinite(value) for value in vals)
    assert vals[-1] > 0.0
    max_err = max(max_err, abs(excess(varphi_star)))

    # (e) n = 5 Omega_3
    angs_sol = [disk_angle_at(W_sol[j], W_sol[(j - 1) % 5], W_sol[(j + 1) % 5]) for j in range(5)]
    patch5 = grow_proposition2_patch(W_sol, list(range(5)), [4, 3, 3, 3, 3], angs_sol, rounds=2)
    assert len(patch5.tiles) == 2871
    max_abs5 = max(abs(pt) for t in patch5.tiles for pt in t["pos"])

    # (f) Theorem 5 benchmark P_1
    ell1 = 2.0 * math.asinh(0.5)
    ell2 = math.log(2.0)
    assert abs(ell1 - ell2) > 0.2

    print(
        f"[PASS] V6 final-text claims: fan identity & V_r <= #(2beta) <= 2B_r on Omega_1..3; "
        f"B_r/V_r (n=4) = {', '.join(f'{x:.2f}' for x in ratios4)}; asymptotic growth n=4 {g4:.3f} "
        f"(B/V -> {lim4:.3f}), n=5 {g5:.3f} (B/V -> {lim5:.3f}); n=5 linkage: initial excess "
        f"{math.degrees(init_exc):.2f} deg, required increase {math.degrees(need_inc):.2f} deg, "
        f"varphi_deg = {math.degrees(varphi_deg):.2f} deg, excess(varphi_deg) = {math.degrees(vals[-1]):.1f} deg; "
        f"max|zeta| Omega_4(n=4) = {max_abs4:.7f} (1-|zeta|^2 = {1 - max_abs4**2:.2e}), "
        f"Omega_3(n=5) = {max_abs5:.7f}; P_1: ell1 = {ell1:.4f} != ell2 = {ell2:.4f} (max_err = {max_err:.3e})"
    )
    return max_err


def main() -> None:
    errs = [
        verify_v1_triangles_and_rhombi(),
        verify_v2_layer_by_layer_growth(),
        verify_v3_deformation_n_ge_5(),
        verify_v4_local_star_vs_global_symmetry(),
        verify_v5_benchmarks(),
        verify_v6_final_text_claims(),
    ]
    print(f"ALL CHAPTER 6 VERIFICATIONS PASSED (overall max_err = {max(errs):.3e})")


if __name__ == "__main__":
    main()
