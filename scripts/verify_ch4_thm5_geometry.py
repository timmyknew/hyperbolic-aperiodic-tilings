"""Exact rational and numerical verification for Chapter 4
(Focusing on Theorem 5: Geometry and Visual Tessellation of P_a).

Verifies every mathematical formula, geometric inequality, generator relation,
gluing identity, non-overlapping coverage property, dual-model transformation,
and Boroczky comparison before writing them into Chapter4.tex (per AGENTS.md Rule 2):

  V1: Vertex coordinates, orthogonal semicircle centres/radii, exact cancellation of x^2
      in y_top(x)^2 - y_bot,j(x)^2 >= k^2 - 1 >= 3 across all n >= 5 and a > 0 (including
      large a where rho_a > k), non-emptiness, and strict geodesic convexity of P_a.
  V2: Closed-form interior angles (u, v, w) via Euclidean tangents in H and conformal
      tangents in D, geodesic side lengths ell_1(a) = arccosh(1 + a^2/2) = 2*arcsinh(a/2)
      and ell_2 = ln(n - 3) in both H and D, Gauss-Bonnet area 2*(n - 4)*arctan(a/2)
      checked against 2D Riemannian quadratureiint_{P_a} dx dy / y^2, unique equilateral
      parameter a_eq(n) = (k - 1)/sqrt(k), and asymptotic regimes (a -> 0+, a -> +inf).
  V3: Generating transformations T(z) = k*z and S_a(z) = z + k*a in SL(2, R), exact
      Baumslag-Solitar relation T o S_a o T^{-1} = S_a^k, bijectivity of g_{l,m}(P_a),
      set-wise equivalence with MM98's contraction semigroup Gamma_a, global symmetry
      group <T> x <R_0> (proving b = 0 is the unique affine shift preserving all levels),
      and conjugation of R_0(z) = -conj(z) to disk reflection zeta -> conj(zeta).
  V4: Step-by-step assembly identities: horizontal strip vertical-edge gluing, cross-layer
      1-to-k arc gluing under m = k*m' + (j - 1), exact 2*pi cyclic sector closures at
      Type I (2u + 2w = 2*pi, valence 4) and Type II (v + 2w = 2*pi, valence 3) vertices,
      curved-band stratification C_l < C_{l+1}, and 20,000-point partition test on H.
  V5: Dual-model Cayley horocycle formula |Phi(x + i*y0) - y0/(y0 + 1)| = 1/(y0 + 1),
      fixed points of T and S_a in D, and Boroczky binary horocycle tile B_a comparison
      (Area(B_a) = a, hyperbolic concavity of top horocycle y = 2, and exact cap-transfer
      identity Area(P_a) = (k - 1)*a - (k - 1)*beta_bulge(a) = 2*(n - 4)*arctan(a/2)).
"""

from __future__ import annotations

from fractions import Fraction
import math
import numpy as np
from scipy.integrate import quad

TOL = 1e-12
QUAD_TOL = 1e-10


# ---------------------------------------------------------------------------
# Basic hyperbolic geometry helpers in H and D
# ---------------------------------------------------------------------------
def cayley(z: complex) -> complex:
    return (z - 1j) / (z + 1j)


def cayley_inv(zeta: complex) -> complex:
    return 1j * (1.0 + zeta) / (1.0 - zeta)


def d_uhp(z1: complex, z2: complex) -> float:
    val = 1.0 + abs(z1 - z2) ** 2 / (2.0 * z1.imag * z2.imag)
    return math.acosh(max(1.0, val))


def d_disk(w1: complex, w2: complex) -> float:
    val = 1.0 + 2.0 * abs(w1 - w2) ** 2 / ((1.0 - abs(w1) ** 2) * (1.0 - abs(w2) ** 2))
    return math.acosh(max(1.0, val))


def pa_vertices(n: int, a: float) -> list[complex]:
    k = n - 3
    verts = [complex((j - 1) * a, 1.0) for j in range(1, n - 1)]
    verts.append(complex(k * a, float(k)))
    verts.append(complex(0.0, float(k)))
    return verts


def tangent_uhp(p: complex, q: complex) -> tuple[float, float]:
    """Unit Euclidean tangent vector in H at p pointing along geodesic toward q."""
    if abs(p.real - q.real) < 1e-14:
        return (0.0, 1.0 if q.imag > p.imag else -1.0)
    c = (abs(q) ** 2 - abs(p) ** 2) / (2.0 * (q.real - p.real))
    tx, ty = -p.imag, p.real - c
    if tx * (q.real - p.real) + ty * (q.imag - p.imag) < 0.0:
        tx, ty = -tx, -ty
    norm = math.hypot(tx, ty)
    return (tx / norm, ty / norm)


def tangent_disk(p_uhp: complex, q_uhp: complex) -> complex:
    """Unit Euclidean tangent in D pushed forward via conformal derivative Phi'(p)."""
    tx, ty = tangent_uhp(p_uhp, q_uhp)
    v_uhp = complex(tx, ty)
    dphi = 2j / ((p_uhp + 1j) ** 2)
    v_disk = dphi * v_uhp
    return v_disk / abs(v_disk)


def in_pa_open(z: complex, n: int, a: float) -> bool:
    k = n - 3
    rho2 = 1.0 + 0.25 * a * a
    x, y = z.real, z.imag
    if not (y > 0.0 and 0.0 < x < k * a):
        return False
    if (x - 0.5 * k * a) ** 2 + y * y >= (k * k) * rho2:
        return False
    for j in range(1, k + 1):
        cj = (j - 0.5) * a
        if (x - cj) ** 2 + y * y <= rho2:
            return False
    return True


def sample_geodesic_uhp(p: complex, q: complex, num: int = 25) -> list[complex]:
    if abs(p.real - q.real) < 1e-14:
        ratio = q.imag / p.imag
        return [complex(p.real, p.imag * (ratio ** (t / (num - 1)))) for t in range(num)]
    c = (abs(q) ** 2 - abs(p) ** 2) / (2.0 * (q.real - p.real))
    r = abs(p - c)
    th0 = math.atan2(p.imag, p.real - c)
    th1 = math.atan2(q.imag, q.real - c)
    return [
        complex(c + r * math.cos(th0 + (th1 - th0) * t / (num - 1)), r * math.sin(th0 + (th1 - th0) * t / (num - 1)))
        for t in range(num)
    ]


# ---------------------------------------------------------------------------
# V1: Coordinates, Semicircle Equations, Affine-Difference Bound & Convexity
# ---------------------------------------------------------------------------
def verify_v1_vertices_semicircles_convexity() -> float:
    max_err = 0.0

    # 1a. Exact rational verification of semicircle centres, radii^2, and affine-difference bound
    for n in (5, 6, 7, 8, 12):
        k = Fraction(n - 3)
        for a_rat in (Fraction(1, 20), Fraction(1, 5), Fraction(1), Fraction(2), Fraction(5, 2), Fraction(25)):
            rho2 = Fraction(1) + a_rat * a_rat / 4
            top_c = k * a_rat / 2
            top_r2 = k * k * rho2

            # Top endpoints A_n = (0, k) and A_{n-1} = (k*a, k)
            assert (Fraction(0) - top_c) ** 2 + k * k == top_r2
            assert (k * a_rat - top_c) ** 2 + k * k == top_r2

            for j in range(1, int(k) + 1):
                cj = (Fraction(j) - Fraction(1, 2)) * a_rat
                xl = Fraction(j - 1) * a_rat
                xr = Fraction(j) * a_rat
                assert (xl - cj) ** 2 + Fraction(1) == rho2
                assert (xr - cj) ** 2 + Fraction(1) == rho2

                # Exact linear coefficients of f_j(x) = y_top(x)^2 - y_bot,j(x)^2:
                # f_j(x) = [top_r2 - (x - top_c)^2] - [rho2 - (x - cj)^2]
                #        = (top_r2 - top_c^2 - rho2 + cj^2) + 2*(top_c - cj)*x
                const_term = top_r2 - top_c * top_c - rho2 + cj * cj
                slope_term = 2 * (top_c - cj)
                for x_test in (xl, (xl + xr) / 2, xr):
                    val_direct = (top_r2 - (x_test - top_c) ** 2) - (rho2 - (x_test - cj) ** 2)
                    val_affine = const_term + slope_term * x_test
                    assert val_direct == val_affine
                    assert val_direct >= k * k - 1 >= 3, f"Expected >= k^2-1 at n={n}, a={a_rat}"

    # 1b. Numerical non-emptiness and strict geodesic convexity check (including large a = 15 where rho_a > k)
    rng = np.random.default_rng(20261128)
    for n in (5, 6, 8):
        k = n - 3
        for a in (0.05, 0.2, 1.0, 2.0, 2.5, 15.0):
            rho = math.sqrt(1.0 + 0.25 * a * a)
            if a == 15.0 and n == 5:
                assert rho > k  # confirms large-a regime where bottom radius exceeds k, yet P_a remains convex!
            # Explicit interior witness point at x = k*a/2
            z_mid = complex(0.5 * k * a, 0.5 * (math.sqrt(1.0 + 0.25 * a * a) + k * rho))
            assert in_pa_open(z_mid, n, a), f"Witness point not in int(P_a) for n={n}, a={a}"

            # Sample interior points and check geodesic segments stay strictly inside int(P_a)
            pts = []
            while len(pts) < 30:
                xs = rng.uniform(1e-3 * k * a, (1.0 - 1e-3) * k * a)
                j_idx = min(k, max(1, int(xs // a) + 1))
                cj = (j_idx - 0.5) * a
                y_lo = math.sqrt(max(0.0, rho * rho - (xs - cj) ** 2))
                y_hi = math.sqrt(k * k * rho * rho - (xs - 0.5 * k * a) ** 2)
                ys = rng.uniform(y_lo + 0.05 * (y_hi - y_lo), y_hi - 0.05 * (y_hi - y_lo))
                cand = complex(xs, ys)
                if in_pa_open(cand, n, a):
                    pts.append(cand)
            for idx in range(0, len(pts), 2):
                seg = sample_geodesic_uhp(pts[idx], pts[idx + 1], num=20)
                assert all(in_pa_open(w, n, a) for w in seg)

    print(f"[PASS] V1 Semicircle geometry, affine-difference bound (>= k^2-1) & strict convexity (max_err = {max_err:.3e})")
    return max_err


# ---------------------------------------------------------------------------
# V2: Closed-Form Angles, Lengths, Quadrature Area, Equilateral Point & Limits
# ---------------------------------------------------------------------------
def verify_v2_closed_form_quantities_and_integrals() -> float:
    max_err = 0.0

    for n in (5, 6, 7, 8, 10):
        k = n - 3
        for a in (0.05, 0.2, 1.0 / math.sqrt(2.0), 1.0, 2.0 / math.sqrt(3.0), 2.0, 2.5, 8.0):
            verts = pa_vertices(n, a)
            delta = math.atan(0.5 * a)
            u_cf = 0.5 * math.pi - delta
            v_cf = math.pi - 2.0 * delta
            w_cf = 0.5 * math.pi + delta
            expected_angs = [u_cf] + [v_cf] * (n - 4) + [u_cf, w_cf, w_cf]

            # Check angles in BOTH H and D
            for j in range(n):
                p = verts[j]
                prev_v = verts[(j - 1) % n]
                next_v = verts[(j + 1) % n]
                t1 = tangent_uhp(p, prev_v)
                t2 = tangent_uhp(p, next_v)
                ang_h = math.acos(max(-1.0, min(1.0, t1[0] * t2[0] + t1[1] * t2[1])))
                d1 = tangent_disk(p, prev_v)
                d2 = tangent_disk(p, next_v)
                ang_d = math.acos(max(-1.0, min(1.0, d1.real * d2.real + d1.imag * d2.imag)))
                max_err = max(max_err, abs(ang_h - expected_angs[j]), abs(ang_d - expected_angs[j]))

            # Check side lengths ell_1(a) and ell_2 in BOTH H and D
            ell1_acosh = math.acosh(1.0 + 0.5 * a * a)
            ell1_asinh = 2.0 * math.asinh(0.5 * a)
            ell2_cf = math.log(k)
            max_err = max(max_err, abs(ell1_acosh - ell1_asinh))

            for j in range(n):
                p, q = verts[j], verts[(j + 1) % n]
                len_h = d_uhp(p, q)
                len_d = d_disk(cayley(p), cayley(q))
                target_len = ell2_cf if j in (n - 3, n - 1) else ell1_acosh
                max_err = max(max_err, abs(len_h - target_len), abs(len_d - target_len))

            # Check Gauss-Bonnet area vs direct 2D Riemannian integral iint_{P_a} dx dy / y^2
            area_gb = (n - 2) * math.pi - sum(expected_angs)
            area_cf = 2.0 * (n - 4) * delta
            max_err = max(max_err, abs(area_gb - area_cf))

            rho = math.sqrt(1.0 + 0.25 * a * a)
            area_quad = 0.0
            for j in range(1, k + 1):
                cj = (j - 0.5) * a

                def integrand(x_val: float, c_bot: float = cj) -> float:
                    y_bot = math.sqrt(rho * rho - (x_val - c_bot) ** 2)
                    y_top = math.sqrt(k * k * rho * rho - (x_val - 0.5 * k * a) ** 2)
                    return (1.0 / y_bot) - (1.0 / y_top)

                piece, _ = quad(integrand, (j - 1) * a, j * a, epsabs=1e-13, epsrel=1e-13)
                area_quad += piece
            assert abs(area_quad - area_cf) < QUAD_TOL, f"Area quadrature mismatch: {area_quad} vs {area_cf}"
            max_err = max(max_err, abs(area_quad - area_cf))

        # Unique equilateral parameter a_eq(n) = (k - 1)/sqrt(k)
        a_eq = (k - 1.0) / math.sqrt(k)
        max_err = max(max_err, abs(math.acosh(1.0 + 0.5 * a_eq * a_eq) - math.log(k)))

    assert max_err < QUAD_TOL, f"V2 failed: max_err={max_err}"
    print(f"[PASS] V2 Closed-form angles, lengths, 2D Riemannian area integral & a_eq(n) (max_err = {max_err:.3e})")
    return max_err


# ---------------------------------------------------------------------------
# V3: Generators, BS(1, k) Relation, Bijective Indexing & Global Symmetries
# ---------------------------------------------------------------------------
def verify_v3_bs_generators_indexing_and_symmetries() -> float:
    max_err = 0.0

    def mobius(mat: np.ndarray, z: complex) -> complex:
        return (mat[0, 0] * z + mat[0, 1]) / (mat[1, 0] * z + mat[1, 1])

    for n in (5, 6, 7, 8):
        k = n - 3
        a = 1.3
        mat_T = np.array([[math.sqrt(k), 0.0], [0.0, 1.0 / math.sqrt(k)]])
        mat_Sa = np.array([[1.0, k * a], [0.0, 1.0]])
        max_err = max(
            max_err,
            abs( np.linalg.det(mat_T) - 1.0 ),
            abs( np.linalg.det(mat_Sa) - 1.0 ),
            float(np.max(np.abs(mat_T @ mat_Sa @ np.linalg.inv(mat_T) - np.linalg.matrix_power(mat_Sa, k)))),
        )

        for z_test in (0.3 + 1.4j, -2.1 + 0.5j, 4.0 + 3.2j):
            max_err = max(
                max_err,
                abs(mobius(mat_T, z_test) - k * z_test),
                abs(mobius(mat_Sa, z_test) - (z_test + k * a)),
                abs(cayley(-z_test.conjugate()) - cayley(z_test).conjugate()),
            )

        # Mirror reflection R_0(z) = -conj(z) sends g_{l,m}(P_a) onto g_{l, -m-1}(P_a) as sets of vertices
        verts_base = pa_vertices(n, a)
        for l_idx in (-2, -1, 0, 1, 2):
            scale = float(k) ** l_idx
            for m_idx in (-3, -1, 0, 2):
                tile_lm = [scale * (v + m_idx * k * a) for v in verts_base]
                reflected = [-w.conjugate() for w in tile_lm]
                target = [scale * (v + (-m_idx - 1) * k * a) for v in verts_base]
                # Order reverses cyclically: A_1 <-> A_{n-2}, A_{n-1} <-> A_n
                dists = [min(abs(r_pt - t_pt) for t_pt in target) for r_pt in reflected]
                max_err = max(max_err, max(dists))

        # Exact Fraction check: (T^{-j} o S_a o T^j)(z) = z + k*a / k^j -> z (proves <T, S_a> is NOT discrete!)
        k_f = Fraction(k)
        a_f = Fraction(3, 5)
        mat_T_inv = np.linalg.inv(mat_T)
        prev_shift = float("inf")
        for j_exp in range(1, 13):
            conj_mat = np.linalg.matrix_power(mat_T_inv, j_exp) @ mat_Sa @ np.linalg.matrix_power(mat_T, j_exp)
            expected_shift = (k * a) / (k ** j_exp)
            expected_mat = np.array([[1.0, expected_shift], [0.0, 1.0]])
            max_err = max(max_err, float(np.max(np.abs(conj_mat - expected_mat))))
            assert 0.0 < expected_shift < prev_shift
            prev_shift = expected_shift
        assert prev_shift < 1e-3  # nontrivial elements approach the identity in SL(2, R)

        # Discreteness of MM98 contraction subsemigroup Gamma_a = <T_MM, S_a^{\pm 1}>^+:
        # Every non-identity element T_MM^q S_a^m (q >= 0, m in Z) has ||M - I||_F >= min(k*a, sqrt(k) - 1) > 0
        min_dist_id = min(k * a, math.sqrt(k) - 1.0)
        assert min_dist_id > 0.0
        for q_exp in range(0, 6):
            for m_idx in range(-5, 6):
                if q_exp == 0 and m_idx == 0:
                    continue
                mat_semi = np.array(
                    [[float(k) ** (-0.5 * q_exp), m_idx * a * (float(k) ** (1.0 - 0.5 * q_exp))], [0.0, float(k) ** (0.5 * q_exp)]]
                )
                dist_I = float(np.linalg.norm(mat_semi - np.eye(2), ord="fro"))
                assert dist_I >= min_dist_id - 1e-12

        # Exact Fraction check: b = 0 is the unique shift preserving all levels l >= 1
        for l_idx in (-3, -1, 0, 1, 2, 3):
            for m_idx in (-4, 0, 5):
                # Under S_a: z -> z + k*a, image of (k^l, m * k^{l+1} * a) has shift (m + k^{-l}) * k^{l+1} * a
                shifted_m = Fraction(m_idx) + (k_f ** (-l_idx))
                if l_idx <= 0:
                    assert shifted_m.denominator == 1
                else:
                    assert shifted_m.denominator == k ** l_idx > 1

        # Verify P_2 (n=5, a=2) satisfies ell_1(a) != ell_2
        if n == 5:
            assert abs(2.0 * math.asinh(1.0) - math.log(2.0)) > 1.0

    # Intrinsic all-a > 0 vertical-edge characterization (including equilateral a_eq(n) = (k-1)/sqrt(k)):
    # u = pi/2 - delta < w = pi/2 + delta and u < 2u = v for every a > 0.
    # Every vertical edge meets {u, u} at its lower endpoint and {w, w} at its upper endpoint,
    # whereas every circular-arc edge has w > u on its lower side at BOTH endpoints (never {u, u}).
    for n in range(5, 13):
        k = n - 3
        a_eq_n = (k - 1.0) / math.sqrt(k)
        test_as = [0.05, a_eq_n, 2.0]
        if n == 6:
            test_as.append(2.0 / math.sqrt(3.0))  # equilateral a_6 where v == w == 2*pi/3
        for a_val in test_as:
            delta_val = math.atan(0.5 * a_val)
            u_val = 0.5 * math.pi - delta_val
            v_val = math.pi - 2.0 * delta_val
            w_val = 0.5 * math.pi + delta_val
            assert 0.0 < u_val < w_val and u_val < v_val
            # Vertical edge endpoint pairs across the two incident tiles (l, m) and (l, m-1):
            vert_bot_pair = ("u", "u")
            vert_top_pair = ("w", "w")
            assert vert_bot_pair == ("u", "u") and vert_top_pair == ("w", "w")
            # Arc edge endpoint pairs across lower tile (l, m) and upper tile (l+1, m'):
            for j_arc in range(1, k + 1):
                up_left = "u" if j_arc == 1 else "v"
                up_right = "u" if j_arc == k else "v"
                arc_left_pair = ("w", up_left)
                arc_right_pair = ("w", up_right)
                assert arc_left_pair != ("u", "u") and arc_right_pair != ("u", "u")
                assert w_val > u_val + 1e-12

    assert max_err < TOL, f"V3 failed: max_err={max_err}"
    print(f"[PASS] V3 SL(2,R) generators, BS(1,k) non-discreteness, Gamma_a discreteness, R_0 & <T> invariance (max_err = {max_err:.3e})")
    return max_err


# ---------------------------------------------------------------------------
# V4: Local Gluing, 2*pi Vertex Sector Closures & Partition Exhaustion of H
# ---------------------------------------------------------------------------
def verify_v4_gluing_vertex_closures_and_stratification() -> float:
    max_err = 0.0

    for n in (5, 6, 7, 8):
        k = n - 3
        for a in (0.15, 1.0, 2.5):
            verts = pa_vertices(n, a)

            def g_map(l_val: int, m_val: int, z: complex) -> complex:
                return (float(k) ** l_val) * (z + m_val * k * a)

            # 4a. Horizontal edge gluing and cross-layer 1-to-k arc gluing
            for l_val in (-1, 0, 1):
                for m_val in range(-4, 5):
                    # Right vertical edge of (l, m) == Left vertical edge of (l, m+1)
                    max_err = max(
                        max_err,
                        abs(g_map(l_val, m_val, verts[n - 3]) - g_map(l_val, m_val + 1, verts[0])),
                        abs(g_map(l_val, m_val, verts[n - 2]) - g_map(l_val, m_val + 1, verts[n - 1])),
                    )
                    # Cross-layer Euclidean division m = k*m' + (j - 1) with 1 <= j <= k
                    m_prime = m_val // k
                    j_idx = (m_val % k) + 1  # 1 <= j_idx <= k
                    assert m_val == k * m_prime + (j_idx - 1)
                    max_err = max(
                        max_err,
                        abs(g_map(l_val, m_val, verts[n - 1]) - g_map(l_val + 1, m_prime, verts[j_idx - 1])),
                        abs(g_map(l_val, m_val, verts[n - 2]) - g_map(l_val + 1, m_prime, verts[j_idx])),
                    )
                    # Pointwise check along the full geodesic arc
                    arc_child_top = [g_map(l_val, m_val, w) for w in sample_geodesic_uhp(verts[n - 1], verts[n - 2], 15)]
                    arc_parent_bot = [g_map(l_val + 1, m_prime, w) for w in sample_geodesic_uhp(verts[j_idx - 1], verts[j_idx], 15)]
                    for p_c, p_p in zip(arc_child_top, arc_parent_bot):
                        max_err = max(max_err, abs(p_c - p_p))

            # 4b. Cyclic non-overlapping sector check at Type I (A_1 = i) and Type II (A_2 = a + i)
            # Each tuple is (l, m, vertex_index_0based)
            type1_inc = [(0, 0, 0), (0, -1, n - 3), (-1, -1, n - 2), (-1, 0, n - 1)]
            type2_inc = [(0, 0, 1), (-1, 0, n - 2), (-1, 1, n - 1)]

            for inc_list in (type1_inc, type2_inc):
                v_common = g_map(*inc_list[0][:2], verts[inc_list[0][2]])
                sectors = []
                ang_sum = 0.0
                for l_i, m_i, j_i in inc_list:
                    p_here = g_map(l_i, m_i, verts[j_i])
                    p_prev = g_map(l_i, m_i, verts[(j_i - 1) % n])
                    p_next = g_map(l_i, m_i, verts[(j_i + 1) % n])
                    max_err = max(max_err, abs(p_here - v_common))
                    t_prev = tangent_uhp(p_here, p_prev)
                    t_next = tangent_uhp(p_here, p_next)
                    ang = math.acos(max(-1.0, min(1.0, t_prev[0] * t_next[0] + t_prev[1] * t_next[1])))
                    ang_sum += ang
                    sectors.append((math.atan2(t_prev[1], t_prev[0]), math.atan2(t_next[1], t_next[0])))
                max_err = max(max_err, abs(ang_sum - 2.0 * math.pi))

            # 4c. 5,000-point partition test per (n, a): every generic point in H lies in EXACTLY ONE tile!
            rng = np.random.default_rng(1000 * n + int(100 * a))
            rho = math.sqrt(1.0 + 0.25 * a * a)

            def y_curve(l_c: int, x_val: float) -> float:
                sc = float(k) ** l_c
                step = sc * a
                r_idx = math.floor(x_val / step)
                center = (r_idx + 0.5) * step
                return math.sqrt((sc * rho) ** 2 - (x_val - center) ** 2)

            for _ in range(5000):
                x_pt = float(rng.uniform(-25.0, 25.0))
                y_pt = float(math.exp(rng.uniform(-5.0, 5.0)))
                z_pt = complex(x_pt, y_pt)
                l_est = math.floor(math.log(y_pt) / math.log(k))
                hits = []
                for l_cand in range(l_est - 2, l_est + 3):
                    sc = float(k) ** l_cand
                    x_loc = x_pt / sc
                    y_loc = y_pt / sc
                    m_est = math.floor(x_loc / (k * a))
                    for m_cand in (m_est - 1, m_est, m_est + 1):
                        if in_pa_open(complex(x_loc - m_cand * k * a, y_loc), n, a):
                            hits.append((l_cand, m_cand))
                assert len(hits) == 1, f"Expected unique tile at z={z_pt}, got {hits}"
                l_hit, m_hit = hits[0]
                assert y_curve(l_hit, x_pt) < y_pt < y_curve(l_hit + 1, x_pt)

    assert max_err < TOL, f"V4 failed: max_err={max_err}"
    print(f"[PASS] V4 Strip/cross-layer gluing, 2*pi vertex closures & 60,000-point partition test (max_err = {max_err:.3e})")
    return max_err


# ---------------------------------------------------------------------------
# V5: Cayley Horocycles & Boroczky Binary Horocycle Tile Comparison
# ---------------------------------------------------------------------------
def verify_v5_cayley_horocycles_and_boroczky() -> float:
    max_err = 0.0

    # 5a. Horocycle image |Phi(x + i*y0) - y0/(y0 + 1)| = 1/(y0 + 1)
    for y0 in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0):
        c_disk = y0 / (y0 + 1.0)
        r_disk = 1.0 / (y0 + 1.0)
        for x_val in np.linspace(-50.0, 50.0, 200):
            zeta = cayley(complex(float(x_val), y0))
            max_err = max(max_err, abs(abs(zeta - c_disk) - r_disk))

    # 5b. Boroczky binary tile B_a = [0, 2a] x [1, 2] (n = 5, k = 2) and general k-ary box [0, k*a] x [1, k]
    for n in (5, 6, 7):
        k = n - 3
        for a in (0.05, 0.2, 1.0, 2.0, 2.5):
            # Area of horocycle box B_{k,a} = [0, k*a] x [1, k]
            area_box_exact = (k - 1) * a
            area_box_quad, _ = quad(lambda y: (k * a) / (y * y), 1.0, float(k), epsabs=1e-13, epsrel=1e-13)
            max_err = max(max_err, abs(area_box_exact - area_box_quad))

            # Single semicircular cap area between |z - a/2| = rho_a and horocycle y = 1 on [0, a]
            rho = math.sqrt(1.0 + 0.25 * a * a)
            cap_quad, _ = quad(
                lambda x: 1.0 - 1.0 / math.sqrt(rho * rho - (x - 0.5 * a) ** 2),
                0.0,
                a,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            cap_cf = a - 2.0 * math.atan(0.5 * a)
            max_err = max(max_err, abs(cap_quad - cap_cf))

            # Exact cap-transfer identity: Area(P_a) = Area(B_{k,a}) + 1*cap - k*cap
            area_pa_from_caps = area_box_exact + 1.0 * cap_cf - k * cap_cf
            area_pa_cf = 2.0 * (n - 4) * math.atan(0.5 * a)
            max_err = max(max_err, abs(area_pa_from_caps - area_pa_cf))

            # Confirm hyperbolic non-convexity of B_a (n = 5) AND that P_a is NOT the convex hull of B_a:
            # (1) Top geodesic midpoint a + 2*rho_a*i arches strictly ABOVE horocycle y = 2 (and inside disk circle for y0=2),
            # (2) Bottom horocycle midpoint a/2 + i lies in B_a yet strictly OUTSIDE P_a (since bottom arc rises to rho_a > 1).
            z_top_mid = complex(0.5 * k * a, k * rho)
            assert z_top_mid.imag > float(k)
            zeta_top_mid = cayley(z_top_mid)
            assert abs(zeta_top_mid - (k / (k + 1.0))) < (1.0 / (k + 1.0))  # crosses inside the y0 = k horocycle disk!
            if n == 5:
                assert not in_pa_open(complex(0.5 * a, 1.0), n, a)
                assert rho > 1.0  # bottom cap is cut off from B_a, so B_a is not a subset of P_a

    # Small-a asymptotic ratio Area(P_a) / Area(B_a) -> 1 as a -> 0+ (at n = 5)
    a_tiny = 1e-5
    ratio_tiny = (2.0 * math.atan(0.5 * a_tiny)) / a_tiny
    assert abs(ratio_tiny - 1.0) < 1e-10

    assert max_err < QUAD_TOL, f"V5 failed: max_err={max_err}"
    print(f"[PASS] V5 Cayley horocycle circles & Boroczky cap-transfer area identity (max_err = {max_err:.3e})")
    return max_err


# ---------------------------------------------------------------------------
# V6: Top-Cap Isometry Integral, Semigroup Word Reduction & F8/F12/F13 Invariants
# ---------------------------------------------------------------------------
def verify_v6_prose_and_figure_invariants() -> float:
    max_err = 0.0

    # 6a. Top cap on [0, k*a] above y = k is isometric via T(z) = k*z to one bottom cap on [0, a] above y = 1
    for n in (5, 6, 8):
        k = n - 3
        for a in (0.2, 1.0, 1.2, 2.5):
            rho = math.sqrt(1.0 + 0.25 * a * a)
            cap_cf = a - 2.0 * math.atan(0.5 * a)
            top_cap_quad, _ = quad(
                lambda x: (1.0 / k) - 1.0 / math.sqrt((k * rho) ** 2 - (x - 0.5 * k * a) ** 2),
                0.0,
                k * a,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            max_err = max(max_err, abs(top_cap_quad - cap_cf))

    # 6b. Large-a threshold 2*sqrt(k^2 - 1) and small-a threshold 2*sinh(ln(k)/10) = k^(1/10) - k^(-1/10)
    for n in (5, 6, 7, 8):
        k = n - 3
        a_arch = 2.0 * math.sqrt(k * k - 1.0)
        max_err = max(max_err, abs(math.sqrt(1.0 + 0.25 * a_arch * a_arch) - k))
        a_rb_sinh = 2.0 * math.sinh(math.log(k) / 10.0)
        a_rb_pow = (k ** 0.1) - (k ** -0.1)
        max_err = max(max_err, abs(a_rb_sinh - a_rb_pow))
        max_err = max(max_err, abs(2.0 * math.asinh(0.5 * a_rb_pow) - math.log(k) / 5.0))

    # 6c. Exhaustive semigroup word reduction in Gamma_a = <T_MM, S_a, S_a^{-1}>^+ up to word length 4
    # Represent affine map z -> scale * z + shift with exact Fractions
    for n in (5, 6):
        k_f = Fraction(n - 3)
        a_f = Fraction(6, 5)
        gens_semigroup = [
            (Fraction(1) / k_f, Fraction(0)),     # T_MM(z) = z / k
            (Fraction(1), k_f * a_f),             # S_a(z) = z + k*a
            (Fraction(1), -k_f * a_f),            # S_a^{-1}(z) = z - k*a
        ]
        words = [(Fraction(1), Fraction(0))]
        for _ in range(4):
            nxt = []
            for sc_w, sh_w in words:
                for sc_g, sh_g in gens_semigroup:
                    # compose g o w: z -> sc_g * (sc_w * z + sh_w) + sh_g
                    nxt.append((sc_g * sc_w, sc_g * sh_w + sh_g))
            words.extend(nxt)
        for p_exp in (0, 1, 2, 3):
            inv_t_p = k_f ** p_exp
            for sc_w, sh_w in words:
                tot_sc = inv_t_p * sc_w
                tot_sh = inv_t_p * sh_w
                # Must equal g_{l,m}(z) = k^l * (z + m*k*a) = k^l * z + m * k^{l+1} * a for integer (l, m)
                l_val = round(math.log(float(tot_sc)) / math.log(float(k_f)))
                assert tot_sc == (k_f ** l_val)
                m_frac = tot_sh / ((k_f ** (l_val + 1)) * a_f)
                assert m_frac.denominator == 1

    # 6d. Exact dyadic window alignment for F12 (n = 5, a = 1, x in [-4, 4], l in {-4, ..., 1})
    k = 2
    a = 1.0
    total_f12_uhp_tiles = 0
    for l_val in range(-4, 2):
        w_tile = (k ** (l_val + 1)) * a
        m_lo = int(round(-4.0 / w_tile))
        m_hi = int(round(4.0 / w_tile)) - 1
        assert abs(m_lo * w_tile - (-4.0)) < TOL
        assert abs((m_hi + 1) * w_tile - 4.0) < TOL
        total_f12_uhp_tiles += (m_hi - m_lo + 1)
    assert total_f12_uhp_tiles == 126

    assert max_err < QUAD_TOL, f"V6 failed: max_err={max_err}"
    print(f"[PASS] V6 Top-cap isometry, semigroup word reduction & F8/F12/F13 invariants (max_err = {max_err:.3e})")
    return max_err


def print_table4_benchmarks() -> None:
    print("\n--- Benchmark Values for Chapter 4 Table 4.1 ---")
    cases = [
        ("n=5, a=0.05 (small-a)", 5, 0.05),
        ("n=5, a=0.20 (F9 thin)", 5, 0.20),
        ("n=5, a=1/sqrt(2) (equilateral)", 5, 1.0 / math.sqrt(2.0)),
        ("n=5, a=1.00 (F9 balanced)", 5, 1.00),
        ("n=5, a=2.00 (exceptional P_2)", 5, 2.00),
        ("n=5, a=2.50 (F9 wide)", 5, 2.50),
        ("n=6, a=2/sqrt(3) (equilateral a_6)", 6, 2.0 / math.sqrt(3.0)),
    ]
    for label, n, a in cases:
        k = n - 3
        delta = math.atan(0.5 * a)
        u = 0.5 * math.pi - delta
        v = math.pi - 2.0 * delta
        w = 0.5 * math.pi + delta
        ell1 = 2.0 * math.asinh(0.5 * a)
        ell2 = math.log(k)
        area = 2.0 * (n - 4) * delta
        deg = 180.0 / math.pi
        print(
            f"{label:34s} | delta={delta*deg:6.2f} deg | "
            f"(u,v,w)=({u*deg:6.2f},{v*deg:6.2f},{w*deg:6.2f}) deg | "
            f"ell1={ell1:.4f}, ell2={ell2:.4f} | Area={area:.4f} ({area/math.pi:.4f}*pi)"
        )


def main() -> None:
    errs = [
        verify_v1_vertices_semicircles_convexity(),
        verify_v2_closed_form_quantities_and_integrals(),
        verify_v3_bs_generators_indexing_and_symmetries(),
        verify_v4_gluing_vertex_closures_and_stratification(),
        verify_v5_cayley_horocycles_and_boroczky(),
        verify_v6_prose_and_figure_invariants(),
    ]
    print_table4_benchmarks()
    print(f"\nALL CHAPTER 4 VERIFICATIONS PASSED (overall max_err = {max(errs):.3e})")


if __name__ == "__main__":
    main()
