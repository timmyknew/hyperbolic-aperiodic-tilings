"""Numerical and algebraic verification for Chapter 2 (Preliminaries on Hyperbolic Geometry).

Verifies all formulas, identities, transformations, and concrete numerical examples
before they are written into Chapter 2 of the thesis:
  V1: Upper half-plane H metric, vertical & semicircular geodesic arc lengths,
      retraction shortest-path property, and closed-form cosh d_H formula.
  V2: Cayley transform Phi(z) = (z - i)/(z + i), inverse Phi^{-1}, landmark images,
      Riemannian metric pullback identity, and distance isometry d_D(Phi(z1), Phi(z2)) = d_H(z1, z2).
  V3: Hyperbolic disks in D: Euclidean radius r = tanh(R_h/2), circumference 2*pi*sinh(R_h),
      and area 2*pi*(cosh(R_h) - 1) compared against numerical integration.
  V4: Isometries of H: PSL(2,R) metric/distance invariance, parabolic translations tau_b,
      hyperbolic dilations sigma_lambda (and conjugation sigma_lambda o tau_b o sigma_lambda^{-1} = tau_{lambda*b}),
      elliptic rotations around i (and Cayley conjugation to disk rotations),
      plus orientation-reversing vertical reflections and semicircular inversions.
  V5: Gauss-Bonnet area formula Area(P) = (n - 2)*pi - sum(alpha_j) verified via 2D numerical
      quadrature on ideal triangles, asymptotic vertical-strip triangles, finite triangles,
      and a convex hyperbolic pentagon, plus triangle angle-to-side rigidity (hyperbolic law of cosines II).
"""

from __future__ import annotations

import math
import numpy as np
from scipy import integrate

TOL = 1e-12
QUAD_TOL = 1e-10


def d_H(z1: complex, z2: complex) -> float:
    """Hyperbolic distance in the upper half-plane H."""
    assert z1.imag > 0 and z2.imag > 0
    val = 1.0 + abs(z1 - z2) ** 2 / (2.0 * z1.imag * z2.imag)
    return math.acosh(max(1.0, val))


def d_D(w1: complex, w2: complex) -> float:
    """Hyperbolic distance in the Poincare disk D."""
    assert abs(w1) < 1.0 and abs(w2) < 1.0
    val = 1.0 + 2.0 * abs(w1 - w2) ** 2 / ((1.0 - abs(w1) ** 2) * (1.0 - abs(w2) ** 2))
    return math.acosh(max(1.0, val))


def phi(z: complex) -> complex:
    """Cayley transform Phi: H -> D, Phi(z) = (z - i)/(z + i)."""
    return (z - 1j) / (z + 1j)


def phi_inv(w: complex) -> complex:
    """Inverse Cayley transform Phi^{-1}: D -> H, Phi^{-1}(w) = i*(1 + w)/(1 - w)."""
    return 1j * (1.0 + w) / (1.0 - w)


def verify_v1_upper_half_plane() -> float:
    max_err = 0.0

    # 1a. Vertical geodesic segment z1 = x0 + i*y1, z2 = x0 + i*y2
    for x0 in (-2.5, 0.0, 3.7):
        for y1, y2 in ((0.4, 2.8), (3.5, 0.7), (1.0, math.e)):
            z1, z2 = complex(x0, y1), complex(x0, y2)
            exact_len = abs(math.log(y2 / y1))
            dist_val = d_H(z1, z2)
            quad_val, _ = integrate.quad(lambda y: 1.0 / y, min(y1, y2), max(y1, y2), epsabs=1e-13, epsrel=1e-13)
            max_err = max(max_err, abs(exact_len - dist_val), abs(exact_len - quad_val))

            # Retraction check: perturbed curve has strictly greater length
            eps = 0.35
            dy = y2 - y1
            perturbed_len, _ = integrate.quad(
                lambda t: math.hypot(eps * math.pi * math.cos(math.pi * t), dy) / (y1 + t * dy),
                0.0,
                1.0,
                epsabs=1e-13,
                epsrel=1e-13,
            )
            assert perturbed_len > exact_len + 1e-3, "Perturbed curve must be strictly longer than vertical geodesic"

            # Vertical backtracking check: x(t) == x0 identically, but non-monotone height
            y_lo, y_hi = min(y1, y2), max(y1, y2)
            y_over = y_hi * 1.4
            backtrack_len = math.log(y_over / y_lo) + math.log(y_over / y_hi)
            assert backtrack_len > exact_len + 0.5, "Backtracking vertical path must be strictly longer than geodesic"

    # 1b. Semicircular geodesic z(t) = x0 + rho * exp(i*t), t in [t1, t2] subset (0, pi)
    for x0, rho in ((-1.2, 1.5), (0.0, 1.0), (2.4, 3.2)):
        for t1, t2 in ((0.25, 1.1), (0.4, 2.6), (1.3, 2.9)):
            z1 = x0 + rho * np.exp(1j * t1)
            z2 = x0 + rho * np.exp(1j * t2)
            closed_arc = abs(math.log(math.tan(t2 / 2.0) / math.tan(t1 / 2.0)))
            quad_arc, _ = integrate.quad(lambda t: 1.0 / math.sin(t), t1, t2, epsabs=1e-13, epsrel=1e-13)
            dist_val = d_H(z1, z2)
            max_err = max(max_err, abs(closed_arc - quad_arc), abs(closed_arc - dist_val))

    assert max_err < TOL, f"V1 failed: max_err={max_err}"
    print(f"[PASS] V1 Upper half-plane geodesics & distance formula (max_err = {max_err:.3e})")
    return max_err


def verify_v2_cayley_and_disk() -> float:
    max_err = 0.0

    # 2a. Landmark mappings
    landmarks = [
        (1j, 0.0 + 0.0j),
        (0.0 + 0.0j, -1.0 + 0.0j),
        (1.0 + 0.0j, -1j),
        (-1.0 + 0.0j, 1j),
    ]
    for z_pt, expected_w in landmarks:
        max_err = max(max_err, abs(phi(z_pt) - expected_w))
    # Boundary R -> unit circle |Phi(x)| = 1
    for x in (-100.0, -3.5, -0.2, 0.0, 0.7, 4.2, 50.0):
        max_err = max(max_err, abs(abs(phi(complex(x, 0.0))) - 1.0))

    # 2b. Bijection, metric pullback 2*|Phi'(z)| / (1 - |Phi(z)|^2) == 1 / Im(z), and distance invariance
    test_pts = [
        complex(-3.1, 0.25),
        complex(-0.8, 1.4),
        complex(0.0, 1.0),
        complex(0.5, 0.6),
        complex(2.3, 3.7),
        complex(5.0, 0.9),
    ]
    for z in test_pts:
        w = phi(z)
        assert abs(w) < 1.0
        z_back = phi_inv(w)
        w_back = phi(z_back)
        phi_prime = 2j / ((z + 1j) ** 2)
        pullback_factor = 2.0 * abs(phi_prime) / (1.0 - abs(w) ** 2)
        target_factor = 1.0 / z.imag
        # Algebraic norm identity |Phi(z)|^2 = 1 - 4y / |z + i|^2
        norm_sq_formula = 1.0 - 4.0 * z.imag / (abs(z + 1j) ** 2)
        max_err = max(
            max_err,
            abs(z_back - z),
            abs(w_back - w),
            abs(pullback_factor - target_factor),
            abs(abs(w) ** 2 - norm_sq_formula),
        )

    for idx, z1 in enumerate(test_pts):
        for z2 in test_pts[idx + 1 :]:
            max_err = max(max_err, abs(d_D(phi(z1), phi(z2)) - d_H(z1, z2)))

    # 2c. Radial distance from 0 in D: d_D(0, r*exp(i*varphi)) = ln((1+r)/(1-r)) = 2*atanh(r)
    for r in (0.1, 0.5, 0.85, 0.99):
        for ang in (0.0, 1.1, -2.3):
            w = r * complex(math.cos(ang), math.sin(ang))
            d_rad = d_D(0j, w)
            max_err = max(
                max_err,
                abs(d_rad - math.log((1.0 + r) / (1.0 - r))),
                abs(math.tanh(d_rad / 2.0) - r),
            )

    # 2d. Horocycle circle image: Im(z) = y0 > 0 maps onto |zeta - y0/(y0+1)| = 1/(y0+1) \ {1}
    for y0 in (0.4, 1.0, 2.2, 5.0):
        c_horo = y0 / (y0 + 1.0)
        r_horo = 1.0 / (y0 + 1.0)
        for x_val in (-25.0, -2.0, -0.35, 0.0, 1.4, 40.0):
            w_pt = phi(complex(x_val, y0))
            max_err = max(max_err, abs(abs(w_pt - c_horo) - r_horo))
        # Hyperbolic circle around i of radius R_h in H: Euclidean center i*cosh(R_h), radius sinh(R_h)
    for r_h in (1.0, 2.0, 3.0):
        r_eucl = math.tanh(r_h / 2.0)
        for ang in (0.0, 0.8, 2.1, -1.4):
            z_pt = 1j * math.cosh(r_h) + math.sinh(r_h) * complex(math.cos(ang), math.sin(ang))
            max_err = max(max_err, abs(d_H(1j, z_pt) - r_h), abs(abs(phi(z_pt)) - r_eucl))

    assert max_err < TOL, f"V2 failed: max_err={max_err}"
    print(f"[PASS] V2 Cayley transform, horocycles & Poincare disk isometry (max_err = {max_err:.3e})")
    return max_err


def verify_v3_disk_compression() -> float:
    max_err = 0.0
    sample_table = {}

    for r_h in (1.0, 2.0, 3.0, 5.0, 8.0):
        r_e = math.tanh(r_h / 2.0)
        sample_table[r_h] = r_e
        circ_exact = 2.0 * math.pi * math.sinh(r_h)
        circ_from_re = 4.0 * math.pi * r_e / (1.0 - r_e ** 2)
        area_exact = 2.0 * math.pi * (math.cosh(r_h) - 1.0)
        area_quad, _ = integrate.quad(
            lambda s: 2.0 * math.pi * 4.0 * s / ((1.0 - s ** 2) ** 2),
            0.0,
            r_e,
            epsabs=1e-12,
            epsrel=1e-12,
        )
        rel_area_err = abs(area_exact - area_quad) / max(1.0, area_exact)
        rel_circ_err = abs(circ_exact - circ_from_re) / max(1.0, circ_exact)
        max_err = max(max_err, rel_area_err, rel_circ_err)

    assert max_err < TOL, f"V3 failed: max_err={max_err}"
    print(
        f"[PASS] V3 Hyperbolic disk formulas & boundary compression (max_rel_err = {max_err:.3e}; "
        f"R_h=2 -> r={sample_table[2.0]:.6f}, R_h=5 -> r={sample_table[5.0]:.6f})"
    )
    return max_err


def mobius(mat: tuple[float, float, float, float], z: complex) -> complex:
    m11, m12, m21, m22 = mat
    return (m11 * z + m12) / (m21 * z + m22)


def verify_v4_isometries() -> float:
    max_err = 0.0
    pts = [complex(-1.7, 0.5), complex(0.3, 1.2), complex(2.1, 2.8), complex(-0.4, 3.3)]

    # 4a. Representative SL(2,R) matrices: parabolic, hyperbolic, elliptic, generic
    theta = 0.73
    lam = 2.5
    b_shift = -1.8
    matrices = [
        (1.0, b_shift, 0.0, 1.0),  # tau_b
        (math.sqrt(lam), 0.0, 0.0, 1.0 / math.sqrt(lam)),  # sigma_lambda
        (math.cos(theta / 2), -math.sin(theta / 2), math.sin(theta / 2), math.cos(theta / 2)),  # elliptic around i
        (2.0, 1.0, 3.0, 2.0),  # generic det = 4 - 3 = 1
    ]

    for mat in matrices:
        m11, m12, m21, m22 = mat
        det = m11 * m22 - m12 * m21
        max_err = max(max_err, abs(det - 1.0))
        for z in pts:
            gz = mobius(mat, z)
            assert gz.imag > 0
            im_formula = z.imag / (abs(m21 * z + m22) ** 2)
            g_prime = 1.0 / ((m21 * z + m22) ** 2)
            max_err = max(
                max_err,
                abs(gz.imag - im_formula),
                abs(abs(g_prime) / gz.imag - 1.0 / z.imag),
            )
        for i_idx, z1 in enumerate(pts):
            for z2 in pts[i_idx + 1 :]:
                max_err = max(max_err, abs(d_H(mobius(mat, z1), mobius(mat, z2)) - d_H(z1, z2)))

    # 4b. Specific generator properties:
    # (i) Horocycle displacement vs hyperbolic distance under tau_b at height y0
    for b_val in (1.5, 4.0):
        for y0 in (0.5, 2.0, 10.0):
            d_val = d_H(complex(0.0, y0), complex(b_val, y0))
            d_closed = 2.0 * math.asinh(abs(b_val) / (2.0 * y0))
            max_err = max(max_err, abs(d_val - d_closed))

    # (ii) Dilation translation length along imaginary axis & conjugation sigma_lambda o tau_b o sigma_lambda^{-1} = tau_{lambda*b}
    for z in pts:
        lhs = lam * (z / lam + b_shift)
        rhs = z + lam * b_shift
        max_err = max(max_err, abs(lhs - rhs))
    max_err = max(max_err, abs(d_H(1j, lam * 1j) - abs(math.log(lam))))

    # (iii) Elliptic stabilizer of i conjugated by Phi to rotation around 0 in D:
    # For k_theta(z) = (cos(theta/2) z - sin(theta/2)) / (sin(theta/2) z + cos(theta/2)):
    # k_theta(i) = i, and Phi(k_theta(z)) = exp(-i*theta) * Phi(z) (or check +sin / -sin)
    ell_plus = (math.cos(theta / 2), math.sin(theta / 2), -math.sin(theta / 2), math.cos(theta / 2))
    for z in pts:
        # Check exact rotation sign for ell_plus:
        # (c z + s - i(-s z + c)) / (c z + s + i(-s z + c)) = ((c + i s)z + (s - i c)) / ((c - i s)z + (s + i c))
        # = e^{i theta/2}(z - i) / (e^{-i theta/2}(z + i)) = e^{i theta} Phi(z)!
        max_err = max(max_err, abs(phi(mobius(ell_plus, z)) - cmath_exp_i(theta) * phi(z)))

    # 4c. Orientation-reversing reflections: vertical reflection & circle inversion
    x0, rho = 0.8, 1.9
    vert_refl = lambda z: complex(2.0 * x0 - z.real, z.imag)
    circ_inv = lambda z: x0 + (rho ** 2) / (z.conjugate() - x0)
    for i_idx, z1 in enumerate(pts):
        for z2 in pts[i_idx + 1 :]:
            max_err = max(
                max_err,
                abs(d_H(vert_refl(z1), vert_refl(z2)) - d_H(z1, z2)),
                abs(d_H(circ_inv(z1), circ_inv(z2)) - d_H(z1, z2)),
            )
    # Fixed geodesic pointwise check
    for t in (0.3, 1.2, 2.5):
        z_arc = x0 + rho * complex(math.cos(t), math.sin(t))
        max_err = max(max_err, abs(circ_inv(z_arc) - z_arc))

    assert max_err < TOL, f"V4 failed: max_err={max_err}"
    print(f"[PASS] V4 Hyperbolic isometries (PSL(2,R), translations, dilations, rotations, reflections) (max_err = {max_err:.3e})")
    return max_err


def cmath_exp_i(ang: float) -> complex:
    return complex(math.cos(ang), math.sin(ang))


def verify_v5_gauss_bonnet_and_polygons() -> float:
    max_err = 0.0

    # 5a. Standard ideal triangle with vertices -1, 1, infinity: Area = pi
    ideal_area, _ = integrate.quad(
        lambda x: 1.0 / math.sqrt(1.0 - x * x), -1.0, 1.0, epsabs=1e-12, epsrel=1e-12
    )
    max_err = max(max_err, abs(ideal_area - math.pi))

    # 5b. Singly-asymptotic triangle bounded by x = x1, x = x2, vertex at infinity (angle 0),
    # and bottom semicircle |z - x0| = rho.
    # Let x1 = x0 - rho*cos(alpha1), x2 = x0 + rho*cos(alpha2) with alpha1, alpha2 in (0, pi).
    # Wait: check interior angle at z1 = x0 + rho*exp(i*(pi - alpha1?)):
    # At x = x0 + rho*cos(t) (t in (0, pi)), circle point is z(t) = (x0 + rho*cos t) + i*rho*sin t.
    # Unit upward tangent of vertical ray x = const is +i = (0, 1).
    # Tangent of semicircle pointing RIGHTWARD (as t decreases from t1 to t2):
    # dz/d(-t) = (rho*sin t, -rho*cos t), unit vector (sin t, -cos t).
    # Dot product with (0, 1) at left vertex t = t1 is -cos(t1), so interior angle alpha1 satisfies
    # cos(alpha1) = -cos(t1), i.e., t1 = pi - alpha1 -> x1 = x0 - rho*cos(alpha1).
    # At right vertex t = t2, tangent pointing LEFTWARD (increasing t) is (-rho*sin t2, rho*cos t2),
    # unit vector (-sin t2, cos t2); dot product with (0, 1) is +cos(t2), so cos(alpha2) = cos(t2),
    # i.e., t2 = alpha2 -> x2 = x0 + rho*cos(alpha2) (requiring t1 > t2, i.e., alpha1 + alpha2 < pi).
    x0, rho = 0.5, 2.0
    for alpha1, alpha2 in ((0.4, 0.7), (1.1, 1.3), (math.pi / 2, math.pi / 4)):
        assert alpha1 + alpha2 < math.pi
        x1 = x0 - rho * math.cos(alpha1)
        x2 = x0 + rho * math.cos(alpha2)
        # Double integral int_{x1}^{x2} int_{sqrt(rho^2 - (x-x0)^2)}^{infty} dy/y^2 dx
        strip_area, _ = integrate.dblquad(
            lambda y, x: 1.0 / (y * y),
            x1,
            x2,
            lambda x: math.sqrt(rho * rho - (x - x0) ** 2),
            lambda x: np.inf,
            epsabs=1e-11,
            epsrel=1e-11,
        )
        gb_area = math.pi - (alpha1 + alpha2 + 0.0)
        max_err = max(max_err, abs(strip_area - gb_area))

    # 5c. Finite hyperbolic triangle as difference of two singly-asymptotic triangles over [x1, x2]:
    # Bottom arc: center c_bot = 0.0, radius r_bot = 3.0; Top arc: center c_top = 0.4, radius r_top = 1.8
    # Choose [x1, x2] = [-0.6, 1.5] where top arc lies strictly above? Wait: we want top arc ABOVE bottom arc
    # or bottom arc BELOW top arc so triangle has vertices at x1 (vertical side?) No, a finite triangle with
    # NO vertical sides has 3 semicircular sides, OR 1 vertical side and 2 semicircular sides!
    # Let's construct a finite triangle with 1 vertical side on x = 0 (from y_low to y_high) and 2 semicircular arcs
    # meeting at a right vertex z3 = (x3, y3):
    # Bottom arc: |z|^2 = 1 (passes through i on x=0, orthogonal -> angle pi/2 at A = i).
    # Top arc: |z + 1|^2 = 5 (at x=0, y = 2 -> B = 2i; at z3: |z|^2=1 and |z+1|^2=5 => x^2+y^2=1 and x^2+2x+1+y^2=5 => 2x+2=5 impossible).
    # Instead use |z + 1|^2 = 2.5: at x=0, y_high = sqrt(1.5); intersection with |z|^2 = 1:
    # 1 + 2x + 1 = 2.5 => x3 = 0.25, y3 = sqrt(1 - 0.0625) = sqrt(15)/4 > 0!
    c_top, r_top = -1.0, math.sqrt(2.5)
    x3 = 0.25
    y3 = math.sqrt(15.0) / 4.0
    # Compute Euclidean (= hyperbolic) interior angles at the 3 vertices A=(0,1), B=(0,sqrt(1.5)), C=(x3,y3):
    # At A=(0,1): between +y=(0,1) and arc |z|=1 rightward tangent (1,0) -> alpha_A = pi/2.
    alpha_A = math.pi / 2.0
    # At B=(0,sqrt(1.5)): between -y=(0,-1) and arc |z+1|=r_top rightward tangent at (0, sqrt(1.5)):
    # Normal from (-1,0) to (0,sqrt(1.5)) is (1, sqrt(1.5)), so rightward tangent is (sqrt(1.5), -1)/sqrt(2.5).
    t_B = np.array([math.sqrt(1.5), -1.0]) / math.sqrt(2.5)
    alpha_B = math.acos(float(np.dot(np.array([0.0, -1.0]), t_B)))
    # At C=(x3,y3): tangent along bottom arc |z|=1 back toward A=(0,1) is (-y3, x3);
    # tangent along top arc |z+1|=r_top back toward B=(0,sqrt(1.5)) is (-(y3-0), x3 - (-1))? Wait:
    # Parameterize |z - c| = r by c + r*(cos t, sin t); increasing t moves LEFTWARD (toward smaller x):
    # d/dt = r*(-sin t, cos t) proportional to (-y, x - c).
    u_CA = np.array([-y3, x3 - 0.0])
    u_CA /= np.linalg.norm(u_CA)
    u_CB = np.array([-y3, x3 - c_top])
    u_CB /= np.linalg.norm(u_CB)
    alpha_C = math.acos(float(np.dot(u_CA, u_CB)))

    tri_area_quad, _ = integrate.dblquad(
        lambda y, x: 1.0 / (y * y),
        0.0,
        x3,
        lambda x: math.sqrt(1.0 - x * x),
        lambda x: math.sqrt(r_top * r_top - (x - c_top) ** 2),
        epsabs=1e-12,
        epsrel=1e-12,
    )
    tri_area_gb = math.pi - (alpha_A + alpha_B + alpha_C)
    max_err = max(max_err, abs(tri_area_quad - tri_area_gb))

    # 5d. Convex hyperbolic pentagon P_1 (n = 5, a = 1 from MM98 Theorem 5) via 2D quadrature vs Gauss-Bonnet:
    # For n = 5, a = 1: vertices A1 = i, A2 = 1 + i, A3 = 2 + i, A4 = 2 + 2i, A5 = 2i.
    # Bottom boundary on [0,1]: arc through i and 1+i -> center 0.5, radius sqrt(1.25);
    # Bottom boundary on [1,2]: arc through 1+i and 2+i -> center 1.5, radius sqrt(1.25);
    # Top boundary on [0,2]: arc through 2i and 2+2i -> center 1.0, radius sqrt(5.0).
    def y_bot_p5(x: float) -> float:
        c = 0.5 if x <= 1.0 else 1.5
        return math.sqrt(1.25 - (x - c) ** 2)

    def y_top_p5(x: float) -> float:
        return math.sqrt(5.0 - (x - 1.0) ** 2)

    p5_area_left, _ = integrate.dblquad(
        lambda y, x: 1.0 / (y * y), 0.0, 1.0, y_bot_p5, y_top_p5, epsabs=1e-12, epsrel=1e-12
    )
    p5_area_right, _ = integrate.dblquad(
        lambda y, x: 1.0 / (y * y), 1.0, 2.0, y_bot_p5, y_top_p5, epsabs=1e-12, epsrel=1e-12
    )
    p5_area_quad = p5_area_left + p5_area_right
    delta = math.atan(0.5)
    angles_p5 = [
        math.pi / 2.0 - delta,  # A1
        math.pi - 2.0 * delta,  # A2
        math.pi / 2.0 - delta,  # A3
        math.pi / 2.0 + delta,  # A4
        math.pi / 2.0 + delta,  # A5
    ]
    p5_area_gb = (5 - 2) * math.pi - sum(angles_p5)
    max_err = max(max_err, abs(p5_area_quad - p5_area_gb), abs(p5_area_gb - 2.0 * delta))

    # 5e. Hyperbolic Law of Cosines II & regular n-gon angle-to-side bijection
    # Check finite triangle ABC side lengths match angles via cosh(side_opp) = (cos A cos B + cos C)/(sin A sin B)
    A_pt = complex(0.0, 1.0)
    B_pt = complex(0.0, math.sqrt(1.5))
    C_pt = complex(x3, y3)
    len_a = d_H(B_pt, C_pt)  # opposite A
    len_b = d_H(A_pt, C_pt)  # opposite B
    len_c = d_H(A_pt, B_pt)  # opposite C
    max_err = max(
        max_err,
        abs(math.cosh(len_a) - (math.cos(alpha_B) * math.cos(alpha_C) + math.cos(alpha_A)) / (math.sin(alpha_B) * math.sin(alpha_C))),
        abs(math.cosh(len_b) - (math.cos(alpha_A) * math.cos(alpha_C) + math.cos(alpha_B)) / (math.sin(alpha_A) * math.sin(alpha_C))),
        abs(math.cosh(len_c) - (math.cos(alpha_A) * math.cos(alpha_B) + math.cos(alpha_C)) / (math.sin(alpha_A) * math.sin(alpha_B))),
    )

    # Regular n-gon: for n >= 3 and any interior angle alpha in (0, (n-2)*pi/n),
    # cos(pi/n) / sin(alpha/2) > 1 strictly because sin(alpha/2) < sin((n-2)*pi/(2n)) = cos(pi/n).
    for n_sides in (3, 4, 5, 7):
        eucl_angle = (n_sides - 2) * math.pi / n_sides
        for frac in (0.1, 0.5, 0.95):
            alpha_reg = frac * eucl_angle
            ratio = math.cos(math.pi / n_sides) / math.sin(alpha_reg / 2.0)
            assert ratio > 1.0, "Regular hyperbolic n-gon cosh(ell/2) ratio must exceed 1"

    # Non-uniqueness of equiangular hyperbolic quadrilaterals (n = 4):
    # Four geodesics in D orthogonal to the real/imaginary axes at +-tanh(a/2), +-i*tanh(b/2)
    # have centers (+-coth(a), 0) with radius csch(a) and (0, +-coth(b)) with radius csch(b).
    # Solving sinh(a)*sinh(b) = cos(alpha) yields a continuous family of pairwise non-congruent
    # hyperbolic quadrilaterals with identical interior angles (alpha, alpha, alpha, alpha).
    alpha_quad = math.pi / 3.0  # cos(alpha) = 0.5
    lambert_a_vals = (0.4, 0.7, 1.2)
    side_pairs = []
    for a_half in lambert_a_vals:
        b_half = math.asinh(math.cos(alpha_quad) / math.sinh(a_half))
        c1, r1 = 1.0 / math.tanh(a_half), 1.0 / math.sinh(a_half)  # circle (x - c1)^2 + y^2 = r1^2
        c2, r2 = 1.0 / math.tanh(b_half), 1.0 / math.sinh(b_half)  # circle x^2 + (y - c2)^2 = r2^2
        # Intersect the two circles in the first quadrant inside D:
        # Subtracting (x^2 + y^2 - 2 c1 x + 1 = 0) and (x^2 + y^2 - 2 c2 y + 1 = 0) gives c1 x = c2 y!
        # Let x = t * c2, y = t * c1 => (c1^2 + c2^2) t^2 - 2 c1 c2 t + 1 = 0 (smaller root lies in D).
        A_q = c1 * c1 + c2 * c2
        B_q = -2.0 * c1 * c2
        disc = B_q * B_q - 4.0 * A_q
        assert disc > 0.0
        t_root = (-B_q - math.sqrt(disc)) / (2.0 * A_q)
        vx, vy = t_root * c2, t_root * c1
        v_q1 = complex(vx, vy)
        assert abs(v_q1) < 1.0
        # Verify v_q1 lies on both orthogonal circles and compute conformal interior angle at v_q1:
        max_err = max(max_err, abs(math.hypot(vx - c1, vy) - r1), abs(math.hypot(vx, vy - c2) - r2))
        # Inward tangent along right edge (downward, toward x-axis): from normal (vx-c1, vy) rotate CW -> (vy, c1-vx) -> downward is (-vy, vx-c1)?
        # Wait: (vx - c1) < 0 and vy > 0, so (vy, c1 - vx) has y-comp > 0 (upward); downward inward tangent is (-vy, vx - c1) wait:
        # Check dot product of (vx-c1, vy) with (-vy, vx-c1) = 0, and y-comp is vx - c1 < 0 (downward, toward interior!).
        t_right = np.array([-vy, vx - c1])
        t_right /= np.linalg.norm(t_right)
        # Inward tangent along top edge (leftward, toward y-axis): normal is (vx, vy - c2) with vx > 0, vy - c2 < 0.
        # Orthogonal vector with x-comp < 0 (leftward, toward interior) is (vy - c2, -vx).
        t_top = np.array([vy - c2, -vx])
        t_top /= np.linalg.norm(t_top)
        ang_q1 = math.acos(float(np.dot(t_right, t_top)))
        max_err = max(max_err, abs(ang_q1 - alpha_quad))
        # Compute actual hyperbolic side lengths between adjacent vertices in D:
        side_vert = d_D(v_q1, v_q1.conjugate())
        side_horiz = d_D(v_q1, complex(-vx, vy))
        side_pairs.append(tuple(sorted((side_horiz, side_vert))))
    # Verify the three equiangular quadrilaterals are genuinely pairwise non-congruent
    for i_q in range(len(side_pairs)):
        for j_q in range(i_q + 1, len(side_pairs)):
            diff_q = max(abs(side_pairs[i_q][0] - side_pairs[j_q][0]), abs(side_pairs[i_q][1] - side_pairs[j_q][1]))
            assert diff_q > 0.25, "Equiangular quadrilaterals should have distinct side-length pairs"

    assert max_err < QUAD_TOL, f"V5 failed: max_err={max_err}"
    print(f"[PASS] V5 Gauss-Bonnet quadrature (ideal, strip, finite triangle, pentagon) & rigidity (max_err = {max_err:.3e})")
    return max_err


def main() -> None:
    errs = [
        verify_v1_upper_half_plane(),
        verify_v2_cayley_and_disk(),
        verify_v3_disk_compression(),
        verify_v4_isometries(),
        verify_v5_gauss_bonnet_and_polygons(),
    ]
    print(f"ALL CHAPTER 2 VERIFICATIONS PASSED (overall max_err = {max(errs):.3e})")


if __name__ == "__main__":
    main()
