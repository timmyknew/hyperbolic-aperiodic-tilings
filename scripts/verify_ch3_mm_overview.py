"""Numerical, rational, and combinatorial verification for Chapter 3
(Overview of Margulis and Mozes's Paper).

Verifies all mathematical statements, reductions, parameter bounds, and
combinatorial identities referenced in Chapter 3 of the thesis
before writing them into the thesis (per AGENTS.md Rule 2):

  V1: Compact hyperbolic quotient area quantization Area(Gamma \\ H^2) = -2*pi*chi(S)
      for orientable (g >= 2) and non-orientable (d >= 3) closed surfaces, plus
      combinatorial Gauss-Bonnet invariance under arbitrary polygonal decompositions
      including non-edge-to-edge T-junctions ( ruling out Area(P) not in Q*pi, Lemma 1 ).
  V2: Exact combinatorial reduction of Corollary 3 (c_j >= 3, sum c_j alpha_j = 2*pi,
      alpha_j <= pi/2) to Proposition 2 conditions (2) and (3) for n = 4..8 and all
      triples (j_1, j_2, j_3) in {1..n}^3 (with repetition allowed).
  V3: Theorem 4 angle prescriptions and deformation bounds:
      (a) n = 3, 4 isosceles triangle P (gamma, beta, beta) and equilateral rhombus Q
          (gamma, 2*beta, gamma, 2*beta) under 7*gamma + 12*beta = 2*pi;
      (b) n = 5..20 regular n-gon angle interval ((2*pi - pi/10)/(3n+1), 2*pi/(3n+1)),
          chord inequality b > a_side, initial sum 4*theta < pi - pi/10, and explicit
          two-vertex equilateral deformation hitting 4*alpha_1 + 3*sum_{j>=2} alpha_j = 2*pi.
  V4: Theorem 5 semigroup vs. BS(1, n-3) closed-form indexing equivalence
      (reconciling MM98's Tz = z/(n-3) with thesis Tz = (n-3)z) and exact verification
      of MM98's small-a red-blue edge matching hypotheses (x < y/5 and local angle sums).
  V5: Theorem 6 double-counting identity (tile-by-tile frequency in F vs. vertex-by-vertex
      frequency in conv(C)) and LP verification on both MM98's Theorem 4 rhombus Q
      (f_Q = (1/2, 1/2) vs. C = {(7/13, 6/13)}) and Theorem 5 polygon P_a.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog

TOL = 1e-12


# ---------------------------------------------------------------------------
# Hyperbolic disk helpers (for V3 numerical regular n-gon & deformation check)
# ---------------------------------------------------------------------------
def d_disk(w1: complex, w2: complex) -> float:
    val = 1.0 + 2.0 * abs(w1 - w2) ** 2 / ((1.0 - abs(w1) ** 2) * (1.0 - abs(w2) ** 2))
    return math.acosh(max(1.0, val))


def disk_to_origin(p: complex, z: complex) -> complex:
    return (z - p) / (1.0 - p.conjugate() * z)


def disk_from_origin(p: complex, z: complex) -> complex:
    return (z + p) / (1.0 + p.conjugate() * z)


def disk_angle_at(p: complex, q1: complex, q2: complex) -> float:
    u1 = disk_to_origin(p, q1)
    u2 = disk_to_origin(p, q2)
    ang = abs(math.atan2((u2 / u1).imag, (u2 / u1).real))
    return ang


def verify_v1_compact_quotient_gauss_bonnet() -> float:
    """Verify Area(Gamma \\ H^2) = -2*pi*chi(S) in 2*pi*Z^+ subset pi*Z, including T-junctions."""
    max_err = 0.0

    # 1a. Orientable genus g >= 2 and non-orientable demigenus d >= 3
    for g in range(2, 12):
        chi = 2 - 2 * g
        area_mult_of_pi = -2 * chi  # 4*(g - 1)
        assert area_mult_of_pi == 4 * (g - 1) and area_mult_of_pi > 0 and area_mult_of_pi % 2 == 0

    for d_nonorient in range(3, 12):
        chi = 2 - d_nonorient
        area_mult_of_pi = -2 * chi  # 2*(d - 2)
        assert area_mult_of_pi == 2 * (d_nonorient - 2) and area_mult_of_pi > 0

    # 1b. Combinatorial Gauss-Bonnet identity with T-junctions on a closed surface S:
    # Suppose S is decomposed into M geodesic polygons P_1..P_M, where P_p has n_p sides (before subdivision).
    # Suppose V_true vertices are pure polygon-vertex junctions (total corner angle sum = 2*pi each)
    # and V_T vertices are T-junctions where >=1 polygon vertices meet the interior of a single polygon side
    # (the straight side contributes angle pi, so the incident polygon corners sum to pi, while subdividing
    # that side into +1 additional 1-cell of the CW complex!).
    # Wait: if k_v >= 1 T-junctions lie along open sides, more generally at each 0-cell v of the subdivided
    # cell complex (V = V_true + V_T total 0-cells), let tau_v in {0, 1} be the number of polygon-side interiors
    # passing through v:
    #   - Each polygon p with n_p original sides gets subdivided at T-junctions: total subdivided boundary
    #     edges summed over all polygons is (sum_p n_p) + (sum_v tau_v). Since each 1-cell of S bounds 2 half-edges:
    #       2 * E = sum_p n_p + sum_v tau_v.
    #   - At each 0-cell v, the polygon interior corners sum to (2 - tau_v)*pi.
    #   - Summing Gauss-Bonnet Area(P_p) = (n_p - 2)*pi - sum(angles of P_p) over p = 1..M gives:
    #       sum_p Area(P_p) = pi * sum_p (n_p - 2) - pi * sum_v (2 - tau_v)
    #                       = pi * (2*E - sum_v tau_v - 2*M - 2*V + sum_v tau_v)
    #                       = -2*pi * (V - E + M) = -2*pi * chi(S) !
    rng = np.random.default_rng(20261126)
    for _ in range(50):
        g = int(rng.integers(2, 7))
        chi = 2 - 2 * g
        M = int(rng.integers(4, 20))
        n_sides = rng.integers(3, 9, size=M)
        V_T = int(rng.integers(0, 10))
        sum_np = int(np.sum(n_sides))
        # Ensure sum_np + V_T is even to represent a valid 2-to-1 edge pairing
        if (sum_np + V_T) % 2 == 1:
            V_T += 1
        E = (sum_np + V_T) // 2
        V = E - M + chi
        if V <= V_T:
            continue
        V_true = V - V_T
        total_poly_angle_sum = (2.0 * V_true + 1.0 * V_T) * math.pi
        sum_gb_areas = sum((int(np_i) - 2) * math.pi for np_i in n_sides) - total_poly_angle_sum
        target_surface_area = -2.0 * math.pi * chi
        max_err = max(max_err, abs(sum_gb_areas - target_surface_area))

    assert max_err < TOL, f"V1 failed: max_err={max_err}"
    print(f"[PASS] V1 Compact quotient Gauss-Bonnet quantization & T-junction invariance (max_err = {max_err:.3e})")
    return max_err


def verify_v2_prop2_cor3_reduction() -> float:
    """Verify Corollary 3 => Proposition 2 for all triples (j1, j2, j3) with repetition."""
    checked_triples = 0
    for n in range(4, 9):
        # Representative c_j >= 3 profiles (including Theorem 4's (4, 3, ..., 3))
        c_profiles = [
            [3] * n,
            [4] + [3] * (n - 1),
            [5, 4] + [3] * (n - 2),
        ]
        for c_vec in c_profiles:
            assert all(cj >= 3 for cj in c_vec)
            # Construct positive rational multiples of pi summing to 2*pi with alpha_j <= pi/2
            # e.g. equal weights w_j > 0 -> alpha_j = 2*pi * w_j / sum(c_m w_m)
            weights = [Fraction(1, 1 + (j % 2)) for j in range(n)]
            denom = sum(Fraction(c_vec[j]) * weights[j] for j in range(n))
            alphas = [Fraction(2) * weights[j] / denom for j in range(n)]  # in units of pi
            assert all(a <= Fraction(1, 2) for a in alphas)
            assert sum(c_vec[j] * alphas[j] for j in range(n)) == Fraction(2)

            # Check Prop 2(2): alpha_{j1} + alpha_{j2} <= 1 (in units of pi)
            for j1, j2 in product(range(n), repeat=2):
                assert alphas[j1] + alphas[j2] <= Fraction(1)

            # Check Prop 2(3): every (j1, j2, j3) extends to multiset of size s > 3 summing to 2 (in units of pi)
            for triple in product(range(n), repeat=3):
                rem = list(c_vec)
                for idx in triple:
                    rem[idx] -= 1
                assert all(r >= 0 for r in rem), "c_j >= 3 guarantees non-negative remainder"
                ext = []
                for idx, count in enumerate(rem):
                    ext.extend([idx] * count)
                full_seq = list(triple) + ext
                assert len(full_seq) > 3
                assert sum(alphas[idx] for idx in full_seq) == Fraction(2)
                checked_triples += 1

    print(f"[PASS] V2 Corollary 3 => Proposition 2 exact multiset verification ({checked_triples} triples checked)")
    return 0.0


def verify_v3_thm4_existence_bounds() -> float:
    """Verify Theorem 4 angle/area formulas for n=3,4 and deformation bounds for n=5..20."""
    max_err = 0.0

    # 3a. n = 3, 4: 7*gamma + 12*beta = 2*pi, gamma in (0, 2*pi/7)
    for gamma_frac in (0.15, 0.4, 1.0 / math.sqrt(2)):
        gamma = gamma_frac * (2.0 * math.pi / 7.0)
        beta = (2.0 * math.pi - 7.0 * gamma) / 12.0
        assert gamma > 0 and beta > 0
        assert gamma + 2.0 * beta < math.pi  # triangle existence
        assert gamma <= math.pi / 2.0 and 2.0 * beta <= math.pi / 2.0  # Corollary 3 bound
        alphas_q = [gamma, 2.0 * beta, gamma, 2.0 * beta]
        c_q = [4, 3, 3, 3]
        max_err = max(max_err, abs(sum(c * a for c, a in zip(c_q, alphas_q)) - 2.0 * math.pi))
        area_p = math.pi - (gamma + 2.0 * beta)
        area_q = 2.0 * math.pi - sum(alphas_q)
        max_err = max(
            max_err,
            abs(area_q - 2.0 * area_p),
            abs(area_q - (4.0 * math.pi + gamma) / 3.0),
        )

    # 3b. n = 5..20: exact rational bounds on theta interval + numerical deformation solve for n = 5..12
    for n in range(5, 21):
        lo_pi = Fraction(2) - Fraction(1, 10)
        lo_theta = lo_pi / (3 * n + 1)  # in units of pi
        hi_theta = Fraction(2, 3 * n + 1)
        reg_bound = Fraction(n - 2, n)
        assert 0 < lo_theta < hi_theta < reg_bound
        # Initial 4*theta < 8/(3n+1) < 1 - 1/10 (in units of pi)
        assert 4 * hi_theta == Fraction(8, 3 * n + 1) < Fraction(9, 10)

    for n in (5, 6, 7, 8, 10, 12):
        # Pick an irrational-looking theta in the open interval ((2*pi - pi/10)/(3n+1), 2*pi/(3n+1))
        lo = (2.0 * math.pi - math.pi / 10.0) / (3 * n + 1)
        hi = 2.0 * math.pi / (3 * n + 1)
        theta = lo + (hi - lo) / math.sqrt(2.0)

        # Build regular n-gon Q' centered at 0 in D
        cosh_R = 1.0 / (math.tan(math.pi / n) * math.tan(theta / 2.0))
        r_eucl = math.tanh(math.acosh(cosh_R) / 2.0)
        V0 = [r_eucl * complex(math.cos(2 * math.pi * j / n), math.sin(2 * math.pi * j / n)) for j in range(n)]
        side_a = d_disk(V0[0], V0[1])
        chord_b = d_disk(V0[1], V0[4])  # A_2 to A_5
        assert chord_b > side_a + 1e-6, f"Expected b > a for n={n}"

        # Deform A_3' (idx 2) and A_4' (idx 3) preserving all side lengths = side_a
        A2, A5 = V0[1], V0[4]
        u_dir = disk_to_origin(A2, A5)
        u_dir /= abs(u_dir)
        phi0 = disk_angle_at(A2, A5, V0[2])
        # Determine sign of rotation from A2->A5 to A2->A3'
        rel = disk_to_origin(A2, V0[2]) / u_dir
        sgn = 1.0 if rel.imag >= 0 else -1.0

        def deformed_polygon(phi_val: float) -> list[complex] | None:
            A3 = disk_from_origin(A2, math.tanh(side_a / 2.0) * u_dir * complex(math.cos(sgn * phi_val), math.sin(sgn * phi_val)))
            d35 = d_disk(A3, A5)
            if d35 >= 2.0 * side_a:
                return None
            # Midpoint M of A3 and A5 in disk
            dir35 = disk_to_origin(A3, A5)
            dir35 /= abs(dir35)
            M = disk_from_origin(A3, math.tanh(d35 / 4.0) * dir35)
            hgt = math.acosh(math.cosh(side_a) / math.cosh(d35 / 2.0))
            perp = disk_to_origin(M, A5)
            perp /= abs(perp)
            # Choose side of A3-A5 opposite to A2
            side_A2 = (disk_to_origin(A3, A2) / dir35).imag
            A4 = None
            for perp_sgn in (1.0, -1.0):
                cand = disk_from_origin(M, math.tanh(hgt / 2.0) * perp * complex(0.0, perp_sgn))
                if (disk_to_origin(A3, cand) / dir35).imag * side_A2 < 0:
                    A4 = cand
                    break
            if A4 is None:
                return None
            W = list(V0)
            W[2], W[3] = A3, A4
            return W

        def weighted_excess(phi_val: float) -> float:
            W = deformed_polygon(phi_val)
            assert W is not None
            angs = [disk_angle_at(W[j], W[(j - 1) % n], W[(j + 1) % n]) for j in range(n)]
            return 4.0 * angs[0] + 3.0 * sum(angs[1:]) - 2.0 * math.pi

        assert weighted_excess(phi0) < 0.0
        # Sweep phi downward toward 0 until weighted_excess > 0, then bisect
        phi_hi = phi0
        phi_lo = None
        for step in range(1, 500):
            cand_phi = phi0 * (1.0 - step / 500.0)
            if weighted_excess(cand_phi) > 0.0:
                phi_lo = cand_phi
                break
            phi_hi = cand_phi
        assert phi_lo is not None, f"Failed to bracket deformation root for n={n}"
        for _ in range(70):
            mid = 0.5 * (phi_lo + phi_hi)
            if weighted_excess(mid) > 0.0:
                phi_lo = mid
            else:
                phi_hi = mid
        W_sol = deformed_polygon(0.5 * (phi_lo + phi_hi))
        assert W_sol is not None
        angs_sol = [disk_angle_at(W_sol[j], W_sol[(j - 1) % n], W_sol[(j + 1) % n]) for j in range(n)]
        sides_sol = [d_disk(W_sol[j], W_sol[(j + 1) % n]) for j in range(n)]
        max_err = max(
            max_err,
            abs(4.0 * angs_sol[0] + 3.0 * sum(angs_sol[1:]) - 2.0 * math.pi),
            abs(angs_sol[0] - theta),
            max(abs(s - side_a) for s in sides_sol),
        )
        assert all(a1 + a2 <= math.pi for a1 in angs_sol for a2 in angs_sol)

    assert max_err < TOL, f"V3 failed: max_err={max_err}"
    print(f"[PASS] V3 Theorem 4 bounds, rhombus formulas & n>=5 equilateral deformation (max_err = {max_err:.3e})")
    return max_err


def verify_v4_thm5_convention_equivalence_and_redblue() -> float:
    """Verify MM98 semigroup vs BS(1, n-3) indexing equivalence and small-a red-blue matching."""
    max_err = 0.0

    # 4a. Affine map composition (scale, shift): z -> scale*z + shift
    def compose(f: tuple[Fraction, Fraction], g: tuple[Fraction, Fraction]) -> tuple[Fraction, Fraction]:
        return (f[0] * g[0], f[0] * g[1] + f[1])

    for n in range(5, 10):
        k = Fraction(n - 3)
        a = Fraction(3, 7)
        T_mm = (Fraction(1) / k, Fraction(0))  # MM98: Tz = z / (n-3)
        T_mm_inv = (k, Fraction(0))
        S_a = (Fraction(1), k * a)
        S_a_inv = (Fraction(1), -k * a)

        # Check commutation relation S_a o T_mm = T_mm o S_a^k (pushing S_a to the right of T_mm)
        S_a_pow_k = (Fraction(1), k * k * a)
        assert compose(S_a, T_mm) == compose(T_mm, S_a_pow_k)
        assert compose(S_a_inv, T_mm) == compose(T_mm, (Fraction(1), -k * k * a))

        # Check thesis convention T_thesis(z) = k*z satisfies T_thesis o S_a o T_thesis^{-1} = S_a^k
        T_thesis = (k, Fraction(0))
        T_thesis_inv = (Fraction(1) / k, Fraction(0))
        assert compose(T_thesis, compose(S_a, T_thesis_inv)) == S_a_pow_k

        # Check sets of maps generated over bounded exponents coincide with { z -> k^l (z + m*k*a) }
        bs_maps = {(k ** l, (k ** l) * m * k * a) for l in range(-2, 3) for m in range(-9, 10)}
        # Every element in BS window is realized as T_mm^{-p} o (T_mm^r o S_a^m) with p, r >= 0
        for f_map in bs_maps:
            l_found = False
            for p in range(0, 3):
                for r in range(0, 3):
                    l_exp = p - r
                    if k ** l_exp == f_map[0]:
                        # T_mm^{-p} o T_mm^r o S_a^m(z) = k^{p-r}(z + m*k*a)
                        m_val = f_map[1] / (f_map[0] * k * a)
                        if m_val.denominator == 1:
                            lhs = compose((k ** p, Fraction(0)), compose((Fraction(1) / (k ** r), Fraction(0)), (Fraction(1), m_val * k * a)))
                            assert lhs == f_map
                            l_found = True
                            break
                if l_found:
                    break
            assert l_found

        # Global symmetry check (Astra review):
        # Full tiling parameters are {(k^l, m * k^{l+1} * a) : l, m in Z}.
        # Left multiplication by T_thesis^{\pm 1} preserves this set for ALL (l, m),
        # whereas left multiplication by S_a sends (k^1, 0) to (k, k*a), whose shift ratio
        # (k*a) / (k^2 * a) = 1/k is NOT an integer for k >= 2!
        for l_test in (-2, -1, 0, 1, 2):
            for m_test in (-3, 0, 4):
                tile_map = (k ** l_test, (m_test * (k ** (l_test + 1))) * a)
                t_img = compose(T_thesis, tile_map)
                tinv_img = compose(T_thesis_inv, tile_map)
                assert (t_img[1] / (t_img[0] * k * a)).denominator == 1
                assert (tinv_img[1] / (tinv_img[0] * k * a)).denominator == 1
                sa_img = compose(S_a, tile_map)
                shift_index = sa_img[1] / (sa_img[0] * k * a)  # equals m_test + k^{-l_test}
                if l_test <= 0:
                    assert shift_index.denominator == 1
                else:
                    assert shift_index.denominator == k ** l_test > 1

    # 4b. Verify MM98 p. 324 small-a red-blue claims & F6 parameter choice (n=5, a=0.05 vs a=0.35):
    # For n >= 5, ell_2 = ln(n-3) >= ln(2) > 0.6931; ell_1(a) = acosh(1 + a^2/2) < ell_2/5 holds whenever
    # a < sqrt(2*(cosh(ln(n-3)/5) - 1)) = 2*sinh(ln(n-3)/10). At n = 5:
    ell2_n5 = math.log(2.0)
    a_len_thresh_n5 = 2.0 * math.sinh(ell2_n5 / 10.0)
    ell1_a005 = math.acosh(1.0 + 0.05 ** 2 / 2.0)
    ell1_a035 = math.acosh(1.0 + 0.35 ** 2 / 2.0)
    assert ell1_a005 < ell2_n5 / 5.0 < ell1_a035, "a=0.05 satisfies ell_1 < ell_2/5 at n=5, whereas a=0.35 does not"
    # Also check angle combinations for small delta = atan(a/2) in (0, pi/10):
    # Angles are u = pi/2 - delta, v = pi - 2*delta, w = pi/2 + delta.
    # Enumerate all (c1, c2, c3) in Z_{\ge 0}^3 summing to pi or 2*pi for generic small delta (and even all delta < pi/10!):
    # Since u > 2*pi/5 when delta < pi/10 (i.e. a < a_5 = 2*tan(pi/10) ~ 0.6498), check that ONLY
    # (1,0,1) -> pi and (2,0,2), (0,1,2) -> 2*pi can sum to pi or 2*pi across ALL delta in (0, pi/10)!
    for delta_test in np.linspace(1e-4, math.pi / 10.0 - 1e-4, 200):
        u_ang = math.pi / 2.0 - delta_test
        v_ang = math.pi - 2.0 * delta_test
        w_ang = math.pi / 2.0 + delta_test
        sol_pi = []
        sol_2pi = []
        for c1 in range(6):
            for c2 in range(4):
                for c3 in range(5):
                    if c1 + c2 + c3 == 0:
                        continue
                    tot = c1 * u_ang + c2 * v_ang + c3 * w_ang
                    if abs(tot - math.pi) < 1e-7:
                        sol_pi.append((c1, c2, c3))
                    if abs(tot - 2.0 * math.pi) < 1e-7:
                        sol_2pi.append((c1, c2, c3))
        assert sol_pi == [(1, 0, 1)], f"Unexpected pi combo {sol_pi} at delta={delta_test}"
        assert set(sol_2pi) == {(2, 0, 2), (0, 1, 2)}, f"Unexpected 2pi combo {sol_2pi} at delta={delta_test}"
        # Notice (1,0,1) has c2 = 0, confirming MM98 claim (1): middle vertices A_j (angle v) NEVER meet interior of an edge!

    print(
        f"[PASS] V4 Theorem 5 BS(1, n-3) equivalence & small-a red-blue conditions "
        f"(n=5 x<y/5 threshold a < {a_len_thresh_n5:.5f}; angle combos exact on 0 < delta < pi/10)"
    )
    return max_err


def verify_v5_thm6_double_counting_and_application() -> float:
    """Verify Theorem 6 double-counting identity and LP disjointness on Thm 4 rhombus & Thm 5 P_a."""
    max_err = 0.0

    # 5a. Algebraic double-counting check on a concrete valid compact quotient tiling:
    # P_2 (n = 5, a = 2): angles (pi/4, pi/2, 3*pi/4), f_1 = (2/5, 1/5, 2/5).
    # In the (2,2,2,4) genus-2 periodic tiling with M = 8 copies of P_2 (40 corners total):
    #   - 2 vertices of type 4*v = 4*(pi/2) = 2*pi -> c = (0, 4, 0), s = 4 (uses 8 corners)
    #   - 8 vertices of type 2*u + 2*w = 2*pi     -> c = (2, 0, 2), s = 4 (uses 32 corners)
    f_tile = np.array([2.0 / 5.0, 1.0 / 5.0, 2.0 / 5.0])
    c_v1 = np.array([0.0, 1.0, 0.0])  # (0,4,0)/4
    c_v2 = np.array([0.5, 0.0, 0.5])  # (2,0,2)/4
    global_from_vertices = (8.0 / 40.0) * c_v1 + (32.0 / 40.0) * c_v2
    max_err = max(max_err, float(np.max(np.abs(f_tile - global_from_vertices))))

    # 5b. Verify MM98 p. 324 remark: Theorem 6 proves aperiodicity of the Theorem 4 quadrangle Q!
    # Q has 4 vertices with angles alpha_1 = alpha_3 = gamma, alpha_2 = alpha_4 = 2*beta (7*gamma + 12*beta = 2*pi).
    # Tile vector: f_Q = (1/2, 1/2).
    # If gamma not in Q*pi, solve c1*gamma + c2*(2*beta) = m*pi (m in {1, 2}):
    #   c1*gamma + c2*(2*pi - 7*gamma)/6 = m*pi <=> (6*c1 - 7*c2)*gamma = (6*m - 2*c2)*pi.
    # Since gamma not in Q*pi: 6*c1 - 7*c2 = 0 AND 2*c2 = 6*m => c2 = 3*m, 6*c1 = 21*m!
    # For m = 1: 6*c1 = 21 has NO integer solution! For m = 2: c2 = 6, c1 = 7 -> C = {(7/13, 6/13)}!
    C_rhombus_generic = [np.array([7.0 / 13.0, 6.0 / 13.0])]
    assert abs(0.5 - 7.0 / 13.0) > 0.038  # f_Q = (1/2, 1/2) is strictly disjoint from conv(C)!

    # Even at a RATIONAL gamma where Area(Q) = (4*pi + gamma)/3 IS a rational multiple of pi (so Lemma 1 FAILS!),
    # e.g., gamma = (1/5)*pi -> beta = (2*pi - 7*pi/5)/12 = pi/20, 2*beta = pi/10, Area(Q) = (7/5)*pi in Q*pi!
    # Let's check C for (beta_1, beta_2) = (pi/5, pi/10):
    b1, b2 = Fraction(1, 5), Fraction(1, 10)  # in units of pi; notice 7*b1 + 6*b2 = 7/5 + 3/5 = 2!
    C_rat = []
    for c1 in range(0, 21):
        for c2 in range(0, 21):
            if c1 + c2 == 0:
                continue
            if c1 * b1 + c2 * b2 in (Fraction(1), Fraction(2)):
                C_rat.append([float(c1) / (c1 + c2), float(c2) / (c1 + c2)])
    # Wait: at (pi/5, pi/10), 5*b1 = 1 -> (1, 0) in C, and 10*b2 = 1 -> (0, 1) in C, so (1/2, 1/2) IS in conv(C)!
    # What about gamma = (2/9)*pi -> 2*beta = (2 - 14/9)/6 * pi = (4/54)*pi = (2/27)*pi!
    # Check Area(Q) = (4 + 2/9)/3 * pi = (38/27)*pi in Q*pi (Lemma 1 FAILS!), while b1 = 2/9, b2 = 2/27:
    b1_r, b2_r = Fraction(2, 9), Fraction(2, 27)
    assert 7 * b1_r + 6 * b2_r == Fraction(2)
    C_r2 = []
    for c1 in range(0, 28):
        for c2 in range(0, 28):
            if c1 + c2 == 0:
                continue
            if c1 * b1_r + c2 * b2_r in (Fraction(1), Fraction(2)):
                C_r2.append([float(c1) / (c1 + c2), float(c2) / (c1 + c2)])
    # Test via LP whether f_Q = (0.5, 0.5) lies in conv(C_r2):
    # Notice 3*c1 + c2 = 27/2 (impossible for m=1!) or 27 (for m=2), so for every point in C_r2:
    # 3*c1 + c2 = 27; if c1 = c2, 4*c1 = 27 impossible, wait: convex hull of {(9,0)/9=(1,0), (0,27)/27=(0,1)} contains (0.5,0.5)!
    # When does conv(C) NOT contain (0.5, 0.5) for rational gamma? Whenever ALL solutions have c1/(c1+c2) > 1/2 (or all < 1/2)!
    # Wait: if b1 = p/q, can c1 = 0 solve c2 * b2 in {1, 2}? Only if 2/b2 is an integer!
    # Choose gamma = (5/19)*pi -> 2*beta = (2 - 35/19)/6 * pi = (3/114)*pi = (1/38)*pi? No, 38 divides 2 -> c1=0, c2=38 works.
    # Choose 2*beta NOT dividing 2*pi AND gamma NOT dividing 2*pi! E.g. gamma = (4/17)*pi -> 2*beta = (2 - 28/17)/6 * pi = (6/102)*pi = (1/17)*pi (divides).
    # Choose gamma = (3/13)*pi -> 2*beta = (2 - 21/13)/6 * pi = (5/78)*pi! Neither 3/13 nor 5/78 divides 1 or 2!
    b1_ex, b2_ex = Fraction(3, 13), Fraction(5, 78)
    assert 7 * b1_ex + 6 * b2_ex == Fraction(2)
    C_ex = []
    for c1 in range(0, 35):
        for c2 in range(0, 35):
            if c1 + c2 == 0:
                continue
            if c1 * b1_ex + c2 * b2_ex in (Fraction(1), Fraction(2)):
                C_ex.append((c1, c2, Fraction(c1, c1 + c2)))
    # Check max/min of c1/(c1+c2) across C_ex!
    # Equation: 18*c1 + 5*c2 = 78 (m=1) or 156 (m=2):
    #   m=1: 5*c2 = 78 - 18*c1 -> c1=1 => 5*c2=60 => (1, 12), ratio 1/13 < 1/2!
    #        c1=4 => 5*c2=6 impossible; max c1 is 4 -> only (1, 12) for m=1!
    #   m=2: 5*c2 = 156 - 18*c1 -> c1=2 => 5*c2=120 => (2, 24), ratio 1/13;
    #        c1=7 => 5*c2=30 => (7, 6), ratio 7/13 > 1/2! Wait: (1/13) and (7/13) bracket 1/2!
    # What if m=1 has NO solution and m=2 has ONLY solutions with c1 > c2?!
    # Take gamma close to 2*pi/7, e.g., gamma = (11/39)*pi -> 2*beta = (2 - 77/39)/6 = (1/234)*pi (divides 2).
    # Take gamma = (5/18)*pi -> 2*beta = (2 - 35/18)/6 * pi = (1/108)*pi.
    # Let's search small rational gamma = p/q where C_ex lies strictly on one side of 1/2!
    rational_rhombus_hit = None
    for q_den in range(5, 40):
        for p_num in range(1, 2 * q_den // 7 + 1):
            if math.gcd(p_num, q_den) != 1:
                continue
            g_r = Fraction(p_num, q_den)
            b2_cand = (Fraction(2) - 7 * g_r) / 6
            if b2_cand <= 0:
                continue
            max_c1 = int(Fraction(2) / g_r) + 1
            max_c2 = int(Fraction(2) / b2_cand) + 1
            pts_c = []
            for c1 in range(max_c1 + 1):
                for c2 in range(max_c2 + 1):
                    if c1 + c2 == 0:
                        continue
                    if c1 * g_r + c2 * b2_cand in (Fraction(1), Fraction(2)):
                        pts_c.append([float(c1) / (c1 + c2), float(c2) / (c1 + c2)])
            A_mat = np.array(pts_c, dtype=float).T
            A_eq = np.vstack([A_mat, np.ones(A_mat.shape[1])])
            b_eq = np.array([0.5, 0.5, 1.0])
            res = linprog(np.zeros(A_mat.shape[1]), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
            if res.status != 0:
                rational_rhombus_hit = (g_r, b2_cand, len(pts_c))
                break
        if rational_rhombus_hit is not None:
            break

    assert rational_rhombus_hit is not None, "Expected rational gamma where Theorem 6 rules out rhombus Q while Lemma 1 fails"

    # 5c. Verify Theorem 6 separating hyperplane w - u - 2*v = 0 on Theorem 5's P_a at non-exceptional rational delta
    # e.g., delta = pi/7 (Area(P_a) = 2*(n-4)*pi/7 in Q*pi, so Lemma 1 fails, while u = 5*pi/14 != 2*pi/N)
    delta_r = Fraction(1, 7)
    angs_pa = [Fraction(1, 2) - delta_r, Fraction(1) - 2 * delta_r, Fraction(1, 2) + delta_r]
    nb = int(Fraction(2) / min(angs_pa)) + 1
    C_pa = []
    for c1, c2, c3 in product(range(nb + 1), repeat=3):
        s_tot = c1 + c2 + c3
        if s_tot > 0 and c1 * angs_pa[0] + c2 * angs_pa[1] + c3 * angs_pa[2] in (Fraction(1), Fraction(2)):
            C_pa.append([c1 / s_tot, c2 / s_tot, c3 / s_tot])
            assert c3 == c1 + 2 * c2
    for n in (5, 6, 7, 8):
        f_pa = np.array([2.0 / n, (n - 4.0) / n, 2.0 / n])
        A_mat = np.array(C_pa, dtype=float).T
        A_eq = np.vstack([A_mat, np.ones(A_mat.shape[1])])
        b_eq = np.append(f_pa, 1.0)
        res = linprog(np.zeros(A_mat.shape[1]), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        assert res.status != 0, f"Expected F disjoint from conv(C) for P_a at delta=pi/7, n={n}"

    assert max_err < TOL, f"V5 failed: max_err={max_err}"
    print(
        f"[PASS] V5 Theorem 6 double-counting & LP separation (max_err = {max_err:.3e}; "
        f"rational Thm4 rhombus example gamma={rational_rhombus_hit[0]}*pi with |C|={rational_rhombus_hit[2]})"
    )
    return max_err


def verify_v6_figure_geometries_f4_f6() -> float:
    """Verify exact hyperbolic geometry for Figure 3.1 (F4) and Figure 3.3 (F6)."""
    max_err = 0.0

    # 6a. Figure 3.1 (F4): Regular genus-2 hyperbolic octagon D_8 in D subdivided into M = 8 congruent triangles
    # Interior angle of D_8 is pi/4 => radial triangle [0, v_m, v_{m+1}] has angles (pi/4, pi/8, pi/8), area = pi/2.
    r8 = 2.0 ** (-0.25)
    verts8 = [r8 * np.exp(1j * (2 * m - 1) * math.pi / 8.0) for m in range(8)]
    for m in range(8):
        v_curr = verts8[m]
        v_next = verts8[(m + 1) % 8]
        v_prev = verts8[(m - 1) % 8]
        ang_oct = disk_angle_at(v_curr, v_prev, v_next)
        ang_base1 = disk_angle_at(v_curr, 0j, v_next)
        ang_base2 = disk_angle_at(v_next, 0j, v_curr)
        ang_apex = disk_angle_at(0j, v_curr, v_next)
        max_err = max(
            max_err,
            abs(ang_oct - math.pi / 4.0),
            abs(ang_base1 - math.pi / 8.0),
            abs(ang_base2 - math.pi / 8.0),
            abs(ang_apex - math.pi / 4.0),
        )
        tri_area = math.pi - (ang_apex + ang_base1 + ang_base2)
        max_err = max(max_err, abs(tri_area - math.pi / 2.0))

    # Opposite-side pure boost generators psi_j(zeta) = (zeta + mu_j) / (1 + conj(mu_j)*zeta), j = 0..3
    # With verts8[m] at (2m - 1)*pi/8, side j = [v_j, v_{j+1}] has midpoint along exp(i * j * pi / 4):
    c_x = (r8 ** 2 + 1.0) / (2.0 * r8 * math.cos(math.pi / 8.0))
    rad_arc = math.sqrt(c_x ** 2 - 1.0)
    r_mid = c_x - rad_arc  # midpoint of side 0 on positive real axis
    mu_mag = 2.0 * r_mid / (1.0 + r_mid ** 2)
    mus = [mu_mag * np.exp(1j * j * math.pi / 4.0) for j in range(4)]

    def su11_mat(mu: complex) -> np.ndarray:
        denom = math.sqrt(1.0 - abs(mu) ** 2)
        return np.array([[1.0 / denom, mu / denom], [mu.conjugate() / denom, 1.0 / denom]], dtype=complex)

    def mobius_su11(mat: np.ndarray, z: complex) -> complex:
        return (mat[0, 0] * z + mat[0, 1]) / (mat[1, 0] * z + mat[1, 1])

    mats = [su11_mat(mu) for mu in mus]
    mats_inv = [su11_mat(-mu) for mu in mus]
    for mat in mats:
        assert abs(np.trace(mat)) > 2.0 + 1.0

    # Verify psi_j maps side j+4 endpoints (v_{j+5}, v_{j+4}) to side j endpoints (v_j, v_{j+1})
    for j in range(4):
        img_a = mobius_su11(mats[j], verts8[(j + 5) % 8])
        img_b = mobius_su11(mats[j], verts8[(j + 4) % 8])
        max_err = max(max_err, abs(img_a - verts8[j]), abs(img_b - verts8[(j + 1) % 8]))

    # Verify exact surface group relation around the single 8-corner vertex cycle:
    # Tracking v_0: psi_0(v_5)=v_0, psi_1^{-1}(v_2)=v_5, psi_2(v_7)=v_2, psi_3^{-1}(v_4)=v_7,
    # psi_0^{-1}(v_1)=v_4, psi_1(v_6)=v_1, psi_2^{-1}(v_3)=v_6, psi_3(v_0)=v_3!
    rel_mat = (
        mats[0]
        @ mats_inv[1]
        @ mats[2]
        @ mats_inv[3]
        @ mats_inv[0]
        @ mats[1]
        @ mats_inv[2]
        @ mats[3]
    )
    err_plus = float(np.max(np.abs(rel_mat - np.eye(2))))
    err_minus = float(np.max(np.abs(rel_mat + np.eye(2))))
    max_err = max(max_err, min(err_plus, err_minus))

    # 6b. Figure 3.3 (F6): Penrose binary horocycle tile isometric tab/slot congruence & P_{0.05} child arc match
    def delta_fn(t: float) -> float:
        if 0.30 <= t <= 0.68:
            s = (t - 0.30) / 0.38
            return 0.30 * (math.sin(math.pi * s) ** 2) * (1.0 + 0.28 * math.cos(math.pi * s))
        return 0.0

    def d_delta_fn(t: float) -> float:
        if 0.30 <= t <= 0.68:
            s = (t - 0.30) / 0.38
            ds = 1.0 / 0.38
            s1 = math.sin(math.pi * s)
            c1 = math.cos(math.pi * s)
            return 0.30 * ds * (
                2.0 * math.pi * s1 * c1 * (1.0 + 0.28 * c1)
                - 0.28 * math.pi * (s1 ** 3)
            )
        return 0.0

    len_top_tab, _ = quad(
        lambda t: math.hypot(2.0, d_delta_fn(t)) / (2.0 + delta_fn(t)),
        0.30,
        0.68,
        epsabs=1e-14,
        epsrel=1e-14,
    )
    len_slot_child, _ = quad(
        lambda t: math.hypot(1.0, 0.5 * d_delta_fn(t)) / (1.0 + 0.5 * delta_fn(t)),
        0.30,
        0.68,
        epsabs=1e-14,
        epsrel=1e-14,
    )
    max_err = max(max_err, abs(len_top_tab - len_slot_child))

    area_tab_top, _ = quad(
        lambda t: 2.0 * (0.5 - 1.0 / (2.0 + delta_fn(t))),
        0.30,
        0.68,
        epsabs=1e-14,
        epsrel=1e-14,
    )
    area_slot_one, _ = quad(
        lambda t: 1.0 * (1.0 - 1.0 / (1.0 + 0.5 * delta_fn(t))),
        0.30,
        0.68,
        epsabs=1e-14,
        epsrel=1e-14,
    )
    max_err = max(max_err, abs(area_tab_top - area_slot_one))

    # Exact point-by-point coincidence of P_{0.05} (n=5, k=2, a=0.05) bottom red arcs with child top blue arcs:
    a_val = 0.05
    A1, A2, A3, A4, A5 = 1j, a_val + 1j, 2 * a_val + 1j, 2 * a_val + 2j, 2j
    child0_top_L, child0_top_R = 0.5 * A5, 0.5 * A4
    child1_top_L, child1_top_R = 0.5 * (A5 + 2 * a_val), 0.5 * (A4 + 2 * a_val)
    max_err = max(
        max_err,
        abs(child0_top_L - A1),
        abs(child0_top_R - A2),
        abs(child1_top_L - A2),
        abs(child1_top_R - A3),
    )

    assert max_err < TOL, f"V6 failed: max_err={max_err}"
    print(f"[PASS] V6 Figure 3.1 (genus-2 octagon M=8) & Figure 3.3 (Penrose & P_0.05) geometry (max_err = {max_err:.3e})")
    return max_err


def main() -> None:
    errs = [
        verify_v1_compact_quotient_gauss_bonnet(),
        verify_v2_prop2_cor3_reduction(),
        verify_v3_thm4_existence_bounds(),
        verify_v4_thm5_convention_equivalence_and_redblue(),
        verify_v5_thm6_double_counting_and_application(),
        verify_v6_figure_geometries_f4_f6(),
    ]
    print(f"ALL CHAPTER 3 VERIFICATIONS PASSED (overall max_err = {max(errs):.3e})")


if __name__ == "__main__":
    main()
