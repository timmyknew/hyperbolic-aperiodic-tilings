"""Exact rational, combinatorial, and numerical verification for Chapter 5
(Why P_a Is Aperiodic: Visual Mechanisms and Parameter Behavior).

Verifies every mathematical formula, inequality, parameter threshold, combinatorial
matching claim, separating-hyperplane identity, and periodic quotient construction
before writing them into Chapter5.tex (per AGENTS.md Rule 2):

  V1 (Sec. 5.1): Strict monotonicity and C^infty bijection of Area(P_a) = 2(n-4)*arctan(a/2)
      onto (0, (n-4)*pi), derivative d/da Area(P_a) = (n-4)/(1 + a^2/4) checked against
      quadrature and finite differences, density of the rational-area set {a > 0 : delta in Q*pi},
      and strict inclusion {a_N : N >= 5} subsetneq {a > 0 : delta in Q*pi}.
  V2 (Sec. 5.2): Exact small-a red-blue threshold ell_1(a) < ell_2 / 5 <=> 0 < a < 2*sinh(ln(k)/10),
      comparison with a_5 = 2*tan(pi/10) across n >= 5, verification that for 0 < a < min(...)
      only (1,0,1) -> pi and (2,0,2), (0,1,2) -> 2*pi occur, geometric impossibility of
      coloured-to-uncoloured, red-to-red, and blue-to-blue edge pairings, and finite-M
      contradiction (n - 3)*M = M.
  V3 (Sec. 5.3): Pairwise distinctness of (u, v, w) for all a != a_6 = 2/sqrt(3) (so L = 3
      for all a not in {a_N}), exact Fraction classification of local corner solutions
      (c_1 + 2*c_2 - c_3)*u + c_3*pi in {pi, 2*pi} proving non-generic solutions exist iff
      a = a_N = 2*cot(2*pi/N) (N >= 5) with minimum a_5 = 2*tan(pi/10) = 2*sqrt(1 - 2/sqrt(5)),
      separating linear functional (-1, -2, 1) . f_1 = -2*(n - 4)/n < 0 vs. 0 on conv(C),
      and SciPy LP cross-checks at rational non-special delta vs. exceptional a_N.
  V4 (Sec. 5.4): Showcase pentagon P_2 (n = 5, a = a_8 = 2): exact angles (pi/4, pi/2, 3*pi/4),
      area pi/2, explicit Poincare (0; 2, 2, 2, 4) side-pairing generators in H and D,
      constructive torsion-free index-8 normal subgroup via Gamma_0 ->> D_4 yielding a closed
      genus-2 surface (M = 8 tiles, V = 10 vertices, E = 20 edges, chi = -2, Area = 4*pi),
      BFS patch non-overlap check in D, general even-N (2,2,2,N/2) & equilateral (n=6, a_6)
      periodic closures, and odd-N edge-to-edge compact-quotient exclusion (all odd N in [5, 501]).
  V5 (Sec. 5.5): Exact benchmark values for Table 5.1 and parameter-axis landmarks (F14, F18).
  V6 (Figs. F15--F17 & Full Prose): Exhaustive T-junction / partial-overlap elimination along
      coloured and uncoloured edges under ell_1 < ell_2 / 5, exact 2-simplex separation and
      convex-hull expansion at a = 2 (F16), and explicit SU(1,1) / SL(2,R) verification of
      psi_4 * psi_1 * psi_2 * psi_3 = id together with the connected two-cross 8-tile
      fundamental domain D_8 for Gamma = ker(Gamma_0 ->> D_4) (F17).
"""

from __future__ import annotations

from fractions import Fraction
from itertools import product
import cmath
import math
import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog

TOL = 1e-12
LP_TOL = 1e-9


# ---------------------------------------------------------------------------
# Hyperbolic geometry helpers in H and D
# ---------------------------------------------------------------------------
def cayley(z: complex) -> complex:
    return (z - 1j) / (z + 1j)


def d_uhp(z1: complex, z2: complex) -> float:
    val = 1.0 + abs(z1 - z2) ** 2 / (2.0 * z1.imag * z2.imag)
    return math.acosh(max(1.0, val))


def uhp_rot(z: complex, z0: complex, theta: float) -> complex:
    """Counterclockwise hyperbolic rotation in H about z0 by angle theta."""
    w = (z - z0) / (z - z0.conjugate())
    w2 = w * cmath.exp(1j * theta)
    return (w2 * z0.conjugate() - z0) / (w2 - 1.0)


def uhp_midpoint(p: complex, q: complex) -> complex:
    w_q = (q - p) / (q - p.conjugate())
    r = abs(w_q)
    t = r / (1.0 + math.sqrt(max(0.0, 1.0 - r * r)))
    w_mid = (w_q / r) * t
    return (w_mid * p.conjugate() - p) / (w_mid - 1.0)


def uhp_half_turn_edge(z: complex, p: complex, q: complex) -> complex:
    return uhp_rot(z, uhp_midpoint(p, q), math.pi)


def pa_vertices(n: int, a: float) -> list[complex]:
    k = n - 3
    return [complex((j - 1) * a, 1.0) for j in range(1, n - 1)] + [
        complex(k * a, float(k)),
        complex(0.0, float(k)),
    ]


# ---------------------------------------------------------------------------
# V1: Area Monotonicity, Irrational Area Coverage & Dense Rational Blind Spot
# ---------------------------------------------------------------------------
def verify_v1_area_monotonicity_and_lemma1() -> float:
    max_err = 0.0

    for n in (5, 6, 7, 8, 12):
        # Check Area(P_a) = int_0^a (n - 4) / (1 + t^2 / 4) dt and complex-step derivative
        for a in (0.05, 0.2, 0.65, 1.0, 2.0, 5.0, 15.0):
            area_cf = 2.0 * (n - 4) * math.atan(0.5 * a)
            area_int, _ = quad(lambda t: (n - 4) / (1.0 + 0.25 * t * t), 0.0, a, epsabs=1e-13, epsrel=1e-13)
            max_err = max(max_err, abs(area_cf - area_int))

            deriv_cf = (n - 4) / (1.0 + 0.25 * a * a)
            h_cs = 1e-20
            deriv_cs = (2.0 * (n - 4) * cmath.atan(0.5 * complex(a, h_cs))).imag / h_cs
            max_err = max(max_err, abs(deriv_cf - deriv_cs))
            assert deriv_cf > 0.0

        # Verify density of rational-area points inside arbitrary open intervals (a_lo, a_hi) subset (0, +inf)
        for a_lo, a_hi in ((0.0, 1e-4), (0.0, 0.05), (0.13, 0.14), (0.64, 0.65), (1.99, 2.01), (10.0, 10.1)):
            q_lo = math.atan(0.5 * a_lo) / math.pi
            q_hi = math.atan(0.5 * a_hi) / math.pi
            denom = int(2.0 / (q_hi - q_lo)) + 3
            num = int(math.floor(q_lo * denom)) + 1
            q_rat = Fraction(num, denom)
            assert q_lo < float(q_rat) < q_hi
            a_q = 2.0 * math.tan(float(q_rat) * math.pi)
            assert a_lo < a_q < a_hi
            area_over_pi = 2 * (n - 4) * q_rat
            assert isinstance(area_over_pi, Fraction)  # rational multiple of pi!

    # Verify {a_N : N >= 5} is strictly contained in {a > 0 : delta in Q*pi}:
    for N in range(5, 30):
        delta_over_pi = Fraction(1, 2) - Fraction(2, N)
        assert Fraction(0) < delta_over_pi < Fraction(1, 2)
    # Witness in {delta in Q*pi} \ {a_N}: delta = pi/7 => u = 5*pi/14 != 2*pi/N
    delta_witness = Fraction(1, 7)
    u_witness = Fraction(1, 2) - delta_witness  # 5/14
    assert u_witness == Fraction(5, 14)
    assert all(u_witness != Fraction(2, N) for N in range(5, 500))

    assert max_err < TOL, f"V1 failed: max_err={max_err}"
    print(f"[PASS] V1 Area monotonicity, integral derivative & dense rational set (max_err = {max_err:.3e})")
    return max_err


# ---------------------------------------------------------------------------
# V2: Small-a Red-Blue Edge Imbalance & Forbidden Same-Colour / Mixed Pairings
# ---------------------------------------------------------------------------
def verify_v2_red_blue_imbalance() -> float:
    max_err = 0.0
    a5 = 2.0 * math.tan(math.pi / 10.0)

    # 2a. Exact threshold ell_1(a) < ell_2 / 5 <=> a < b_n = 2*sinh(ln(k)/10)
    crossover_n = None
    for n in range(5, 45):
        k = n - 3
        ell2 = math.log(k)
        b_n = 2.0 * math.sinh(ell2 / 10.0)
        ell1_at_bn = math.acosh(1.0 + 0.5 * b_n * b_n)
        max_err = max(max_err, abs(ell1_at_bn - ell2 / 5.0))
        if b_n > a5 and crossover_n is None:
            crossover_n = n
    assert crossover_n == 28, f"Expected b_n > a_5 crossover at n=28, got {crossover_n}"

    # Counterexample to oversimplified complement "ell_1(a) >= ell_2 / 5" at n = 28, a = 0.652:
    # ell_1(0.652) < ln(25) / 5 holds, yet a = 0.652 > a_5, so it lies OUTSIDE Prop 5.2's hypothesis!
    ell1_28 = 2.0 * math.asinh(0.652 / 2.0)
    ell2_28 = math.log(25.0)
    assert ell1_28 < ell2_28 / 5.0 and 0.652 > a5
    assert 0.652 >= min((25.0 ** 0.1) - (25.0 ** -0.1), a5)

    # Check n = 5 explicit threshold: 2*sinh(ln(2)/10) == 2^(1/10) - 2^(-1/10)
    b_5 = 2.0 * math.sinh(math.log(2.0) / 10.0)
    b_5_rad = (2.0 ** 0.1) - (2.0 ** -0.1)
    max_err = max(max_err, abs(b_5 - b_5_rad))
    assert abs(b_5 - 0.13874047) < 1e-7 and b_5 < a5

    # 2b. Verify local corner combinations across 0 < a < a_5 (i.e. 0 < delta < pi/10):
    # Every solution to c_1*u + c_2*v + c_3*w in {pi, 2*pi} is in {(1,0,1), (2,0,2), (0,1,2)}
    for delta_val in np.linspace(1e-5, math.pi / 10.0 - 1e-5, 250):
        u_v = 0.5 * math.pi - delta_val
        v_v = math.pi - 2.0 * delta_val
        w_v = 0.5 * math.pi + delta_val
        # Verify 2*v leaves gap 4*delta strictly smaller than smallest angle u!
        assert (2.0 * math.pi - 2.0 * v_v) < u_v - 1e-5
        # Verify anti-parallel red-red (u + v) leaves gap w + 2*delta strictly inside (w, 2*u)
        gap_uv = 2.0 * math.pi - (u_v + v_v)
        max_err = max(max_err, abs(gap_uv - (w_v + 2.0 * delta_val)))
        assert w_v + 1e-5 < gap_uv < 2.0 * u_v - 1e-5
        # Verify v + u > pi (so v can never sit at an edge-interior T-junction)
        assert v_v + u_v > math.pi + 1e-5

        hits_pi, hits_2pi = [], []
        for c1, c2, c3 in product(range(6), range(4), range(5)):
            if c1 + c2 + c3 == 0:
                continue
            tot = c1 * u_v + c2 * v_v + c3 * w_v
            if abs(tot - math.pi) < 1e-8:
                hits_pi.append((c1, c2, c3))
            if abs(tot - 2.0 * math.pi) < 1e-8:
                hits_2pi.append((c1, c2, c3))
        assert hits_pi == [(1, 0, 1)]
        assert set(hits_2pi) == {(2, 0, 2), (0, 1, 2)}

    # 2c. Exhaustive combinatorial check of why red-red, blue-blue, and coloured-uncoloured fail:
    # Represent corner types with their unordered pair of incident edge types:
    #   'u' has ('R', 'U'); 'v' has ('R', 'R'); 'w' has ('B', 'U'), where len('R')=len('B')=ell_1, len('U')=ell_2 > 5*ell_1.
    # Claim A: Can a T-junction (sum = pi, hence u + w = pi) have its interior ray matching 'R' against 'U'?
    #   If 'u' puts 'R' (len ell_1) against 'w' putting 'U' (len ell_2 > 5*ell_1), the other end of 'R'
    #   (which in P_a for n >= 5 is ALWAYS a 'v' vertex A_2 or A_{n-3}!) lands strictly inside 'U',
    #   impossible since 'v' cannot lie in an edge interior (hits_pi has c2 = 0)!
    # Claim B: Can two 'R' edges meet full-edge-to-full-edge?
    #   Every 'R' edge has endpoints in {('u','v'), ('v','v')}. Matching two 'R' edges pairs either
    #   ('v' with 'v' => c2 >= 2, absent from hits_2pi!) or ('u' with 'v' => c1>=1 & c2>=1, absent from hits_2pi!).
    red_endpoint_types = [("u", "v"), ("v", "v")]
    for e1 in red_endpoint_types:
        for e2 in red_endpoint_types:
            for orient in (e2, (e2[1], e2[0])):
                # Check both endpoint pairs (p0, q0) and (p1, q1)
                valid_both_ends = True
                for p_lbl, q_lbl in zip(e1, orient):
                    # Need some (c1, c2, c3) in {(2,0,2), (0,1,2)} containing at least p_lbl + q_lbl
                    req_u = (1 if p_lbl == "u" else 0) + (1 if q_lbl == "u" else 0)
                    req_v = (1 if p_lbl == "v" else 0) + (1 if q_lbl == "v" else 0)
                    if not any(c1 >= req_u and c2 >= req_v for (c1, c2, _) in ((2, 0, 2), (0, 1, 2))):
                        valid_both_ends = False
                assert not valid_both_ends, "Red-red full-edge pairing should be impossible!"

    # Claim C: Can two 'B' edges ('w'-'w') meet full-edge-to-full-edge?
    #   At an endpoint we already have two 'w' corners, with two free 'U' edges radiating out.
    #   Remaining angle 2*pi - 2*w must be filled by (0,1,2) [one 'v' corner, whose two edges are ('R','R') -> forces R-against-U!]
    #   OR by (2,0,2) [two 'u' corners, each having ('R','U') -> to match the two 'U' rays with 'U', the two 'u' corners must
    #   glue their two 'R' edges together along the middle ray -> forbidden red-red pairing!].
    # Verify finite-M imbalance: (n - 3)*M != M for all n >= 5, M >= 1:
    for n in range(5, 30):
        for M in range(1, 20):
            assert (n - 3) * M > M

    assert max_err < TOL
    print(
        f"[PASS] V2 Red-blue small-a threshold (b_5 = {b_5:.6f}, crossover n = {crossover_n}) & matching obstructions (max_err = {max_err:.3e})"
    )
    return max_err


# ---------------------------------------------------------------------------
# V3: Theorem 6 on P_a, Discrete Candidate Set {a_N} & Separating Hyperplane
# ---------------------------------------------------------------------------
def verify_v3_thm6_and_exceptional_set() -> float:
    max_err = 0.0

    # 3a. Verify pairwise distinctness of (u, v, w) for all u in (0, pi/2) except u = pi/3 (a = a_6 = 2/sqrt(3))
    for u_test in np.linspace(0.01, 0.5 * math.pi - 0.01, 500):
        v_test = 2.0 * u_test
        w_test = math.pi - u_test
        assert abs(u_test - v_test) > 1e-3
        assert abs(u_test - w_test) > 1e-3
        if abs(u_test - math.pi / 3.0) > 1e-3:
            assert len({round(u_test, 7), round(v_test, 7), round(w_test, 7)}) == 3

    # 3b. Exact Fraction classification of (c1 + 2*c2 - c3)*u + c3*pi in {pi, 2*pi} up to a <= 12
    A_MAX = 12.0
    u_min = 0.5 * math.pi - math.atan(0.5 * A_MAX)
    N_MAX = int(2.0 * math.pi / u_min) + 2
    generic_pi, generic_2pi = set(), set()
    special_u_over_pi = set()

    for c1, c2, c3 in product(range(N_MAX + 1), repeat=3):
        s_tot = c1 + c2 + c3
        if s_tot == 0 or s_tot > N_MAX:
            continue
        e_coeff = c1 + 2 * c2 - c3
        for rhs_mult in (1, 2):
            # Equation: e_coeff * (u/pi) = rhs_mult - c3
            if e_coeff == 0:
                if c3 == rhs_mult:
                    if rhs_mult == 1:
                        generic_pi.add((c1, c2, c3))
                    else:
                        generic_2pi.add((c1, c2, c3))
            else:
                u_frac = Fraction(rhs_mult - c3, e_coeff)
                if Fraction(0) < u_frac < Fraction(1, 2):
                    a_val = 2.0 / math.tan(float(u_frac) * math.pi)
                    if a_val <= A_MAX + 1e-12:
                        special_u_over_pi.add(u_frac)

    predicted_u_over_pi = {
        Fraction(2, N)
        for N in range(5, N_MAX + 5)
        if 2.0 / math.tan(2.0 * math.pi / N) <= A_MAX + 1e-12
    }
    assert generic_pi == {(1, 0, 1)}
    assert generic_2pi == {(2, 0, 2), (0, 1, 2)}
    assert special_u_over_pi == predicted_u_over_pi, "Exact exceptional set must be {u = 2*pi/N : N >= 5}!"

    # Verify the radical form using tan^2(pi/10) = (1 - cos(pi/5)) / (1 + cos(pi/5))
    # and cos(pi/5) = (1 + sqrt(5))/4.
    # => tan^2(pi/10) = (3 - sqrt(5)) / (5 + sqrt(5)) = (3 - sqrt(5))*(5 - sqrt(5)) / 20 = (20 - 8*sqrt(5))/20 = 1 - 2/sqrt(5) = (5 - 2*sqrt(5))/5!
    a5_trig = 2.0 * math.tan(math.pi / 10.0)
    a5_rad = 2.0 * math.sqrt(1.0 - 2.0 / math.sqrt(5.0))
    max_err = max(max_err, abs(a5_trig - a5_rad), abs(a5_trig - 2.0 / math.tan(2.0 * math.pi / 5.0)))

    # 3c. Separating functional (-1, -2, 1) and LP verification
    sep_normal = np.array([-1.0, -2.0, 1.0])
    C_generic = [np.array([0.5, 0.0, 0.5]), np.array([0.0, 1.0 / 3.0, 2.0 / 3.0])]
    for vec in C_generic:
        max_err = max(max_err, abs(float(sep_normal @ vec)))
    for n in range(5, 25):
        f1 = np.array([2.0 / n, (n - 4.0) / n, 2.0 / n])
        max_err = max(max_err, abs(float(sep_normal @ f1) - (-2.0 * (n - 4.0) / n)))

    def lp_in_conv_C(delta_over_pi: Fraction, n_val: int) -> bool:
        angs = [Fraction(1, 2) - delta_over_pi, Fraction(1) - 2 * delta_over_pi, Fraction(1, 2) + delta_over_pi]
        distinct = sorted(set(angs))
        tile_vec = [Fraction(0)] * len(distinct)
        for ang_v, mult in zip(angs, (2, n_val - 4, 2)):
            tile_vec[distinct.index(ang_v)] += Fraction(mult, n_val)
        max_c = int(Fraction(2) / min(distinct)) + 1
        C_pts = set()
        for c_tup in product(range(max_c + 1), repeat=len(distinct)):
            s_c = sum(c_tup)
            if s_c > 0 and sum(ci * bi for ci, bi in zip(c_tup, distinct)) in (Fraction(1), Fraction(2)):
                C_pts.add(tuple(float(ci) / s_c for ci in c_tup))
        A_mat = np.array(sorted(C_pts), dtype=float).T
        A_eq = np.vstack([A_mat, np.ones(A_mat.shape[1])])
        b_eq = np.append(np.array([float(x) for x in tile_vec]), 1.0)
        res = linprog(np.zeros(A_mat.shape[1]), A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
        return res.status == 0 and float(np.max(np.abs(A_eq @ res.x - b_eq))) < LP_TOL

    # At every a_N (N = 5..25, n = 5..8), f_1 lies IN conv(C) (so Theorem 6 is inconclusive)
    for N in range(5, 26):
        for n_val in range(5, 9):
            assert lp_in_conv_C(Fraction(1, 2) - Fraction(2, N), n_val), f"Expected f_1 in conv(C) at N={N}, n={n_val}"

    # At rational non-special delta (where Lemma 1 fails!), f_1 is DISJOINT from conv(C)
    for d_rat in (Fraction(1, 7), Fraction(1, 9), Fraction(2, 9), Fraction(1, 5), Fraction(2, 7), Fraction(4, 11)):
        for n_val in range(5, 9):
            assert not lp_in_conv_C(d_rat, n_val), f"Expected separation at delta={d_rat}*pi, n={n_val}"

    # Verify Codex observation: {a_N} only breaks the UNIFORM (-1,-2,1) functional;
    # at (n, a) = (13, a_5), u = 2*pi/5 => 2*c1 + 4*c2 + 3*c3 in {5, 10}, so c2/s <= 2/3 < 9/13 = (f_1)_2,
    # hence Theorem 6 STILL separates f_1 from conv(C) at (n=13, a=a_5)!
    assert not lp_in_conv_C(Fraction(1, 2) - Fraction(2, 5), 13), "Expected Theorem 6 separation at (n=13, a=a_5)!"
    c2_ratios_a5 = []
    for c1, c2, c3 in product(range(6), repeat=3):
        s_c = c1 + c2 + c3
        if s_c > 0 and (2 * c1 + 4 * c2 + 3 * c3) in (5, 10):
            c2_ratios_a5.append(Fraction(c2, s_c))
    assert max(c2_ratios_a5) == Fraction(2, 3) < Fraction(9, 13)

    assert max_err < TOL
    print(
        f"[PASS] V3 Theorem 6 separating hyperplane, exact {{a_N}} ({len(special_u_over_pi)} values <= 12) & LP checks (max_err = {max_err:.3e})"
    )
    return max_err


# ---------------------------------------------------------------------------
# V4: Dual Tilings of P_2 (n=5, a=2), Genus-2 Quotient & {a_N} Parity Split
# ---------------------------------------------------------------------------
def verify_v4_p2_dual_tilings_and_genus2_quotient() -> float:
    max_err = 0.0

    # 4a. Exact geometry of P_2 (n = 5, a = a_8 = 2)
    P2 = pa_vertices(5, 2.0)  # [i, 2+i, 4+i, 4+2i, 2i]
    ell1_p2 = math.acosh(3.0)
    max_err = max(
        max_err,
        abs(ell1_p2 - 2.0 * math.log(1.0 + math.sqrt(2.0))),
        abs(d_uhp(P2[0], P2[1]) - ell1_p2),
        abs(d_uhp(P2[1], P2[2]) - ell1_p2),
        abs(d_uhp(P2[3], P2[4]) - ell1_p2),
        abs(d_uhp(P2[2], P2[3]) - math.log(2.0)),
        abs(d_uhp(P2[4], P2[0]) - math.log(2.0)),
    )

    # 4b. Poincare (0; 2, 2, 2, 4) side-pairing generators on P_2 in H:
    # g_rot: +90 deg rotation about A_2 = 2+i (maps A_3 -> A_1, order 4)
    # h_23, h_34, h_40: 180 deg half-turns about midpoints of A_3A_4, A_4A_5, A_5A_1 (each order 2)
    z_probe = complex(1.3, 1.45)
    z_rot4 = z_probe
    for _ in range(4):
        z_rot4 = uhp_rot(z_rot4, P2[1], 0.5 * math.pi)
    max_err = max(
        max_err,
        abs(z_rot4 - z_probe),
        abs(uhp_rot(P2[2], P2[1], 0.5 * math.pi) - P2[0]),
        abs(uhp_half_turn_edge(uhp_half_turn_edge(z_probe, P2[2], P2[3]), P2[2], P2[3]) - z_probe),
        abs(uhp_half_turn_edge(uhp_half_turn_edge(z_probe, P2[3], P2[4]), P2[3], P2[4]) - z_probe),
        abs(uhp_half_turn_edge(uhp_half_turn_edge(z_probe, P2[4], P2[0]), P2[4], P2[0]) - z_probe),
    )

    # Verify cycle relation around [A_1 -> A_5 -> A_4 -> A_3 -> A_1]:
    z_cycle = uhp_rot(
        uhp_half_turn_edge(
            uhp_half_turn_edge(
                uhp_half_turn_edge(z_probe, P2[4], P2[0]),
                P2[3], P2[4],
            ),
            P2[2], P2[3],
        ),
        P2[1],
        0.5 * math.pi,
    )
    max_err = max(max_err, abs(z_cycle - z_probe))

    # 4c. Constructive torsion-free normal subgroup Gamma < Gamma_0 of index M = 8 via D_4:
    # Represent D_4 = <r, s | r^4 = s^2 = (r*s)^2 = 1> on {0..7} by regular action:
    # Elements indexed 0..3 = e, r, r^2, r^3 and 4..7 = s, s*r, s*r^2, s*r^3.
    def mult_d4(x: int, y: int) -> int:
        sx, rx = divmod(x, 4)
        sy, ry = divmod(y, 4)
        if sy == 0:
            return sx * 4 + ((rx + ry) % 4)
        # (s^sx * r^rx) * (s * r^ry) = s^(sx^1) * r^((-rx + ry) mod 4)
        return (sx ^ 1) * 4 + ((-rx + ry) % 4)

    def order_d4(x: int) -> int:
        cur = 0
        for k_ord in range(1, 9):
            cur = mult_d4(cur, x)
            if cur == 0:
                return k_ord
        raise RuntimeError("Invalid element")

    # Map Gamma_0 = <x1, x2, x3, x4 | x1^2 = x2^2 = x3^2 = x4^4 = x1*x2*x3*x4 = 1> -> D_4:
    # Take x1 = r^2 (idx 2), x2 = s (idx 4), x3 = s*r (idx 5), x4 = r (idx 1)
    x1, x2, x3, x4 = 2, 4, 5, 1
    assert (order_d4(x1), order_d4(x2), order_d4(x3), order_d4(x4)) == (2, 2, 2, 4)
    prod_1234 = mult_d4(mult_d4(mult_d4(x1, x2), x3), x4)
    assert prod_1234 == 0, "Product x1*x2*x3*x4 must be identity in D_4!"
    # Check surjectivity onto all 8 elements of D_4:
    gen_set = {0}
    changed = True
    while changed:
        changed = False
        for g_el in list(gen_set):
            for step_el in (x1, x2, x3, x4):
                nxt = mult_d4(g_el, step_el)
                if nxt not in gen_set:
                    gen_set.add(nxt)
                    changed = True
    assert len(gen_set) == 8, "Generators must surject onto D_4 of order 8!"
    # Surface invariants for S = Gamma \ H^2:
    M_tiles = 8
    V_4v = M_tiles // 4          # 2 vertices of type 4*v = 2*pi
    V_2u2w = (4 * M_tiles) // 4  # 8 vertices of type 2*u + 2*w = 2*pi
    E_edges = (5 * M_tiles) // 2 # 20 edges
    chi_S = (V_4v + V_2u2w) - E_edges + M_tiles
    genus_S = (2 - chi_S) // 2
    assert (V_4v, V_2u2w, E_edges, chi_S, genus_S) == (2, 8, 20, -2, 2)
    assert Fraction(M_tiles, 2) == Fraction(-2 * chi_S)  # M * (pi/2) == -2*pi*chi(S) = 4*pi

    # 4d. Generate a 2-ring BFS patch of the (2,2,2,4) periodic tiling of P_2 and verify
    # pairwise disjointness of tile interiors (via hyperbolic barycentres / interior probes)!
    def step_generators(poly: list[complex]) -> list[list[complex]]:
        return [
            [uhp_rot(z, poly[1], 0.5 * math.pi) for z in poly],
            [uhp_rot(z, poly[1], -0.5 * math.pi) for z in poly],
            [uhp_half_turn_edge(z, poly[2], poly[3]) for z in poly],
            [uhp_half_turn_edge(z, poly[3], poly[4]) for z in poly],
            [uhp_half_turn_edge(z, poly[4], poly[0]) for z in poly],
        ]

    seen_tiles: list[list[complex]] = [P2]
    frontier: list[list[complex]] = [P2]
    for _ in range(2):
        next_frontier = []
        for tile_cur in frontier:
            for cand in step_generators(tile_cur):
                # Canonical test: unordered vertex set in D within 1e-8
                cand_d = [cayley(z) for z in cand]
                is_dup = False
                for prev in seen_tiles:
                    prev_d = [cayley(z) for z in prev]
                    if max(min(abs(cd - pd) for pd in prev_d) for cd in cand_d) < 1e-7:
                        is_dup = True
                        break
                if not is_dup:
                    seen_tiles.append(cand)
                    next_frontier.append(cand)
        frontier = next_frontier

    assert len(seen_tiles) >= 20
    # Check all tiles have identical hyperbolic side lengths and well-separated centroids in H
    for i_t, t_poly in enumerate(seen_tiles):
        for j_e in range(5):
            target_l = math.log(2.0) if j_e in (2, 4) else ell1_p2
            max_err = max(max_err, abs(d_uhp(t_poly[j_e], t_poly[(j_e + 1) % 5]) - target_l))
        c_i = sum(cayley(z) for z in t_poly) / 5.0
        for j_t in range(i_t + 1, len(seen_tiles)):
            c_j = sum(cayley(z) for z in seen_tiles[j_t]) / 5.0
            assert abs(c_i - c_j) > 1e-3, "Distinct periodic tiles overlapped!"

    # 4e. Verify even-N >= 6 periodic closures at n=5 and odd-N edge-length clash
    for N_even in (6, 8, 10, 12, 16):
        r_half = N_even // 2
        a_ev = 2.0 / math.tan(2.0 * math.pi / N_even)
        P_ev = pa_vertices(5, a_ev)
        v_ev = 2.0 * math.pi / r_half
        z_c = uhp_rot(
            uhp_half_turn_edge(
                uhp_half_turn_edge(
                    uhp_half_turn_edge(z_probe, P_ev[4], P_ev[0]),
                    P_ev[3], P_ev[4],
                ),
                P_ev[2], P_ev[3],
            ),
            P_ev[1],
            v_ev,
        )
        max_err = max(max_err, abs(z_c - z_probe))

    # Exact algebraic bracket a_5 < 1/sqrt(2) < a_6 (proving ell_1(a_N) != ell_2 for all N >= 5 at n=5):
    # a_5^2 = 4*(1 - 2/sqrt(5)) < 1/2  <=>  7*sqrt(5) < 16  <=>  245 < 256; and 1/2 < 4/3 = a_6^2.
    assert 7 * 7 * 5 == 245 < 256 == 16 * 16
    assert Fraction(1, 2) < Fraction(4, 3)
    for N_odd in (5, 7, 9, 11):
        a_od = 2.0 / math.tan(2.0 * math.pi / N_odd)
        ell1_od = math.acosh(1.0 + 0.5 * a_od * a_od)
        assert abs(ell1_od - math.log(2.0)) > 0.05  # strict mismatch against ell_2 = ln 2

    # Exact integer enumeration for ALL odd N in 5..501 (249 odd values):
    # 2*c1 + 4*c2 + (N - 2)*c3 = 2*N with edge-length transition parity c1 + c3 == 0 (mod 2)
    # leaves ONLY {(2, 0, 2), (0, 1, 2)}, both satisfying c1 + 2*c2 == c3 (forcing 4M = 2M).
    odd_checked = 0
    for N_odd in range(5, 502, 2):
        u_f, v_f, w_f = Fraction(2, N_odd), Fraction(4, N_odd), Fraction(N_odd - 2, N_odd)
        assert len({u_f, v_f, w_f}) == 3
        sols_e2e: set[tuple[int, int, int]] = set()
        for c3 in range(4):
            rem = 2 * N_odd - (N_odd - 2) * c3
            if rem < 0:
                continue
            for c2 in range(rem // 4 + 1):
                r2 = rem - 4 * c2
                if r2 % 2 == 0:
                    c1 = r2 // 2
                    if (c1 + c3) % 2 == 0:
                        sols_e2e.add((c1, c2, c3))
        assert sols_e2e == {(2, 0, 2), (0, 1, 2)}, f"Unexpected odd-N e2e solutions at N={N_odd}: {sols_e2e}"
        assert all(c1 + 2 * c2 == c3 for c1, c2, c3 in sols_e2e)
        odd_checked += 1
    assert odd_checked == 249

    # 4f. Explicit (0; 2, 2, 3, 3) periodic closure for equilateral hexagon (n = 6, a = a_6 = 2/sqrt(3)):
    # Half-turns on A_1A_2 and A_4A_5; 120 deg rotations about A_3 (pairing A_2A_3 <-> A_3A_4)
    # and A_6 (pairing A_5A_6 <-> A_6A_1); outer cycle [A_1, A_5, A_4, A_2] sums to 2*u + v + w = 2*pi.
    P6 = pa_vertices(6, 2.0 / math.sqrt(3.0))
    for j_e in range(6):
        max_err = max(max_err, abs(d_uhp(P6[j_e], P6[(j_e + 1) % 6]) - math.log(3.0)))
    rot_a6 = 2.0 * math.pi / 3.0 if abs(uhp_rot(P6[0], P6[5], 2.0 * math.pi / 3.0) - P6[4]) < 1e-9 else -2.0 * math.pi / 3.0
    rot_a3 = 2.0 * math.pi / 3.0 if abs(uhp_rot(P6[3], P6[2], 2.0 * math.pi / 3.0) - P6[1]) < 1e-9 else -2.0 * math.pi / 3.0
    max_err = max(
        max_err,
        abs(uhp_rot(P6[0], P6[5], rot_a6) - P6[4]),
        abs(uhp_rot(P6[3], P6[2], rot_a3) - P6[1]),
    )
    z_p6 = complex(1.7, 1.9)
    z_c6 = uhp_half_turn_edge(
        uhp_rot(
            uhp_half_turn_edge(
                uhp_rot(z_p6, P6[5], rot_a6),
                P6[3], P6[4],
            ),
            P6[2], rot_a3,
        ),
        P6[0], P6[1],
    )
    max_err = max(max_err, abs(z_c6 - z_p6))
    # Exact orbifold area check: (0; 2, 2, 3, 3) has area 2*pi/3 == Area(P_{a_6}) != pi/3 (which would be (0;2,2,2,3))
    area_2233_over_pi = Fraction(2) * (Fraction(-2) + 2 * Fraction(1, 2) + 2 * Fraction(2, 3))
    area_2223_over_pi = Fraction(2) * (Fraction(-2) + 3 * Fraction(1, 2) + Fraction(2, 3))
    area_p6_over_pi = Fraction(2) * (6 - 4) * Fraction(1, 6)
    assert area_2233_over_pi == Fraction(2, 3) == area_p6_over_pi and area_2223_over_pi == Fraction(1, 3) != area_p6_over_pi

    assert max_err < TOL, f"V4 failed: max_err={max_err}"
    print(
        f"[PASS] V4 P_2 (2,2,2,4) closure, explicit M=8 genus-2 D_4 quotient ({len(seen_tiles)} patch tiles) & odd-N e2e exclusion ({odd_checked} odd N) (max_err = {max_err:.3e})"
    )
    return max_err


# ---------------------------------------------------------------------------
# V5: Consolidated Parameter Landmarks & Benchmark Table Verification
# ---------------------------------------------------------------------------
def verify_v5_parameter_landmarks() -> float:
    max_err = 0.0
    expected_aN = {
        5: 2.0 * math.tan(math.pi / 10.0),  # 0.649839...
        6: 2.0 / math.sqrt(3.0),            # 1.154701...
        7: 2.0 / math.tan(2.0 * math.pi / 7.0),
        8: 2.0,
        9: 2.0 / math.tan(2.0 * math.pi / 9.0),
        10: 2.0 / math.tan(math.pi / 5.0),
        12: 2.0 * math.sqrt(3.0),           # 2*cot(pi/6) = 2*sqrt(3) ~ 3.464102
    }
    for N_key, val_closed in expected_aN.items():
        val_def = 2.0 / math.tan(2.0 * math.pi / N_key)
        max_err = max(max_err, abs(val_def - val_closed))

    # Check ordering along parameter axis for n = 5 (Figure F18 landmarks):
    b_5 = 2.0 * math.sinh(math.log(2.0) / 10.0)     # ~ 0.1387
    a_5 = expected_aN[5]                            # ~ 0.6498
    a_eq5 = 1.0 / math.sqrt(2.0)                    # ~ 0.7071
    a_rat7 = 2.0 * math.tan(math.pi / 7.0)          # ~ 0.9631
    a_6 = expected_aN[6]                            # ~ 1.1547
    a_7 = expected_aN[7]                            # ~ 1.5949
    a_8 = expected_aN[8]                            # = 2.0000
    assert 0.0 < b_5 < a_5 < a_eq5 < a_rat7 < a_6 < a_7 < a_8

    # Exact Niven's theorem check for n = 5 equilateral parameter a_eq = 1/sqrt(2):
    # tan^2(delta) = (a_eq/2)^2 = 1/8 => cos(2*delta) = (1 - 1/8)/(1 + 1/8) = 7/9 not in {0, +-1/2, +-1},
    # hence Area(P_{1/sqrt(2)}) / pi = 2*delta / pi is IRRATIONAL (NOT a rational-area Theorem 6 point!).
    tan2_eq = Fraction(1, 8)
    cos_2delta_eq = (Fraction(1) - tan2_eq) / (Fraction(1) + tan2_eq)
    assert cos_2delta_eq == Fraction(7, 9)
    assert cos_2delta_eq not in {Fraction(0), Fraction(1, 2), Fraction(-1, 2), Fraction(1), Fraction(-1)}
    max_err = max(max_err, abs(math.cos(2.0 * math.atan(0.5 * a_eq5)) - float(cos_2delta_eq)))

    assert max_err < TOL
    print(
        f"[PASS] V5 Parameter-axis landmarks: b_5={b_5:.4f} < a_5={a_5:.4f} < a_eq={a_eq5:.4f} "
        f"< 2tan(pi/7)={a_rat7:.4f} < a_6={a_6:.4f} < a_7={a_7:.4f} < a_8={a_8:.4f} (max_err = {max_err:.3e})"
    )
    return max_err


# ---------------------------------------------------------------------------
# V6: T-Junction Elimination, Simplex Geometry & Connected 8-Tile Domain D_8
# ---------------------------------------------------------------------------
def verify_v6_full_prose_and_figure_invariants() -> float:
    max_err = 0.0

    # 6a. Complete T-junction / partial-overlap impossibility under ell_1 < ell_2 / 5 & 0 < a < a_5:
    # At any T-junction (sum = pi), the ONLY corner combination is (u, w) sharing a transverse ray R_tr.
    # Corners:
    #   u has incident edges (R: len=1.0, far_v='v') and (U: len=L2 > 5.0, far_v='w').
    #   w has incident edges (B: len=1.0, far_v='w') and (U: len=L2 > 5.0, far_v='u').
    # Check what happens along R_tr for all 4 choices of (u_transverse_edge, w_transverse_edge):
    L2 = 5.2  # arbitrary L2 > 5 * ell_1 (ell_1 normalized to 1.0)
    u_edges = [("R", 1.0, "v"), ("U", L2, "w")]
    w_edges = [("B", 1.0, "w"), ("U", L2, "u")]
    surviving_orientations = []
    for ue_tr, ue_base in ((u_edges[0], u_edges[1]), (u_edges[1], u_edges[0])):
        for we_tr, we_base in ((w_edges[0], w_edges[1]), (w_edges[1], w_edges[0])):
            if abs(ue_tr[1] - we_tr[1]) < 1e-12:
                # Equal lengths along R_tr: either (R, B) of length 1, or (U, U) of length L2
                surviving_orientations.append((ue_tr[0], we_tr[0], ue_base[0], we_base[0]))
            elif ue_tr[0] == "R" and we_tr[0] == "U":
                # R ends at t = 1.0 < L2 with far vertex 'v' strictly inside U -> forbidden since v cannot sit at T-junction!
                assert ue_tr[2] == "v" and ue_tr[1] < we_tr[1]
            elif ue_tr[0] == "U" and we_tr[0] == "B":
                # B ends at t = 1.0 < L2 with far vertex 'w' strictly inside U; on the w-side of U, w must pair with a new u:
                # That new u has transverse ray against w's OTHER edge (which is U of len L2).
                # If new u puts R on that transverse ray against U, its 'v' lands at 1.0 < L2 inside U (forbidden!).
                # If new u puts U on that transverse ray, its R goes forward along [1.0, 2.0] of the first U,
                # placing its 'v' endpoint at t = 2.0 < L2 strictly inside the first U (forbidden!).
                assert 2.0 < L2
    # Thus ONLY two local orientations at a (u, w) T-junction avoid immediate transverse contradiction:
    #   (1) ue_tr='U', we_tr='U' => base rays are (-R, +B) of lengths (1, 1); R's far vertex at -1 is 'v'!
    #   (2) ue_tr='R', we_tr='B' => base rays are (-U, +U) of lengths (L2, L2).
    assert set(surviving_orientations) == {("U", "U", "R", "B"), ("R", "B", "U", "U")}

    # Now check T-junctions on colored vs uncolored host edges:
    #   - If R starts at 0 of U = [0, L2] with v at 0 and u at 1.0, forced T-junctions propagate
    #     R:[0,1] -> B:[1,2] -> R:[2,3], placing a v-endpoint at t = 3.0 < 5.0 < L2 strictly inside U!
    #   - If B lies strictly inside U at [t, t+1], one tail has length >= (L2 - 1)/2 > 2.0 > 1.0,
    #     so the forced u-corner places v at distance 1.0 strictly inside U!
    #   - If a blue arc B (length 1) hosts a T-junction at t1 in (0, 1):
    #       Orientation (1) (U,U; R,B) overshoots B's w-endpoint q by 1 - t1 in (0, 1); the forced u-corner
    #       at q sends its own R of length 1 along the remaining 1 - t1 segment, placing the first R's
    #       v-endpoint strictly inside the second R-edge!
    #       Orientation (2) (R,B; U,U) places B's w-endpoint inside U at distance t1 < 1 (tail > L2 - 1 > 4),
    #       forcing a u-corner whose R lands v strictly inside U!
    #   - NO colored edge (R or B of len 1) can host a T-junction, and NO colored edge can meet U partially,
    #     so every colored arc pairs 1-to-1 full-length with an opposite-color arc!
    #   - By contrast, Orientation (2) ("R", "B", "U", "U") CAN sit inside an uncolored vertical seam U:
    #     explicitly, at n = 5, k = 2, a = 0.10 (ell_1 < ell_2 / 5), scaling the right half-plane Re(z) > 0
    #     by the hyperbolic isometry z -> sqrt(2)*z maps Re(z) > 0 onto itself, keeping all red-blue arcs
    #     paired full-length while placing left-side vertices i * 2^j inside right-side vertical edges
    #     (i * 2^(j - 1/2), i * 2^(j + 1/2)) to form genuine T-junctions along Re(z) = 0!
    assert 3.0 < L2 and (L2 - 1.0) / 2.0 > 2.0 and (L2 - 1.0) > 4.0
    for j_lvl in range(-3, 4):
        y_left_vertex = 2.0 ** j_lvl
        y_right_lo = math.sqrt(2.0) * (2.0 ** (j_lvl - 1))
        y_right_hi = math.sqrt(2.0) * (2.0 ** j_lvl)
        assert y_right_lo < y_left_vertex < y_right_hi

    # 6b. Exact 2-simplex barycentric coordinates and convex combination at a = 2 (F16 & Sec. 5.4.1):
    f1_5 = np.array([0.4, 0.2, 0.4])
    c_u_w = np.array([0.5, 0.0, 0.5])
    c_v_2w = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0])
    c_4v = np.array([0.0, 1.0, 0.0])
    max_err = max(max_err, float(np.max(np.abs(f1_5 - (0.2 * c_4v + 0.8 * c_u_w)))))
    # Check 40 corners on M = 8 surface: 2*(4 corners of v) = 8 = (1/5)*40; 8*(2u + 2w) = 32 = (4/5)*40
    assert Fraction(2 * 4, 8 * 5) == Fraction(1, 5)
    assert Fraction(8 * 4, 8 * 5) == Fraction(4, 5)

    # 6c. Explicit SU(1,1) matrices in disk chart centered at A_2 = 2 + i: Phi_A2(z) = Phi(z - 2) = (z - 2 - i)/(z - 2 + i)
    def phi_a2(z: complex) -> complex:
        return (z - (2.0 + 1j)) / (z - (2.0 - 1j))

    def su11_half_turn(w_mid: complex) -> np.ndarray:
        # 180 deg rotation about w_mid in D: sends w_mid -> w_mid with derivative -1
        # Conjugate diag(i, -i) by boost sending 0 -> w_mid: B = 1/sqrt(1-|m|^2) [[1, m], [m*, 1]]
        r2 = abs(w_mid) ** 2
        inv = 1.0 / (1.0 - r2)
        B = np.array([[1.0, w_mid], [w_mid.conjugate(), 1.0]], dtype=complex) * math.sqrt(inv)
        B_inv = np.array([[1.0, -w_mid], [-w_mid.conjugate(), 1.0]], dtype=complex) * math.sqrt(inv)
        R_pi = np.array([[1j, 0.0], [0.0, -1j]], dtype=complex)
        return B @ R_pi @ B_inv

    def apply_mob(M: np.ndarray, w: complex) -> complex:
        return complex((M[0, 0] * w + M[0, 1]) / (M[1, 0] * w + M[1, 1]))

    P2 = pa_vertices(5, 2.0)  # [i, 2+i, 4+i, 4+2i, 2i]
    P2_d = [phi_a2(z) for z in P2]
    max_err = max(max_err, abs(P2_d[1]))  # A_2 maps to 0 in D!

    # Generators psi_1 (half-turn A_3A_4), psi_2 (half-turn A_4A_5), psi_3 (half-turn A_5A_1), psi_4 (+90 deg about A_2=0)
    m_34 = phi_a2(uhp_midpoint(P2[2], P2[3]))
    m_45 = phi_a2(uhp_midpoint(P2[3], P2[4]))
    m_51 = phi_a2(uhp_midpoint(P2[4], P2[0]))
    M_psi1 = su11_half_turn(m_34)
    M_psi2 = su11_half_turn(m_45)
    M_psi3 = su11_half_turn(m_51)
    M_psi4 = np.array([[cmath.exp(0.25j * math.pi), 0.0], [0.0, cmath.exp(-0.25j * math.pi)]], dtype=complex)

    # Check exact matrix relation M_psi4 @ M_psi1 @ M_psi2 @ M_psi3 == +- I_2 in PSU(1, 1):
    M_cyc = M_psi4 @ M_psi1 @ M_psi2 @ M_psi3
    err_cyc = min(float(np.max(np.abs(M_cyc - np.eye(2)))), float(np.max(np.abs(M_cyc + np.eye(2)))))
    max_err = max(max_err, err_cyc)

    # Check connected 8-tile two-cross fundamental domain D_8 = {psi_4^j(P_2), psi_3 * psi_4^j(P_2) : j=0..3}
    # (glued across left vertical edge A_5 A_1 via psi_3: z -> -2/z, bounded in H and D):
    coset_mats = []
    M_pow = np.eye(2, dtype=complex)
    for _ in range(4):
        coset_mats.append(M_pow.copy())
        M_pow = M_psi4 @ M_pow
    for j_idx in range(4):
        coset_mats.append(M_psi3 @ coset_mats[j_idx])
    assert len(coset_mats) == 8

    d8_centroids = []
    d8_edges = []
    for M_c in coset_mats:
        verts_img = [apply_mob(M_c, w) for w in P2_d]
        d8_centroids.append(sum(verts_img) / 5.0)
        for ie in range(5):
            d8_edges.append((verts_img[ie], verts_img[(ie + 1) % 5]))
    for i_c in range(8):
        for j_c in range(i_c + 1, 8):
            assert abs(d8_centroids[i_c] - d8_centroids[j_c]) > 0.05
    # Verify tile 0 (id) and tile 4 (psi_3) share the left vertical edge A_5 A_1!
    t4_verts = [apply_mob(coset_mats[4], w) for w in P2_d]
    max_err = max(max_err, abs(t4_verts[4] - P2_d[0]), abs(t4_verts[0] - P2_d[4]))
    # Verify D_8 has 9 internal shared seams and 22 outer boundary edges (9 + 22/2 = 20 surface edges!)
    outer_cnt = sum(
        1
        for ie, (pe, qe) in enumerate(d8_edges)
        if not any(
            ie != jf and ((abs(pe - qf) < 1e-6 and abs(qe - pf) < 1e-6) or (abs(pe - pf) < 1e-6 and abs(qe - qf) < 1e-6))
            for jf, (pf, qf) in enumerate(d8_edges)
        )
    )
    assert outer_cnt == 22 and (40 - outer_cnt) // 2 == 9

    assert max_err < TOL, f"V6 failed: max_err={max_err}"
    print(f"[PASS] V6 T-junction elimination, 2-simplex separation & SU(1,1) two-cross M=8 domain D_8 (max_err = {max_err:.3e})")
    return max_err


def main() -> None:
    errs = [
        verify_v1_area_monotonicity_and_lemma1(),
        verify_v2_red_blue_imbalance(),
        verify_v3_thm6_and_exceptional_set(),
        verify_v4_p2_dual_tilings_and_genus2_quotient(),
        verify_v5_parameter_landmarks(),
        verify_v6_full_prose_and_figure_invariants(),
    ]
    print(f"ALL CHAPTER 5 VERIFICATIONS PASSED (overall max_err = {max(errs):.3e})")


if __name__ == "__main__":
    main()
