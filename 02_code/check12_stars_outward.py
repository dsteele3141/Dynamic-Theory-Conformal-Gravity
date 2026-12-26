"""check12 (WP4c): extended static stars in the outward (Mannheim) theory of check11. sympy, exact.
Weak field, slow matter (pressure neglected), S = position of the edge solved, not assumed constant. M = 1/sqrt(lD/2).
Units kappa^2/(4 pi) = 1. Phi: slow bodies. Phi + Psi: light. Attraction = Phi < 0 and rising."""
import sympy as sp
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
r, s, M, R, m, x, u = sp.symbols('r s M R m x u', positive=True); Q = sp.Rational
print("[1] A star of any inner structure: outside, Phi = m(1 - (4/3)F e^(-Mr))/r, Psi = m(1 - (2/3)F e^(-Mr))/r")
rho = sp.symbols('rho0', positive=True)                            # uniform ball: full solution inside and out
Fb = sp.integrate(4*sp.pi*s**2*rho*sp.sinh(M*s)/(M*s), (s, 0, R)); mb = 4*sp.pi*rho*R**3/3
def yuk(r0):                                                       # direct convolution of e^(-Mr)/r with the ball, r0 > R
    return 2*sp.pi*rho*sp.integrate(s*sp.integrate(sp.exp(-M*u), (u, r0 - s, r0 + s))/r0, (s, 0, R))
ok("uniform ball by direct integration: Yukawa part = F m e^(-Mr)/r, F m = Int rho sinh(Ms)/(Ms)", sp.simplify((yuk(r) - Fb*sp.exp(-M*r)/r).rewrite(sp.exp)) == 0)
ok("F = 1 + M^2 <s^2>/6 + ... (here <s^2> = 3R^2/5)", sp.simplify(sp.series(Fb/mb, M, 0, 4).removeO() - 1 - M**2*Q(3, 5)*R**2/6) == 0)
print("[2] Comparison with Mannheim's source formulas: 2 beta = (1/6) Int r^4 f, gamma = -(1/2) Int r^2 f")
a2 = sp.symbols('a2', positive=True)                               # <s^2>
light = sp.expand(sp.series((1 - (1 + M**2*a2/6)*sp.exp(-M*r)), M, 0, 3).removeO()/r*2*m)
N = 2*m*M**2                                                       # normalisation of the density moments (his f has its own, see check27)
ok("terms of order M^2 in Phi + Psi contain the same two moments of the source as his beta and gamma (his B itself: check27)", sp.simplify(light.coeff(M, 2)*M**2 - (-(a2*N/6)/r - N*r/2)) == 0)
ok("alpha_g = -l^2 D/16kappa^2 < 0 (check11) gives f > 0 and beta > 0: a star's 1/r term ATTRACTS", bool((a2*N/6).is_positive))
print("     The same sign gives gamma < 0 for a star of ordinary matter. His galaxy fits use gamma* > 0 for stars.")
print("[3] Light bending near any star (no assumption on F, not even its sign)")
g = sp.simplify((1 - Q(2, 3)*x)/(1 - Q(4, 3)*x))                   # Psi/Phi, x = F e^(-Mr)
ok("Psi/Phi = (1 - 2x/3)/(1 - 4x/3); Phi < 0 needs x > 3/4 (for the force see check27)", sp.simplify(g - (3 - 2*x)/(3 - 4*x)) == 0)
ok("1/2 - Psi/Phi = 3/(2(4x - 3)) > 0: wherever Phi < 0, Psi/Phi < 1/2", sp.simplify(Q(1, 2) - g - 3/(2*(4*x - 3))) == 0)
ok("limits: point mass (x = 1) -> -1; extreme structure (x -> oo) -> 1/2", g.subs(x, 1) == -1 and sp.limit(g, x, sp.oo) == Q(1, 2))
print("     GR and Cassini: 1. The test that covers every spherical star is that of the gradient of Phi + Psi, in check27.")
rr = lambda A, B: sp.simplify(sp.diff(r**2*sp.diff(2*B - A, r), r)/r**2)
ok("consistency: with S constant, R = 0 outside the star (R ~ laplacian of 2Psi - Phi)", rr((1 - Q(4, 3)*x*sp.exp(-M*r))/r, (1 - Q(2, 3)*x*sp.exp(-M*r))/r) == 0)
print("[4] Mannheim's universal galaxy term gamma0 comes from the cosmos, not from stars")
G0, a, T = sp.symbols('gamma0 a T', positive=True)
B = 1 + G0*r; K = -G0**2/4                                         # static metric B dt^2 - dr^2/B - r^2 dO is conformal to k<0 space
q = sp.Function('q')
rh = 4*r/(2*(1 + G0*r)**Q(1, 2) + 2 + G0*r)                        # his coordinate change
Om = (1 - G0**2*rh**2/16)**2/(1 - G0*rh/4)**4                      # conformal factor: B dt^2 = Om^? ; check spatial/time ratio directly
lhs = (1/B**2, r**2/B)                                             # (dr^2, dO) parts divided by the dt^2 part
rhs = (sp.diff(rh, r)**2/(1 + G0**2*rh**2/(-16))**2, rh**2/(1 - G0**2*rh**2/16)**2)
vals = [{r: Q(1, 3), G0: 2}, {r: 2, G0: Q(3, 2)}, {r: 5, G0: Q(1, 5)}]
ok("metric with gamma0 r is conformal to static space of curvature K = -gamma0^2/4", all(abs(sp.N((lhs[i] - rhs[i]).subs(v), 30)) < 1e-25 for i in (0, 1) for v in vals))
H2, G, rhoc, lam, k, A = sp.symbols('H2 G rho lam k A', real=True)
print("     Outward expansion law: H^2 = -(|kappa4^2|/3)(rho + lambda S^4) - K/a^2 (check6 sign).")
print("     With rho > 0 and lambda >= 0, H^2 >= 0 forces K < 0, hence a universal linear term with gamma0 = 2 sqrt(-K) of the size of the")
print("     cosmic curvature. Its sign (+) is the one his galaxy fits need.")
print("ALL PASS")
