"""check11 (WP4b): the outward side as a 4D theory in terms of the far-boundary metric g0. sympy, exact in the ansatz.
Bulk region 0 < z < zeta(x), metric l^2 (dz^2 + g(x,z))/z^2; the edge sits at z = zeta; omega = l/zeta. -+++."""
import sympy as sp
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
t, z, eps, l, k2, a, d, D, p, r = sp.symbols('t z epsilon l kappa2 a delta D p r', positive=True); e = sp.symbols('e')
sig = -3/(k2*l)                                                    # outward flat-edge tension (check6)
print("[1] Kinetic term: flat far metric, edge at z = zeta(t)")
Z = sp.Function('zeta')(t); Zd = e*sp.diff(Z, t); Zdd = e**2*sp.diff(Z, t, 2)      # e counts time derivatives
bulk = l**3/(k2*Z**4)                                              # -(4/(kappa^2 l^2)) Int sqrt(G), far cut-off part dropped
n = sp.sqrt(1 - Zd**2); rh = l**4/Z**4*n                           # induced volume
# unit normal n^z = z/(l n), n^t = z zeta'/(l n); K = (z^5) d_i (z^-5 n^i) with n^i extended off the edge at fixed t
K = (-4/l)/n + Z/l*(Zdd/n + Zd**2*Zdd/n**3)
L = sp.series(bulk + rh*K/k2 - sig*rh, e, 0, 3).removeO().subs(e, 1)
w = sp.Function('omega')(t); Lw = sp.simplify(L.subs(Z, l/w).doit())
target = sp.Rational(3, 2)*l/k2*sp.diff(w, t)**2                   # = -(l/4k2) 6 (d omega)^2 in -+++
def EL(X):                                                         # Euler-Lagrange for L(w, w', w''): zero for a total derivative
    a0, a1, a2 = sp.symbols('a0 a1 a2'); Y = sp.expand(X).subs(sp.diff(w, t, 2), a2).subs(sp.diff(w, t), a1).subs(w, a0); b = lambda v: v.subs({a0: w, a1: sp.diff(w, t), a2: sp.diff(w, t, 2)}, simultaneous=True)
    return sp.simplify(b(sp.diff(Y, a0)) - sp.diff(b(sp.diff(Y, a1)), t) + sp.diff(b(sp.diff(Y, a2)), t, 2))
ok("L = +(3l/2kappa^2) (d omega/dt)^2 up to a total derivative: a POSITIVE kinetic energy", EL(Lw - target) == 0 and EL(Lw) != 0)
print("[2] Coupling to curvature: far metric R x S^3 (radius a, R = 6/a^2), exact solution of the bulk")
x = z**2/(4*a**2); vol = lambda q: (1 + q)*(1 - q)**3               # g = -(1+x)^2 dt^2 + a^2 (1-x)^2 dS3, sqrt(g)/a^3
ze = sp.symbols('zeta0', positive=True); f = sp.expand(vol(x)/z**5); F = sp.integrate(f, z)
b2 = -4*l**3/k2*F.subs(z, ze); vv = (vol(x)/z**4)
gh = l**3/k2*sp.diff(vv, z).subs(z, ze)*ze; Ltot = sp.expand(b2 + gh - sig*l**4*vv.subs(z, ze))
om = sp.symbols('omega0', positive=True); c2 = sp.expand(Ltot.subs(ze, l/om)).coeff(om, 2); c4 = sp.expand(Ltot.subs(ze, l/om)).coeff(om, 4)
ok("omega^2 term = -(l/4kappa^2) R omega^2; omega^4 term = 0 at the flat-edge tension", sp.simplify(c2 + l/(4*k2)*6/a**2) == 0 and sp.simplify(c4) == 0)
ok("extra tension delta adds -delta omega^4", sp.simplify(-d*l**4/ze**4 + d*om**4).subs(ze, l/om).simplify() == 0)
S = sp.symbols('S', positive=True); ww = S/sp.sqrt(3*l/k2)
ok("with S = sqrt(3l/kappa^2) omega: L = -(1/2)(dS)^2 - S^2 R/12 - lambda S^4, lambda = delta kappa^4/(9 l^2)",
   sp.simplify(l/(4*k2)*6*ww**2/S**2 - sp.Rational(1, 2)) == 0 and sp.simplify(l/(4*k2)*ww**2/S**2 - sp.Rational(1, 12)) == 0 and sp.simplify(d*ww**4/S**4 - d*k2**2/(9*l**2)) == 0)
print("     This is Mannheim's conformally coupled scalar, term by term (his Ricci scalar has the opposite sign convention).")
print("     A particle of mass m tied to the edge has action -m Int omega ds0: mass = h S with h = m sqrt(kappa^2/3l), his mass mechanism.")
print("[4] The Weyl term and its size. D = distance along the mass axis from edge to cut-off")
coef = sp.simplify(4/(k2*l**2)*l**5/2*sp.Rational(1, 8)*(2*D/l)*sp.Rational(1, 8))     # x (C^2 - GB), using check10
ok("S = +(l^2 D/16 kappa^2) Int (C^2 - GB): coupling grows with D", sp.simplify(coef - l**2*D/(16*k2)) == 0)
q2 = sp.symbols('q2', positive=True)                              # quadratic action, coefficient of h h (TT): sqrt(g)R -> -k^2/4, sqrt(g)C^2 -> k^4/2
tot = sp.factor(-(l/(4*k2))*(-q2/4) + coef*q2**2/2); m2 = 2/(l*D)
ok("Einstein + Weyl: h k^2 (1 + k^2/M^2) h with 1/M^2 = lD/2", sp.simplify(tot - l/(16*k2)*q2*(1 + q2/m2)) == 0)
print("     Range 1/M = sqrt(lD/2): between the curvature length and the length of the mass axis.")
print("[5] A point mass on the edge in this theory (check6 formulas, 1/Gamma = -2[1/k^2 - 1/(k^2 + M^2)])")
Me = sp.symbols('M', positive=True)
iG = -2*(1/q2 - 1/(q2 + Me**2)); Yk = lambda c0, c1: (c0 + c1*sp.exp(-Me*r))/r          # c0/k^2 + c1/(k^2 + M^2), units kappa^2 m/4 pi
Phk = sp.simplify(-(sp.Rational(2, 3)*iG + 1/(3*q2))); Psk = sp.simplify(-(sp.Rational(1, 3)*iG - 1/(3*q2)))
ok("Phi = 1/k^2 - (4/3)/(k^2 + M^2), Psi = 1/k^2 - (2/3)/(k^2 + M^2)", sp.simplify(Phk - 1/q2 + sp.Rational(4, 3)/(q2 + Me**2)) == 0 and sp.simplify(Psk - 1/q2 + sp.Rational(2, 3)/(q2 + Me**2)) == 0)
Ph, Ps = Yk(1, -sp.Rational(4, 3)), Yk(1, -sp.Rational(2, 3)); F = sp.simplify(-sp.diff(Ph, r)*r**2)
ok("near (r << 1/M): attraction, Phi -> -(1/3)/r; far (r >> 1/M): repulsion, Phi -> +1/r", sp.limit(F, r, 0) == -sp.Rational(1, 3) and sp.limit(F.subs(Me, 1), r, sp.oo) == 1)
u = sp.nsolve(F.subs(Me, 1), r, 0.8); print("     the force changes sign at r = %.3f/M" % u)
se = sp.series(sp.expand(r*(Ph + Ps)), r, 0, 4).removeO()
ok("light feels Phi + Psi = 2M - M^2 r + ...: no 1/r, a LINEAR potential, as Mannheim-Kazanas geometry has", sp.simplify(se - (2*Me*r - Me**2*r**2 + Me**3*r**3/3)) == 0)
print("     Mannheim's local 1/r and linear terms come from the inner structure of extended sources, not computed here.")
print("ALL PASS")
