"""check9 (WP3 step 2): does DT's second law, as Williams uses it (LA-8370-MS, Eqs. 12-14: every displacement
from equilibrium costs work), apply to the ripples of the edge's metric? sympy, exact."""
import sympy as sp
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
q, p, w, M, Kc = sp.symbols('q p omega M K', real=True)
print("[1] Work needed to displace one ripple of the edge (amplitude q, momentum p, wavenumber w)")
r = sp.symbols('r', real=True, nonzero=True)          # effective action (1/2r)(qdot^2 - w^2 q^2); r = residue of the exchange at its pole
qd = sp.symbols('qd', real=True); L = (qd**2 - w**2*q**2)/(2*r)
P = sp.diff(L, qd); H = sp.simplify((P*qd - L))
ok("energy = (qdot^2 + w^2 q^2)/(2r): its sign is the sign of the residue r", sp.simplify(H - (qd**2 + w**2*q**2)/(2*r)) == 0)
print("     check8: r = +2 inward; +2 for every mode outward with the far metric fixed; -2 outward with it free.")
print("     So Williams' inequality (least work > 0) holds in the first two cases and fails in the third.")
print("[2] The same from entropy: ripple + ordinary matter exchanging energy at fixed total E")
E, x, X = sp.symbols('E x X', positive=True); n1, n2 = 3, 2      # n oscillators: number of states ~ E^(n-1), S = (n-1) ln E
S = (n1 - 1)*sp.log(x) + (n2 - 1)*sp.log(E - x)
xs = sp.solve(sp.diff(S, x), x)
ok("healthy ripple: one entropy maximum, x = 2E/3, equal temperatures", xs == [2*E/3] and sp.simplify(sp.diff(S, x, 2).subs(x, xs[0])).is_negative)
Sg = (n1 - 1)*sp.log(E + X) + (n2 - 1)*sp.log(X)                 # ghost holds energy -X, matter E + X
ok("negative-energy ripple: entropy rises for ever, dS/dX > 0, no maximum", sp.simplify(sp.diff(Sg, X)).is_positive and sp.limit(Sg.subs(E, 1), X, sp.oo) == sp.oo)
U = sp.symbols('U', negative=True); T2 = 1/sp.diff((n2 - 1)*sp.log(-U), U)
ok("its temperature is negative at every energy, matter's is positive: they can never be equal", sp.simplify(T2).is_negative)
print("     Carathéodory's integrating factor is shared by bodies in equilibrium, so equilibrium is impossible.")
print("[3] What is left after the second law: the force between masses and the bending of light (check6 formulas)")
k2, m, kap = sp.symbols('k2 m kappa2', positive=True)
phi = lambda iG, s: -kap*m*(sp.Rational(2, 3)*iG - sp.Rational(s)/(3*k2)); psi = lambda iG, s: -kap*m*(sp.Rational(1, 3)*iG + sp.Rational(s)/(3*k2))
ok("inward (1/Gamma -> 2/k^2): attraction, light bending as in GR (Psi = Phi)", phi(2/k2, 1).subs({k2: 1, m: 1, kap: 1}) < 0 and sp.simplify(phi(2/k2, 1) - psi(2/k2, 1)) == 0)
ok("outward, far metric free (1/Gamma -> -2/k^2): masses REPEL at long distance (nearby they attract, check11), whatever quantisation is used", phi(-2/k2, -1).subs({k2: 1, m: 1, kap: 1}) > 0)
a, b = phi(sp.Rational(1, 4), -1), psi(sp.Rational(1, 4), -1)       # Gamma(0) = 4 (check5)
ok("outward, far metric fixed: 1/r attraction from the bending of the edge, positive energy, but Psi/Phi -> -1: light not bent",
   sp.limit(a*k2, k2, 0).is_negative and sp.limit(b/a, k2, 0) == -1)
print("     Cassini: Psi/Phi = 1 + (2.1 +- 2.3)e-5. This is the measurement GR-SM already uses at its own fork.")
print("[4] Mannheim's answer to the ghost (Bender & Mannheim 2008): continue the ripple q -> i q, p -> -i p")
Hg = -(p**2 + w**2*q**2)/2
ok("the energy turns positive", sp.expand(Hg.subs({q: sp.I*q, p: -sp.I*p}, simultaneous=True) - (p**2 + w**2*q**2)/2) == 0)
ok("[q, p] is unchanged: (i)(-i) = 1", sp.I*(-sp.I) == 1)
z = sp.symbols('z', positive=True); N = sp.symbols('N', integer=True, positive=True)     # z = e^(-beta Omega), 0 < z < 1
ok("levels n Omega, n = 0, 1, 2...: partial sums of Z are (1 - z^N)/(1 - z) (induction step)", sp.simplify((1 - z**N)/(1 - z) + z**N - (1 - z**(N + 1))/(1 - z)) == 0)
ok("so Z -> 1/(1 - z), finite at every temperature: an equilibrium state exists", all(sp.limit((1 - v**N)/(1 - v), N, sp.oo) == 1/(1 - v) for v in (sp.Rational(1, 10), sp.Rational(1, 2), sp.Rational(9, 10))))
print("     So the second law asks for exactly what Mannheim's quantisation supplies: energy bounded below.")
print("     Shown here for one mode. His theorem is for the Pais-Uhlenbeck oscillator, not yet for the full curved theory.")
print("ALL PASS")
