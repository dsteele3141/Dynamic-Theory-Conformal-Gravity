"""check15: what carries the pressure along the mass axis, and is the smooth axis stable (scalar modes included)?
kappa = 1, -++++ . Background: e^{2A(y)} eta + dy^2 with a canonical scalar f(y), potential V(f)."""
import sympy as sp
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
print("[1] DT's own candidates")
m2, ph = sp.symbols('m2 phi4', positive=True)
ok("Weyl vector along the axis, phi_4(y): F = 0, so its equation is m^2 phi_4 = 0: it vanishes, no pressure", sp.solve(m2*sp.Symbol('p4'), sp.Symbol('p4')) == [0])
c, d, v = sp.symbols('chi dchi v')                                  # 5D action 2 chi Rtilde - chi^2, Rtilde = R - 8 D.v - 12 v^2 (GR-SM eq. for n = 5)
Lv = 16*d*v - 24*c*v**2; v0 = sp.solve(sp.diff(Lv, v), v)[0]; weyl = sp.simplify(Lv.subs(v, v0)/(2*c)); conf = -sp.Rational(4, 3)*d**2/c**2
ok("curvature scalar chi of the untruncated 5D Rtilde^2 action: kinetic terms cancel, (4/3) - (4/3) = 0: it does not propagate", sp.simplify(weyl + conf) == 0)
print("     So chi cannot form a smooth wall. What is left is the density itself, gamma = a0 x4: a scalar on the 5D manifold, zero at the edge.")
print("[2] A scalar f(y) (function of gamma): pressure always rises with density")
y, t, a_, b_, c_, e, m = sp.symbols('y t a b c epsilon m'); A = sp.Function('A')(y); f = sp.Function('f')(y); Ph = sp.Function('Phi')(y); df = sp.Function('df')(y); T = sp.cos(m*t)
X = [t, a_, b_, c_, y]; w = sp.exp(2*A)*(1 + 2*e*Ph*T); g = sp.diag(-w, w, w, w, 1 - 4*e*Ph*T); F = f + e*df*T
lin = lambda q: sp.series(q, e, 0, 2).removeO(); gi = sp.diag(*[1/g[i, i] for i in range(5)])
Ga = [[[(sp.diff(g[i, j], X[k]) + sp.diff(g[i, k], X[j]) - sp.diff(g[j, k], X[i]))*gi[i, i]/2 for k in range(5)] for j in range(5)] for i in range(5)]
Ric = lambda p, q: sum(sp.diff(Ga[n][p][q], X[n]) - sp.diff(Ga[n][p][n], X[q]) + sum(Ga[n][n][k]*Ga[k][p][q] - Ga[n][q][k]*Ga[k][p][n] for k in range(5)) for n in range(5))
A1, A2, A3 = [sp.diff(A, y, n) for n in (1, 2, 3)]; f1, f2 = sp.diff(f, y), sp.diff(f, y, 2)
V0 = f1**2/2 - 6*A1**2; V1 = f2 + 4*A1*f1; V = V0 + e*V1*df*T
Eq = lambda p, q: Ric(p, q) - (sp.diff(F, X[p])*sp.diff(F, X[q]) + sp.Rational(2, 3)*g[p, q]*V)
def orders(p, q): E = Eq(p, q); return sp.simplify(E.subs(e, 0).doit()), sp.diff(E, e).subs(e, 0).doit()
bg = {f1**2: -3*A2}
O = {pq: orders(*pq) for pq in ((0, 0), (1, 1), (4, 4), (0, 4))}
ok("background: f'^2 = -3A'', so dP/dy = -4A'f'^2 >= 0 for ANY potential", all(sp.simplify(sp.expand(O[k][0]).subs(f1**2, -3*A2)) == 0 for k in O))
print("[3] Scalar ripples: metric (1 + 2 Phi), (1 - 4 Phi) dy^2, field df; u = e^{A/2} Phi/f', theta = A'/(e^{3A/2} f')")
a = sp.symbols('a0:6'); F0 = sp.symbols('F0'); p0, p1, p2 = sp.symbols('p0 p1 p2'); J = sp.symbols('J'); E2 = sp.exp(2*a[0])
fsq = -3*a[2]; r1 = a[3]/(2*a[2]); r2 = a[4]/(2*a[2]) - a[3]**2/(2*a[2]**2); s1 = sp.symbols('s1', positive=True)     # f' = s1, f''/f' = r1, (f''/f')' = r2
D = lambda q: sum(sp.diff(q, a[n])*a[n+1] for n in range(5))                                                        # d/dy on functions of A, A', ...
tab = {sp.diff(A, y, n): a[n] for n in range(1, 6)}; tab.update({sp.diff(f, y): s1, sp.diff(f, y, 2): s1*r1, sp.diff(Ph, y): p1, sp.diff(Ph, y, 2): p2, sp.diff(df, y): sp.Symbol('d1')})
sy = lambda q: q.xreplace(tab).xreplace({A: a[0], f: F0, Ph: p0, df: sp.Symbol('d0')})
dsol = sp.solve(sy(O[(0, 4)][1]), sp.Symbol('d0'))[0]              # constraint
ok("constraint: df = 3(Phi' + 2A'Phi)/f' (sign as solved)", sp.simplify(sp.Abs(1)*(dsol*s1/(p1 + 2*a[1]*p0))**2 - 9) == 0)
K = dsol*s1/(p1 + 2*a[1]*p0); K = sp.simplify(K); d0 = K*(p1 + 2*a[1]*p0)/s1; d1 = K*(p2 + 2*a[2]*p0 + 2*a[1]*p1)/s1 - r1*d0
g1 = r1 - a[1]/2; g2 = r2 - a[2]/2                                  # Phi = f' e^{-A/2} u
t1 = a[2]/a[1] - sp.Rational(3, 2)*a[1] - r1; t2 = D(a[2]/a[1]) - sp.Rational(3, 2)*a[2] - r2     # (ln theta)'
u0, u1 = p0, p1 - g1*p0                                             # u, u' in units of f' e^{-A/2}
u2 = (t2 + t1**2 + a[1]*t1 - m**2/E2)*u0 - a[1]*u1; P2 = sp.together(u2 + 2*g1*u1 + (g2 + g1**2)*u0)
def res(k): return sp.simplify(sp.together(sy(O[k][1]).subs({sp.Symbol('d0'): d0, sp.Symbol('d1'): d1}).subs(p2, P2).subs(s1, sp.sqrt(fsq))))
ok("all linearised Einstein equations hold identically for -u_zz + (theta_zz/theta) u = m^2 u", all(res(k) == 0 for k in ((0, 0), (1, 1), (4, 4))))
print("[4] No growing scalar mode and no massless one, for any smooth profile with P(0) = 0")
Dj = lambda q: D(q) - sp.diff(q, J)*E2; Q0 = 1 + 2*a[1]/E2*J; Q1 = Dj(Q0); Q2 = Dj(Q1)      # J = Int_y^oo e^{2A}, J' = -e^{2A}
ok("m = 0 solution: Phi = 1 + 2A' e^{-2A} Int_y^oo e^{2A} dy", sp.simplify(Q2 - P2.subs({p0: Q0, p1: Q1, m: 0}, simultaneous=True)) == 0)
print("     At the edge (df = 0 where the density is zero) a mode needs Phi'(0) = 0. This one has Phi'/Phi = 2A''(0) Int e^{2A} < 0. The slope u'/u of the")
print("     decaying solution falls further as m^2 goes below 0 (Sturm), so no m^2 <= 0 satisfies the edge condition. No tachyon, no massless scalar.")
print("     Numbers and the thick wall: check16.")
print("ALL PASS")
