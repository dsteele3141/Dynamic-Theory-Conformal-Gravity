"""check14: a DT reason for the edge and the wall. sympy (exact) + scipy (smooth profiles).
Metric e^{2A(y)} eta_ab dx^a dx^b + dy^2; y >= 0 = proper length along the mass axis, increasing with density. A' <= 0.
Identification: P in DT's first law = the 5D stress along the mass axis (P is the force whose retention gives DT the axis)."""
import sympy as sp, numpy as np
from scipy.integrate import solve_ivp, quad
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
y = sp.symbols('y', positive=True); k = sp.symbols('kappa', positive=True); A = sp.Function('A')(y); t, a, b, c = sp.symbols('t a b c')
X = [t, a, b, c, y]; g = sp.diag(-sp.exp(2*A), *[sp.exp(2*A)]*3, 1); gi = g.inv()
Ga = [[[sum(gi[i, m]*(sp.diff(g[m, j], X[n]) + sp.diff(g[m, n], X[j]) - sp.diff(g[j, n], X[m])) for m in range(5))/2 for n in range(5)] for j in range(5)] for i in range(5)]
Ric = lambda p, q: sum(sp.diff(Ga[n][p][q], X[n]) - sp.diff(Ga[n][p][n], X[q]) + sum(Ga[n][n][m]*Ga[m][p][q] - Ga[n][q][m]*Ga[m][p][n] for m in range(5)) for n in range(5))
Rd = [sp.simplify(Ric(i, i)*gi[i, i]) for i in range(5)]; Rs = sum(Rd); P = sp.simplify((Rd[4] - Rs/2)/k**2); u = sp.simplify(-(Rd[0] - Rs/2)/k**2)
A1, A2 = sp.diff(A, y), sp.diff(A, y, 2)
print("[1] Pressure along the mass axis fixes how steeply the axis is curved")
ok("P = 6A'^2/kappa^2, energy density u = -(3A'' + 6A'^2)/kappa^2 (total, vacuum part included)", sp.simplify(P - 6*A1**2/k**2) == 0 and sp.simplify(u + (3*A2 + 6*A1**2)/k**2) == 0)
ok("dP/dy = -4A'(u + P) = 12A'A''/kappa^2", sp.simplify(sp.diff(P, y) + 4*A1*(u + P)) == 0 and sp.simplify(sp.diff(P, y) - 12*A1*A2/k**2) == 0)
print("     With A' < 0: pressure rises with density <=> A'' < 0 <=> u + P > 0 (positive energy). One condition, three readings.")
print("[2] A wall is a place where the pressure rises")
P1, P2 = sp.symbols('P1 P2', positive=True); inv = lambda p: k*sp.sqrt(p/6)        # 1/l from P
ok("wall energy = sqrt(3/2)(sqrt P1 - sqrt P2)/kappa; positive <=> P1 > P2 <=> l1 < l2 <=> Mannheim's S healthy (check13)",
   sp.simplify(3/k**2*(inv(P1) - inv(P2)) - sp.sqrt(sp.Rational(3, 2))*(sp.sqrt(P1) - sp.sqrt(P2))/k) == 0)
ok("the edge obeys the same formula with P = 0 before it: 3/(kappa^2 l2)", sp.simplify((3/k**2*inv(P2)) - sp.sqrt(sp.Rational(3, 2))*sp.sqrt(P2)/k) == 0)
print("     So the edge is the first rise of the pressure, from zero, and a wall is any later rise. Constant P between rises = constant curvature.")
print("[3] Zero density, zero pressure: P(0) = 0 <=> A'(0) = 0 <=> K_ab = 0 at the edge = GR-SM's condition")
print("     The surface x4 = 0 is then totally geodesic: free bodies there stay there (u4 = 0), no edge tension is needed,")
print("     and the axis is flat near zero density, curving only where the pressure has risen.")
print("[4] Smooth profile with two rises (thickness w), against the sharp edge + wall of check13")
l1, l2, D = .6, 1., 2.
def prof(w):
    lc = lambda z: np.logaddexp(z, -z) - np.log(2); st = lambda z: lc((z - D)/w) + lc((z + D)/w) - 2*lc(D/w)
    Af = lambda z: -w*lc(z/w)/l2 - (1/l1 - 1/l2)*w*st(z)/2; Ap = lambda z: -np.tanh(z/w)/l2 - (1/l1 - 1/l2)*(np.tanh((z - D)/w) + np.tanh((z + D)/w))/2; return Af, Ap
def I0(w): Af, _ = prof(w); return quad(lambda z: np.exp(2*Af(z)), 0, 25, points=[w, D - w, D + w], limit=400, epsabs=1e-12)[0]
def Gam(p, w):                                                    # r = h'/h: r' = -r^2 - 4A'r + p^2 e^{-2A}, regular at large y; Gamma = -r(0)
    Af, Ap = prof(w); Y = 12.; r0 = -p*np.exp(-Af(Y)); r0 = r0 if abs(r0) > 1 else -p**2*np.exp(-2*Af(Y))*l1/2
    s = solve_ivp(lambda z, r: -r**2 - 4*Ap(z)*r + p**2*np.exp(-2*Af(z)), [Y, 0], [r0], method='LSODA', rtol=1e-9, atol=1e-14); assert s.success; return -s.y[0, -1]
z = np.linspace(0, 8, 4001)
for w in (.3, .1):
    _, Ap = prof(w); d = np.diff(Ap(z)); ok("w = %.1f: A'(0) = 0 and the pressure never falls" % w, abs(Ap(0.)) < 1e-12 and d.max() < 1e-12)
F = (l2 - (l2 - l1)*np.exp(-2*D/l2))/2; W = (.2, .1, .05, .025); T = [I0(w)/F for w in W]
for _ in range(3): T = [(2**(_ + 1)*T[i+1] - T[i])/(2**(_ + 1) - 1) for i in range(len(T) - 1)]      # extrapolate w -> 0
ok("Einstein coefficient Int e^{2A} dy finite, positive; first-order errors %s; extrapolated to w = 0 it equals [l2 - (l2 - l1)phi^2]/2 (error %.0e)" % (", ".join("%.3f" % (I0(w)/F - 1) for w in W), abs(T[0] - 1)), abs(T[0] - 1) < 1e-3)
pv = 1e-3; ok("full tensor kernel, w = 0.2: Gamma/p^2 -> that integral (error %.0e)" % abs(Gam(pv, .2)/pv**2/I0(.2) - 1), abs(Gam(pv, .2)/pv**2/I0(.2) - 1) < 1e-4)
v = [Gam(p, .2)/p**2 for p in (.003, .01, .03, .1, .3)]; ok("positive at every scale tried, next correction negative as in check13: no ghost", min(v) > 0 and all(np.diff(v) < 0))
print("     So Einstein gravity at the edge needs no edge tension: a smooth rise of the pressure gives it.")
print("[5] If the pressure never rises (P = 0 everywhere): A = 0, the flat axis; Int e^{2A} dy = L diverges, and GR-SM works per unit length.")
ok("weak curvature: Int_0^L e^{2A} dy / L -> 1 as P -> 0 at fixed L", all(abs(quad(lambda s: np.cosh(s*q)**-2, 0, 1)[0] - 1) < q*q for q in (.1, .01)))
print("ALL PASS")
