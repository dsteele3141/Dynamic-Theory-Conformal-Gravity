"""check17: the far-boundary log term is Bach/8 for EVERY 4D metric. sympy, exact.
Notation: P = Schouten, J = tr P, W = Weyl, Ric = 2P + J g, Riem = W + (g o P). D = covariant derivative.
From check10: g2 = -P and 4 h4 = 2 P^2 + Ric1[-P] - (1/2)|P|^2 g, Ric1[h] = (1/2)(D^c D_a h_bc + D^c D_b h_ac - Box h - D_a D_b tr h).
Standard identities used: D^c P_bc = D_b J (Bianchi) and the Ricci identity D^c D_a P_bc = D_a D_b J + X_ab,
   X_ab = Ric_a^d P_bd - R_dbca P^dc.
Bach_ab = Box P_ab - D^c D_a P_bc + P^cd W_acbd. Derivative terms Box P and DDJ then cancel in 4 h4 - Bach/2, leaving algebra."""
import sympy as sp, itertools
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
R4 = range(4); et = [-1, 1, 1, 1]; g = lambda a, b: et[a] if a == b else 0          # orthonormal frame at an arbitrary point
P = [[sp.Symbol('P%d%d' % (min(a, b), max(a, b))) for b in R4] for a in R4]; pr = list(itertools.combinations(R4, 2))
w = {}                                                             # general Weyl tensor: Riemann symmetries, then trace-free
def W(a, b, c, d):
    if a == b or c == d: return sp.Integer(0)
    s = 1
    if a > b: a, b, s = b, a, -s
    if c > d: c, d, s = d, c, -s
    i, j = sorted((pr.index((a, b)), pr.index((c, d)))); return s*w.setdefault((i, j), sp.Symbol('w%d%d' % (i, j)))
eq = [sum(et[c]*W(c, a, c, b) for c in R4) for a in R4 for b in range(a, 4)] + [W(0, 1, 2, 3) + W(0, 2, 3, 1) + W(0, 3, 1, 2)]
sol = sp.solve(eq, list(w.values()), dict=True)[0]; w = {k: sp.sympify(v).subs(sol) for k, v in w.items()}
free = set().union(*[v.free_symbols for v in w.values()]); ok("general Weyl tensor has %d free components, Schouten 10: all of the curvature" % len(free), len(free) == 10)
J = sum(et[a]*P[a][a] for a in R4); Ric = lambda a, b: 2*P[a][b] + J*g(a, b)
Rm = lambda a, b, c, d: W(a, b, c, d) + g(a, c)*P[b][d] - g(a, d)*P[b][c] + g(b, d)*P[a][c] - g(b, c)*P[a][d]
ok("trace of this Riemann tensor is Ric", all(sp.expand(sum(et[c]*Rm(c, a, c, b) for c in R4) - Ric(a, b)) == 0 for a in R4 for b in R4))
P2 = lambda a, b: sum(et[d]*P[a][d]*P[b][d] for d in R4); nP = sum(et[a]*P2(a, a) for a in R4)
X = lambda a, b: sum(et[d]*Ric(a, d)*P[b][d] for d in R4) - sum(et[c]*et[d]*Rm(d, b, c, a)*P[d][c] for c in R4 for d in R4)
PW = lambda a, b: sum(et[c]*et[d]*P[c][d]*W(a, c, b, d) for c in R4 for d in R4)
BP, DJ = sp.symbols('BoxP DDJ')
def diff(a, b):
    h4x4 = 2*P2(a, b) - sp.Rational(1, 2)*(2*DJ + X(a, b) + X(b, a) - BP - DJ) - nP*g(a, b)/2
    return sp.expand(h4x4 - (BP - DJ - X(a, b) + PW(a, b))/2)
ok("4 h4 = Bach/2, all 16 components, identically in P, W, Box P, DDJ: the log term is Bach/8 for every metric", all(diff(a, b) == 0 for a in R4 for b in R4))
sq = lambda T: sum(et[a]*et[b]*et[c]*et[d]*T(a, b, c, d)**2 for a in R4 for b in R4 for c in R4 for d in R4)
r2 = sum(et[a]*et[b]*Ric(a, b)**2 for a in R4 for b in R4); R = sum(et[a]*Ric(a, a) for a in R4)
ok("action density: C^2 - GB = 2(Ric^2 - R^2/3), identically", sp.expand(sq(W) - (sq(Rm) - 4*r2 + R**2) - 2*(r2 - R**2/3)) == 0)
print("     Equation for h4: matched to the 5D equations in check10 [1]. The identity with check10's numbers fixes all signs.")
print("ALL PASS")
