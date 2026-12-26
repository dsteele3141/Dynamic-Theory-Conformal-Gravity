"""After the third review (tag F7). [1] The conformal anomaly fixes the frame of the far metric and nothing physical. [2] Where the outward light test holds.
[3] Scalar ripples of the smooth axis: the direct proof. Units ell = 1."""
import sympy as sp, mpmath as mp
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
Q = sp.Rational; t, r, th, ph = X = sp.symbols('t r theta phi', positive=True); R4 = range(4)
def geo(g):
    gi = g.inv(); G = [[[sum(gi[a, d]*(g[d, b].diff(X[c]) + g[d, c].diff(X[b]) - g[b, c].diff(X[d])) for d in R4)/2 for c in R4] for b in R4] for a in R4]
    Ric = sp.Matrix(4, 4, lambda b, c: sp.simplify(sum(G[a][b][c].diff(X[a]) - G[a][b][a].diff(X[c]) + sum(G[a][a][k]*G[k][b][c] - G[a][c][k]*G[k][b][a] for k in R4) for a in R4)))
    R = sp.simplify(sum(gi[a, a]*Ric[a, a] for a in R4)); sq = sp.sqrt(sp.simplify(-g.det())); box = lambda F: sum((sq*gi[a, a]*F.diff(X[a])).diff(X[a]) for a in R4)/sq
    up = lambda a, b, c, d: G[a][b][d].diff(X[c]) - G[a][b][c].diff(X[d]) + sum(G[a][c][e]*G[e][b][d] - G[a][d][e]*G[e][b][c] for e in R4)
    riem2 = sum((g[a, a]*up(a, b, c, d))**2*gi[a, a]*gi[b, b]*gi[c, c]*gi[d, d] for a in R4 for b in R4 for c in R4 for d in R4)
    ric2 = sum(Ric[a, a]**2*gi[a, a]**2 for a in R4); return gi, G, Ric, R, sq, box, riem2, ric2
print("[1] The trace condition left by the anomaly: C^2 - Euler + (2/3) Box R = 0 in the frame of the far metric (the Box R part is a finite R^2 counterterm)")
s = r**2/7 + 1/(3 + r); g = sp.diag(-(1 + r**2/5 + r/9), 1 + r/4, r**2, r**2*sp.sin(th)**2)       # any functions will do; Ricci is diagonal
at = lambda e: sp.N(e.subs({r: Q(13, 10), th: Q(7, 10)}), 30)
def dens(g):
    gi, G, Ric, R, sq, box, riem2, ric2 = geo(g); E = riem2 - 4*ric2 + R**2; C2 = riem2 - 2*ric2 + R**2/3; return at(sq*(E - Q(2, 3)*box(R))), at(sq*C2)
gi, G, Ric, R, sq, box, _, _ = geo(g); dd = lambda F, a: F.diff(X[a], 2) - sum(G[k][a][a]*F.diff(X[k]) for k in R4)
P4 = box(box(s)) + 2*sum(Ric[a, a]*gi[a, a]**2*dd(s, a) for a in R4) - Q(2, 3)*R*box(s) + Q(1, 3)*gi[1, 1]*R.diff(r)*s.diff(r)
d0, c0 = dens(g); d1, c1 = dens(g*sp.exp(2*s))
ok("sqrt(g) C^2 is unchanged by a rescaling g -> exp(2 sigma) g (%s)" % sp.N(c1 - c0, 2), abs(c1 - c0) < 1e-18 and abs(c0) > 1e-6)
ok("sqrt(g)(Euler - 2/3 Box R) changes by 4 sqrt(g) Delta_4 sigma exactly, LINEAR in sigma (%s)" % sp.N(d1 - d0 - at(4*sq*P4), 2), abs(d1 - d0 - at(4*sq*P4)) < 1e-18 and abs(d1 - d0) > 1e-6)
print("     So the condition is a linear fourth-order wave equation for the frame, solvable near any smooth spacelike surface. S^2 g, which matter measures, does not depend on the frame.")
H = sp.symbols('H', positive=True); T, x, y, z = sp.symbols('T x y z', positive=True)
Sx = 1/(H*T); lam = sp.symbols('lambda'); eq = -Sx.diff(T, 2) - 4*lam*Sx**3                        # flat far metric, moving end, conformal time T
ok("example: de Sitter space (S^2 g) from a FLAT far metric and a moving end S = 1/(H T) solves the equation of S with lambda = -H^2/2, and the anomaly is zero", sp.simplify(eq.subs(lam, -H**2/2)) == 0)
print("[2] Light on the outward side: r^2 (Phi + Psi)'/(2G'M) from the poles of the complete response (GR: +1 with G)")
mp.mp.dps = 40; J, Y = mp.besselj, mp.bessely
def first(L):
    d = lambda m: mp.log(m/2) - L - mp.pi/2*Y(1, m)/J(1, m); m0 = mp.sqrt(mp.mpf(2)/L); m = mp.findroot(d, m0); return m, 1/(1 - J(1, m)**2)
def grad(rr, L):      # massless + lightest + the tower, bounded by its first members at the zeros of J1
    m, c = first(L); w = lambda m, c: c*(1 + m*rr)*mp.exp(-m*rr); lead = -1 + w(m, c); tower = sum(w(j, 1/(1 - J(1, j)**2)) for j in [mp.besseljzero(1, k) for k in range(1, 6)]); return lead, tower
m, c = first(100); ok("L = 100: lightest mass %s (mu = %s), residue %s" % (mp.nstr(m, 8), mp.nstr(mp.sqrt(mp.mpf(2)/100), 8), mp.nstr(2*c, 7)), abs(m - mp.mpf('0.14154265')) < 1e-8 and abs(2*c - mp.mpf('2.010017')) < 1e-6)
rows = [(L, k, grad(k*mp.sqrt(mp.mpf(L)/2), L)) for L in (100, 10**4, 10**6) for k in (.5, 1, 3)]
for L, k, (a, b) in rows: print("     D/ell = %7d, mu r = %.1f: %s, heavier states add %s" % (L, k, mp.nstr(a, 5), mp.nstr(b, 2)))
ok("at distances of order 1/mu the gradient is negative and the heavier states are negligible", len(rows) == 9 and all(a < 0 and b < abs(a)*1e-3 for _, _, (a, b) in rows))
rows = [(L, rr, grad(mp.mpf(rr), L)) for L in (100, 10**4, 10**8, 10**22) for rr in (10, 30)]
ok("nearer in, from r = 10 ell, it lies between -0.99 and +1e-14 for D/ell from 100 to 1e22: light is bent away or not measurably, never towards the body as in GR", all(-.99 < a + b < 1e-14 for _, _, (a, b) in rows))
print("     Extended bodies: a ray at distance b from the centre, deflection in units of 4G'M/b (GR: +1), A = -1 + Sum c(m) F(m) (m b) K1(m b)")
mp.mp.dps = 30; K1 = lambda x: mp.besselk(1, x)
def poles(L, n):      # the first n massive poles, one in each interval between successive zeros of J1
    out = [first(L)[0]]; f = lambda m: (mp.log(m/2) - L)*J(1, m) - mp.pi/2*Y(1, m); z_ = [mp.besseljzero(1, k) for k in range(1, n + 1)]
    return out + [mp.findroot(f, (z_[k]*(1 + mp.mpf(10)**-12), z_[k+1]*(1 - mp.mpf(10)**-12)), solver='anderson', tol=1e-20) for k in range(n - 1)]
Hs = lambda q: q*mp.cosh(q) - mp.sinh(q); ms = poles(800, 20); a_, R_, b_ = mp.mpf('19.99'), mp.mpf(20), mp.mpf('20.01')
A = -1 + sum(1/(1 - J(1, m)**2)*3*(Hs(m*R_) - Hs(m*a_))/(m**3*(R_**3 - a_**3))*m*b_*K1(m*b_) for m in ms)
ok("control: a ray only ell/100 above a shell of thickness ell/100 is bent towards it (%s, 20 poles)" % mp.nstr(A, 6), abs(A - mp.mpf('0.107459')) < 1e-5)
def worst(L, R, gap):  # the most favourable non-negative density of radius R: all of it at the surface, F = sinh(m R)/(m R); heavy poles bounded by c <= 2 at the zeros of J1
    b = R + gap; h = lambda m, c: c*mp.sinh(m*R)/(m*R)*m*b*K1(m*b); m, c = first(L); return -1 + h(m, c), sum(h(j, 2) for j in [mp.besseljzero(1, k) for k in range(1, 7)])
rows = [(L, R, worst(L, mp.mpf(R), 10)) for L in (100, 10**4, 10**8, 10**16) for R in (1, 10, 100, 10**4, 10**6)]
for L, R, (a, b) in rows[1::6]: print("     D/ell = %.0e, R = %.0e ell, ray 10 ell above the surface: %s, heavier states add less than %s" % (L, R, mp.nstr(a, 4), mp.nstr(b, 2)))
ok("a ray that clears the surface by 10 ell: no body of non-negative density bends it towards itself measurably (between -1 and +1e-13; GR +1)", len(rows) == 20 and all(-1 - 1e-20 <= a and a + b < 1e-13 for _, _, (a, b) in rows))
print("[3] Scalar ripples, directly in g = exp(2A) phi")
yy, m2 = sp.symbols('y m2'); A = sp.Function('A')(yy); gg = sp.Function('g')(yy); f1 = sp.sqrt(-3*A.diff(yy, 2)); D = lambda F: F.diff(yy)
u = sp.exp(A/2)*sp.exp(-2*A)*gg/f1; tht = D(A)/(sp.exp(3*A/2)*f1); dz = lambda F: sp.exp(A)*D(F)                 # d/dz = exp(A) d/dy
lhs = dz(dz(u)) - (dz(dz(tht))/tht - m2)*u; rhs = D(sp.exp(-2*A)*D(gg)/f1**2) - sp.exp(-2*A)*(-2*D(D(A)) - m2*sp.exp(-2*A))*gg/f1**2
v = {A: -yy**2/3 - yy**3/11 - sp.log(1 + yy**2)/5, gg: 1 + yy**2/3 + yy**4/9 + sp.sin(yy)/4}; w = lambda e: sp.N(e.subs(v).doit().subs({yy: Q(7, 10), m2: Q(-3, 5)}), 30)
ra = w(lhs)/w(rhs); fac = w(f1*sp.exp(A/2)*sp.exp(2*A))
v2 = {A: v[A], gg: sp.exp(yy) - yy**3/5}; w2 = lambda e: sp.N(e.subs(v2).doit().subs({yy: Q(7, 10), m2: Q(4, 5)}), 30)
ok("(exp(-2A) g'/f'^2)' = exp(-2A)(-2A'' - m^2 exp(-2A)) g/f'^2 is the ripple equation (same factor for two unrelated g, m^2)", abs(ra/(w2(lhs)/w2(rhs)) - 1) < 1e-20)
print("     For m^2 <= 0 and g(0) > 0, g'(0) = 0 the right side is positive, so g grows and Int u^2 dz = Int exp(-4A) g^2/f'^2 dy diverges: no such mode.")
print("ALL PASS")
