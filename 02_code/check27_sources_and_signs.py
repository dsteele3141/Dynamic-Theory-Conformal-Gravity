"""Sources and signs in the recovered theory: Mannheim's equation with matter, his star, light on the outward side, the sign of
gamma0, the freedom in alpha_g, and the edge spectrum with its units. (Added after review; tag F5.)"""
import sympy as sp, mpmath as mp
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
t, r, th, ph = X = sp.symbols('t r theta phi', positive=True); Q = sp.Rational
A, B, C = (sp.Function(n)(r) for n in 'ABC')
def curv(g):
    gi = g.inv(); R4 = range(4)
    G = [[[sp.simplify(sum(gi[a, d]*(g[d, b].diff(X[c]) + g[d, c].diff(X[b]) - g[b, c].diff(X[d])) for d in R4)/2) for c in R4] for b in R4] for a in R4]
    R = lambda a, b, c, d: G[a][b][d].diff(X[c]) - G[a][b][c].diff(X[d]) + sum(G[a][c][e]*G[e][b][d] - G[a][d][e]*G[e][b][c] for e in R4)
    Rm = [[[[sp.simplify(g[a, a]*R(a, b, c, d)) for d in R4] for c in R4] for b in R4] for a in R4]
    Ric = sp.Matrix(4, 4, lambda b, d: sp.simplify(sum(gi[a, a]*Rm[a][b][a][d] for a in R4))); Rs = sp.simplify(sum(gi[a, a]*Ric[a, a] for a in R4))
    W = [[[[sp.simplify(Rm[a][b][c][d] - (g[a, c]*Ric[b, d] - g[a, d]*Ric[b, c] - g[b, c]*Ric[a, d] + g[b, d]*Ric[a, c])/2
          + Rs*(g[a, c]*g[b, d] - g[a, d]*g[b, c])/6) for d in R4] for c in R4] for b in R4] for a in R4]
    return gi, G, Ric, Rs, W
def bach(g):          # W_ab = D^c D^d C_acbd + R^cd C_acbd / 2, as in the text, for a diagonal metric
    gi, G, Ric, Rs, C4 = curv(g); R4 = range(4)
    D1 = {}
    def d1(e, a, c, b, d):
        k = (e, a, c, b, d)
        if k not in D1:
            v = C4[a][c][b][d].diff(X[e])
            for f in R4: v -= G[f][e][a]*C4[f][c][b][d] + G[f][e][c]*C4[a][f][b][d] + G[f][e][b]*C4[a][c][f][d] + G[f][e][d]*C4[a][c][b][f]
            D1[k] = sp.simplify(v)
        return D1[k]
    V = [[[sp.simplify(sum(gi[d, d]*d1(d, a, c, b, d) for d in R4)) for b in R4] for c in R4] for a in R4]          # D^d C_acbd
    def dV(e, a, c, b): return V[a][c][b].diff(X[e]) - sum(G[f][e][a]*V[f][c][b] + G[f][e][c]*V[a][f][b] + G[f][e][b]*V[a][c][f] for f in R4)
    return lambda a, b: sp.simplify(sum(gi[c, c]*dV(c, a, c, b) for c in R4) + sum(gi[c, c]*gi[d, d]*Ric[c, d]*C4[a][c][b][d] for c in R4 for d in R4)/2)
# 1. normalisation of the sourced equation, from the reduced action (a radial variation of g_tt and g_rr)
gen = sp.diag(-A, B, r**2, r**2*sp.sin(th)**2)
gi, G, Ric, Rs, C4 = curv(gen); csq = sp.simplify(sum(gi[a, a]*gi[b, b]*gi[c, c]*gi[d, d]*C4[a][b][c][d]**2 for a in range(4) for b in range(4) for c in range(4) for d in range(4)))
Lr = sp.sqrt(A*B)*r**2*csq
def EL(L, q): return L.diff(q) - L.diff(q.diff(r)).diff(r) + L.diff(q.diff(r, 2)).diff(r, 2)
Wb = bach(gen); vals = {}
a_, b_ = 1 + r**2/7 + r**3/11, 1 + r/5 + r**2/13                                                        # any functions will do
def at(e): return sp.N(e.subs({A: a_, B: b_}).doit().subs({r: Q(13, 10), th: Q(7, 10)}), 30)
sq = sp.sqrt(A*B)*r**2                                                                                  # sqrt(-g)/sin(theta)
ctt = at(EL(Lr, A)/sq)*(-1)/at(Wb(0, 0)*gi[0, 0]**2); crr = at(EL(Lr, B)/sq)/at(Wb(1, 1)*gi[1, 1]**2)     # delta/delta g_ab, g_tt = -A
print("     (1/sqrt g) delta(Int sqrt g C^2)/delta g_ab = c W^ab: c =", sp.N(ctt, 12), sp.N(crr, 12))
ok("variation of the Weyl action is -4 W^ab, both components, on a metric with no special property", abs(ctt + 4) < 1e-20 and abs(crr + 4) < 1e-20)
print("     With L = -alpha_g C^2 + matter, T^ab = 2 delta S_m/delta g_ab: 8 alpha_g W^ab + T^ab = 0. Mannheim's W is -2 W here: 4 alpha_g W_M = T.")
# 2. his radial equation and his star
Wm = bach(sp.diag(-C, 1/C, r**2, r**2*sp.sin(th)**2)); up = lambda a, g: Wm(a, a)*g
dif = sp.simplify(up(0, -1/C) - up(1, C)); four = sp.simplify((r*C).diff(r, 4)/r)
kk = sp.simplify(dif/(C*four)); print("     W^0_0 - W^r_r = (%s) B (rB)''''/r" % kk)
ok("in his gauge W^0_0 - W^r_r = -(1/6) B (rB)''''/r, so (rB)''''/r = f = 3(T^0_0 - T^r_r)/(4 alpha_g B), his equation, exactly", sp.simplify(kk + Q(1, 6)) == 0)
s, R = sp.symbols('s R', positive=True); fs = 1 - s**2/R**2                                              # a smooth source inside r < R
I = lambda n, lo, hi: sp.integrate(s**n*fs, (s, lo, hi))
Bin = -r*I(2, 0, r)/2 - I(4, 0, r)/(6*r) - I(3, r, R)/2 - r**2*I(1, r, R)/6
Bout = -r*I(2, 0, R)/2 - I(4, 0, R)/(6*r)
ok("star: interior solution satisfies (rB)''''/r = f; B and three derivatives match -2 beta/r + gamma r outside",
   sp.simplify((r*Bin).diff(r, 4)/r - fs.subs(s, r)) == 0 and all(sp.simplify((Bin - Bout).diff(r, n).subs(r, R)) == 0 for n in range(4)))
print("     2 beta = (1/6) Int s^4 f, gamma = -(1/2) Int s^2 f. Dust: T^0_0 = -rho, f = -3 rho/(4 alpha_g B): alpha_g < 0 gives beta > 0, gamma < 0.")
# 3. light on the outward side: Phi = (G'm/r)(1 - 4x/3), Psi = (G'm/r)(1 - 2x/3), x = F exp(-u), u = mu r
F, mu, u = sp.symbols('F mu u', positive=True); x = F*sp.exp(-mu*r); Ph, Ps = (1 - Q(4, 3)*x)/r, (1 - Q(2, 3)*x)/r
ok("force: r^2 Phi' = (4/3)(1 + mu r) x - 1, attractive where (1 + mu r) x > 3/4", sp.simplify(r**2*Ph.diff(r) - (Q(4, 3)*(1 + mu*r)*x - 1)) == 0)
ok("light: r^2 (Phi + Psi)' = 2[(1 + mu r) x - 1]", sp.simplify(r**2*(Ph + Ps).diff(r) - 2*((1 + mu*r)*x - 1)) == 0)
Y = (1 + u)*(1 - sp.exp(-2*u))/(2*u)      # largest (1 + mu r) x for a density that is nowhere negative, outside the star: F <= sinh(u)/u
ok("(1 + u) exp(-u) sinh(u)/u < 1 is the same statement as tanh(u) < u", sp.simplify(((1 - Y)*2*u*sp.exp(u)/2 - (u*sp.cosh(u) - sp.sinh(u))).rewrite(sp.exp)) == 0)
ok("control: a point mass at mu r = 1/2 attracts although Psi/Phi = 3.11, so the ratio alone decides nothing",
   float((Q(4, 3)*Q(3, 2)*sp.exp(-Q(1, 2)) - 1)) > 0 and abs(float((1 - Q(2, 3)*sp.exp(-Q(1, 2)))/(1 - Q(4, 3)*sp.exp(-Q(1, 2)))) - 3.114) < 1e-3)
# 4. gamma0 and curvature: conformal static space has areal radius r/sqrt(B) and proper length Int dr/B
g0 = sp.symbols('gamma0', real=True); BB = 1 + g0*r; ar = r/sp.sqrt(BB); da = sp.simplify(ar.diff(r)*BB)
ok("B = 1 + gamma0 r is conformal to curvature K = -gamma0^2/4 for EITHER sign of gamma0", sp.simplify((1 - da**2)/ar**2 + g0**2/4) == 0)
# 5. alpha_g: outward side, far metric free, with the logarithm log(p/2) + al (al = log of the cut-off)
mp.mp.dps = 40; K, I_ = mp.besselk, mp.besseli
Gf = lambda p, al: p**4/4*(mp.log(p/2) + al) - p**4/4*K(1, p)/I_(1, p)
res = [((Gf(mp.mpf('1e-4'), al) + mp.mpf('1e-8')/2)/mp.mpf('1e-16')) - (al - mp.euler + mp.mpf(3)/4)/4 for al in (-5, 0, 5)]
ok("far metric free: Gamma = -p^2/2 + p^4 (al - gamma_E + 3/4)/4: no logarithm; a change of cut-off shifts alpha_g and nothing else", all(abs(v) < 1e-6 for v in res))
# 6. the sum over states with ell restored
l, p = mp.mpf(2), mp.mpf('0.7')
w = lambda m: 2/(mp.pi**2*l*m**2*(mp.besselj(1, m*l)**2 + mp.bessely(1, m*l)**2))
mp.mp.dps = 20; S = mp.quad(lambda q: 2*mp.exp(2*q)*w(mp.exp(q))/(p**2 + mp.exp(2*q)), mp.linspace(-40, 14, 28)); ex = K(2, p*l)/(p*K(1, p*l))
ok("ell = 2: 2/(ell p^2) + sum over states = K2/(p K1); without the factor 1/ell it fails", abs(2/(l*p*p) + S - ex) < 2e-6 and abs(2/(l*p*p) + l*S - ex) > 0.5)
print("ALL PASS")
