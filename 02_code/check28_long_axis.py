"""When Mannheim's action appears: the limit of a long axis, L = D/ell -> oo. His Weyl term grows with L; every other term of fourth order does not.
Also: matter that depends on S, scalar ripples without a massless or growing mode, and the p^4 term with edge and wall. (Added after the second review; tag F6.)
Units ell = 1, kappa^2 = 1 where not shown."""
import sympy as sp, mpmath as mp
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
z, H, v, e, Z, n = sp.symbols('z H v epsilon zeta n', positive=True); Q = sp.Rational
print("[1] What multiplies the logarithm of the cut-off")
# bulk action on the solution: (1/2k^2)(R5 + 12) sqrt(g) = -4 sqrt(g)/k^2. De Sitter far metric: g(z) = (1 - H^2 z^2/4)^2 g0, C = 0, Euler = 24 H^4
bulk = sp.expand(-4*(1 - H**2*z**2/4)**4/z**5); I = sp.integrate(bulk, (z, e, Z)); lg = sp.expand(sp.expand_log(I)).coeff(sp.log(Z))
ok("de Sitter far metric: coefficient of ln(zeta/epsilon) = (C^2 - Euler)/16 = -3H^4/2, a total derivative", sp.simplify(lg - (0 - 24*H**4)/16) == 0)
ok("it does not depend on the position zeta of the other end: ln(epsilon) has the opposite coefficient and no zeta", sp.simplify(sp.expand(sp.expand_log(I)).coeff(sp.log(e)) + lg) == 0)
# moving end, flat far metric: C = Euler = 0
f = 3*(sp.sqrt(1 - v**2) - 1 + v*sp.atanh(v)); s = sp.series(f, v, 0, 6).removeO()
ok("moving end in flat space: 3v^2/2 + 5v^4/8 (in 1/(k^2 zeta^4)): the v^4 term is there and carries no logarithm", sp.simplify(s - Q(3, 2)*v**2 - Q(5, 8)*v**4) == 0)
print("[2] Orders in 1/L when lengths are measured in sqrt(L): derivative ~ L^(-1/2), delta ~ 1/L, T ~ 1/L")
L = sp.symbols('L', positive=True); order = {"S kinetic, S^2 R": (0, 2, 0), "Weyl": (1, 4, 0), "delta S^4": (0, 0, 1), "ln S (C^2 - Euler), v^4": (0, 4, 0), "delta v^2": (0, 2, 1), "sixth order": (0, 6, 0)}
deg = {k: a - Q(b, 2) - c for k, (a, b, c) in order.items()}
E0 = deg["S kinetic, S^2 R"]; print("     relative order:", {k: "L^%s" % (d - E0) for k, d in deg.items()})
ok("Mannheim's three terms are of one order; every other term is smaller by 1/L or more", deg["Weyl"] == deg["delta S^4"] == E0 and all(d - E0 <= -1 for k, d in deg.items() if k not in ("S kinetic, S^2 R", "Weyl", "delta S^4")))
print("[3] The complete linear response of the edge, far metric free, against the local theory")
mp.mp.dps = 30; I_, K = mp.besseli, mp.besselk
G = lambda p, L: p**4/4*(mp.log(p/2) - L - K(1, p)/I_(1, p)); full = lambda p, L: I_(2, p)/(p*I_(1, p)) + (p/(2*I_(1, p)))**2/G(p, L)
def direct(p, L):       # the same from the profile z^2 (K2 + b I2)
    b = mp.log(p/2) - L; return (K(2, p) + b*I_(2, p))/(p*(-K(1, p) + b*I_(1, p)))
ok("two forms of the exact response agree", all(abs(direct(p, L)/full(p, L) - 1) < mp.mpf(10)**-20 for p in (mp.mpf('.1'), mp.mpf('.8')) for L in (5, 50)))
err = {}
for L_ in (10, 100, 1000, 10000):
    m = mp.sqrt(mp.mpf(2)/L_); err[L_] = [full(x*m, L_)*(-((x*m)**2/2 + (x*m)**4*L_/4)) - 1 for x in (mp.mpf(1)/3, 1, 2)]
    print("     L = %5d: exact/local - 1 at p = mu/3, mu, 2mu: %s" % (L_, ", ".join(mp.nstr(q, 3) for q in err[L_])))
ok("the difference falls in proportion to 1/L (ratio 10 per decade, within 15%%), mu^2 = 2/(ell D)" % (), all(abs(err[1000][i]/err[10000][i]/10 - 1) < .15 for i in range(3)))
z0 = [mp.findroot(lambda x: x - mp.log(2) - L_ - K(1, mp.exp(x))/I_(1, mp.exp(x)), L_ + mp.log(2)) for L_ in (5, 20)]
ok("the only growing mode of the exact kernel sits at p = 2 exp(L)/ell, beyond the cut-off exp(L)/ell", all(abs(z0[i] - mp.log(2) - (5, 20)[i]) < 1e-6 for i in range(2)))
mono = [mp.log(p/2) - 5 - K(1, p)/I_(1, p) for p in [mp.mpf(10)**(k/mp.mpf(4)) for k in range(-12, 9)]]
ok("and it is the only one: the bracket rises steadily with p", all(b > a for a, b in zip(mono, mono[1:])))
print("[4] Matter with mass h S: trace of the whole stress tensor")
t, r, th, ph = X = sp.symbols('t r theta phi', positive=True); lam = sp.symbols('lambda'); A, B, S = (sp.Function(q)(r) for q in 'ABS')
g = sp.diag(-A, B, r**2, r**2*sp.sin(th)**2); gi = g.inv(); R4 = range(4)
Gm = [[[sp.simplify(sum(gi[a, d]*(g[d, b].diff(X[c]) + g[d, c].diff(X[b]) - g[b, c].diff(X[d])) for d in R4)/2) for c in R4] for b in R4] for a in R4]
Ric = sp.Matrix(4, 4, lambda b, c: sp.simplify(sum(Gm[a][b][c].diff(X[a]) - Gm[a][b][a].diff(X[c]) + sum(Gm[a][a][k]*Gm[k][b][c] - Gm[a][c][k]*Gm[k][b][a] for k in R4) for a in R4)))
Rs = sp.simplify(sum(gi[a, a]*Ric[a, a] for a in R4)); dd = lambda F, a, b: F.diff(X[a], X[b]) - sum(Gm[k][a][b]*F.diff(X[k]) for k in R4); box = lambda F: sum(gi[a, a]*dd(F, a, a) for a in R4)
dS2 = sum(gi[a, a]*S.diff(X[a])**2 for a in R4)
Ts = lambda a, b: S.diff(X[a])*S.diff(X[b]) - g[a, b]*dS2/2 + ((Ric[a, b] - g[a, b]*Rs/2)*S**2 + g[a, b]*box(S**2) - dd(S**2, a, b))/6 - g[a, b]*lam*S**4
tr = sum(gi[a, a]*Ts(a, a) for a in R4); eq = box(S) - Rs*S/6 - 4*lam*S**3
ok("static spherical metric, any S(r): T_S^a_a = S (Box S - R S/6 - 4 lambda S^3)", sp.simplify(tr - S*eq) == 0)
print("     The equation of S is Box S - R S/6 - 4 lambda S^3 + J = 0. For matter of mass hS (worldline or Dirac field) T_m^a_a = S J, so the total trace vanishes.")
print("[5] Scalar ripples: identity behind the proof")
x = sp.symbols('x'); u0, q = sp.Function('u0')(x), sp.Function('q')(x); u = u0*q
ok("u(-u'' + (u0''/u0) u) = u0^2 q'^2 - (u0^2 q q')', u = u0 q", sp.simplify(u*(-u.diff(x, 2) + u0.diff(x, 2)/u0*u) - (u0**2*q.diff(x)**2 - (u0**2*q*q.diff(x)).diff(x))) == 0)
print("[6] Edge and wall: the p^4 term at finite distance")
def Gam(p, l1, l2, D):
    w = mp.exp(-D/l2); a, c = l2/w, l1/w; k2 = p*K(1, p*c)/K(2, p*c)*w**-1                # -h_y/h beyond the wall
    rat = lambda b, y: (p*y/l2)*(K(1, p*y) - b*I_(1, p*y))/(K(2, p*y) + b*I_(2, p*y))    # -h_y/h before it
    kk = k2*l2/(p*a); b = (K(1, p*a) - kk*K(2, p*a))/(I_(1, p*a) + kk*I_(2, p*a)); return rat(b, l2), w
mp.mp.dps = 40; l1, l2 = mp.mpf('.6'), mp.mpf(1); qq = 1 - l1/l2; dev = []
for D in (1, 2, 4, 8):
    p = mp.mpf('1e-4')*mp.exp(-D); gm, w = Gam(p, l1, l2, D); num = (gm - p**2*(l2 - (l2 - l1)*w**2)/2)/p**4
    c = l1**3/4*(mp.log(p*l1/(2*w)) + mp.euler) - l2**2/4*(D - qq*l2*(1 - w**2) + qq**2*l2*(1 - w**4)/4); dev.append(abs(num/c - 1)); print("     D = %d: %s, formula %s" % (D, mp.nstr(num, 9), mp.nstr(c, 9)))
ok("p^4 coefficient = l1^3/4 [ln(p l1/2w) + gamma_E] - l2^2/4 [D - q l2(1 - w^2) + q^2 l2(1 - w^4)/4]", max(dev) < 1e-6)
print("ALL PASS")
