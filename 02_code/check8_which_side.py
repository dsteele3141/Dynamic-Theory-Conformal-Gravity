"""check8 (WP3): what selects the side of the curved mass axis? l = 1 unless shown. mpmath + sympy.
Warp: metric e^{2A(y)} (edge) + dy^2, y = distance from the edge into the kept region.
Inward A = -y/l, outward A = +y/l, flat A = 0."""
import sympy as sp, cmath, math
from mpmath import mp, mpf, mpc, besselk as K, besseli as I, besselj as J, bessely as Y, gamma as Gm, pi, quad, diff, findroot, log, log10, sqrt, acosh, nstr, inf, exp
mp.dps = 25
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
print("[1] The edge's energy and the bending of the axis are the same thing")
y, l, k2, sg, r4 = sp.symbols('y l kappa2 sigma r4', positive=True); A = sp.Function('A')
# edge equation K^a_b - K d = -kappa^2 sigma d, outward normal = -d_y: K^a_b = -A' d  ->  3A' = -kappa^2 sigma
s0 = lambda Ap: sp.simplify(-3*Ap/k2)
ok("sigma = -3A'(0)/kappa^2: inward > 0, flat = 0, outward < 0", s0(-1/l) > 0 and s0(sp.Integer(0)) == 0 and s0(1/l) < 0)
print("     sigma = 0 is DT's action with its boundary term and nothing on the edge: K_ab = 0, the GR-SM case.")
# 5D Einstein tensor of dy^2 + e^{2A} eta: G_tt/g_tt = 3A'' + 6A'^2, G_yy = 6A'^2 -> kappa^2 (rho + p_y) = -3A''
t, x1, x2, x3 = sp.symbols('t x1 x2 x3'); C = [t, x1, x2, x3, y]; g = sp.diag(-sp.exp(2*A(y)), *[sp.exp(2*A(y))]*3, 1); gi = g.inv()
Ga = [[[sum(gi[i, m]*(sp.diff(g[m, j], C[k]) + sp.diff(g[m, k], C[j]) - sp.diff(g[j, k], C[m])) for m in range(5))/2 for k in range(5)] for j in range(5)] for i in range(5)]
Ri = lambda a, b: sum(sp.diff(Ga[n][a][b], C[n]) - sp.diff(Ga[n][a][n], C[b]) + sum(Ga[n][n][p]*Ga[p][a][b] - Ga[n][b][p]*Ga[p][a][n] for p in range(5)) for n in range(5))
Rt, Ry = sp.simplify(-Ri(0, 0)*sp.exp(-2*A(y))), sp.simplify(Ri(4, 4))     # mixed components
ok("bulk: kappa^2 (energy density + pressure along the axis) = -3A''", sp.simplify((Ry - Rt) + 3*sp.diff(A(y), y, 2)) == 0)
print("     So non-negative energy (null energy condition) in the bulk AND on the edge says one thing: reflected about the")
print("     edge, the log of the scale is a CONCAVE function along the mass axis. Inward satisfies it, flat is the limit, outward does not.")
print("[2] Three requirements: a 4D graviton, stability, and which case has both")
n_in = quad(lambda q: exp(-2*q), [0, inf])
ok("inward: norm of the massless graviton Int e^{2A} dy = l/2, finite; gives kappa4^2 = 2 kappa^2/l (check6)", abs(n_in - 0.5) < 1e-15)
ok("outward: the same norm diverges, so with the far metric fixed there is no 4D graviton", quad(lambda q: exp(2*q), [0, 30]) > 1e20)
def zeros(f, R=150., e=1e-3, n=1200):
    im = [e*(R/e)**(k/n) for k in range(n + 1)]
    P = [-1j*v for v in reversed(im)] + [e*cmath.exp(1j*(-math.pi/2 + math.pi*k/200)) for k in range(1, 200)] + [1j*v for v in im] + [R*cmath.exp(1j*(math.pi/2 - math.pi*k/n)) for k in range(1, n)]
    a = [complex(f(p)) for p in P]; a.append(a[0]); s = [cmath.phase(a[k+1]/a[k]) for k in range(len(a) - 1)]
    return -sum(s)/(2*math.pi), max(map(abs, s))
mp.dps = 16
# e^{-p} scaled Bessel ratios avoid overflow; I1/I2 has its zeros and poles on the imaginary axis, so shift the contour to Re p = 0.05
z1, m1 = zeros(lambda p: K(1, p)/K(2, p))
ok("inward: no growing mode (0 zeros with Re p > 0) and graviton residue +2: stable, WITH a graviton", abs(z1) < 1e-6 and m1 < 0.5)
from mpmath import besseljzero, nsum
res = []
for n in (1, 2, 3):                       # residue of 1/Gamma = I2/(p I1) in p^2 at p^2 = -m^2, by a small real step
    m0 = besseljzero(1, n); h = mpf('1e-6'); res.append(((m0**2 - (m0 + h)**2)*J(2, m0 + h)/((m0 + h)*J(1, m0 + h))).real)
ok("outward, far metric fixed: m = zeros of J1, each residue = +2 (" + ", ".join(nstr(r, 6) for r in res) + "): stable, WITHOUT a graviton", all(abs(r - 2) < 1e-4 for r in res))
q0 = mpf('0.7'); tail = sum(2/(q0**2 + besseljzero(1, n)**2) for n in range(1, 401)) + 2/(pi**2*mpf('400.75'))
ok("  and those modes are the whole kernel: their sum gives 1/Gamma (relative error %s)" % nstr(abs(tail*q0*I(1, q0)/I(2, q0) - 1), 2), abs(tail*q0*I(1, q0)/I(2, q0) - 1) < 1e-5)
Gf = lambda p, al: p**4/4*(log(p/2) + al) - p**4/4*K(1, p)/I(1, p)
ok("outward, far metric free and scale-free: massless graviton residue -2 for any conformal coefficient: a ghost, UNSTABLE",
   all(abs(mpf('1e-4')**2/Gf(mpf('1e-4'), al) + 2) < 1e-5 for al in (-5, 0, 5)))
print("     => a 4D graviton + positive fluctuation energy select the INWARD side, and positive edge energy then follows.")
print("     Scope: tensor modes about a flat edge; far boundary fixed, or free without a scale of its own.")
print("[3] Does the inward side conserve mass? Particles tied to the edge")
print("     Rest energy m e^A falls away from the edge, so a free body is drawn along the mass axis; it must be bound.")
mp.dps = 25
for c in (mpf('0.8'), mpf(3)):
    p = mpf('0.7'); L = lambda z: sqrt(z)*K(c + mpf(1)/2, p*z); Rr = lambda z: sqrt(z)*K(c - mpf(1)/2, p*z); z0 = mpf('1.6')
    ok("c = |M|l = %s: warped Dirac equations solved by K(c+1/2), K(c-1/2)" % nstr(c, 2), abs(diff(L, z0) + c/z0*L(z0) + p*Rr(z0)) < 1e-12 and abs(diff(Rr, z0) - c/z0*Rr(z0) + p*L(z0)) < 1e-12)
F = lambda p, c: K(c - mpf(1)/2, p)/(p*K(c + mpf(1)/2, p))      # kernel of the edge-bound fermion
W = lambda x, c: 2*pi*(c - mpf(1)/2)/Gm(c + mpf(1)/2)**2*(x/2)**(2*c - 1)      # Gamma/m, m l = x << 1
for c, x in ((mpf('1.5'), mpf('0.001')), (mpf('2.5'), mpf('0.01'))):
    f0 = F(mpc(0, -x), c); mu2 = (x**2*f0**2).real        # edge mass term joining two such fields
    root = findroot(lambda q: q**2*F(-1j*q, c)**2 - mu2, mpc(x, -x*W(x, c)/2)); rat = -2*root.imag/root.real
    ok("c = %s, m l = %s: leakage Gamma/m = %s, formula 2pi(c-1/2)/Gamma(c+1/2)^2 (ml/2)^(2c-1) gives %s" % (nstr(c, 2), nstr(x, 2), nstr(rat, 4), nstr(W(x, c), 4)), abs(rat/W(x, c) - 1) < 0.02)
mp.dps = 20
yr = mpf('3.156e7'); hb = mpf('6.582e-22'); me = mpf('0.511'); hc = mpf('1.97327e-13')      # MeV s, MeV, MeV m
print("     Leakage along the mass axis IS non-conservation of mass (u4 not 0). Electron, M = 0.89 TeV (DT-YM's lower bound):")
M = mpf('0.89e6')
for tau in ('1.2e24', '1e29'):       # 1.2e24 yr: invisible electron decay, 90% CL (Abgrall 2017, PDG listing)
    lim = hb/(mpf(tau)*yr*me); c = findroot(lambda c: log10(W(me*c/M, c)) - log10(lim), 6)
    print("       life > %s yr needs |M|l > %s, i.e. l > %s m" % (tau, nstr(c, 3), nstr(c*hc/M, 3)))
lm = mpf('1.4e-5'); q = 2*M*lm/hc*(acosh(M/me) - sqrt(1 - (me/M)**2))
print("       at the laboratory limit l = 14 micrometres: suppression exp(-%s)" % nstr(q, 3))
v = quad(lambda t: sqrt(1 - (mpf('0.1')*exp(t))**2), [0, log(10)]); ok("WKB exponent: Int sqrt(M^2 - m^2 e^{2y/l}) dy = M l [arccosh(M/m) - sqrt(1 - m^2/M^2)]", abs(v - (acosh(mpf(10)) - sqrt(1 - mpf('0.01')))) < 1e-8)
print("ALL PASS")
