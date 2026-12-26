"""check5: which side of the warped mass axis is kept decides the sign of gravity at DT's edge.
Bulk AdS5, l = 1, edge at z = Z = 1; tensor mode h(z): (h'/z^3)' = p^2 h/z^3, p = Euclidean momentum.
Gamma(p) = outward normal derivative of h / h at the edge = quadratic action for the edge metric
(edge tension tuned so that flat space is a solution). Gamma > 0 means the healthy sign.
Inward side  z > 1 (warp falls away from the edge; Mannheim & Simbotin's M4+): h = z^2 K2(pz)
Outward side z < 1 (warp grows; M4-, the side used in the November 2026 scripts): h = z^2 I2(pz)
Numerical checks of standard Bessel-function facts; a proof belongs in the Sage/Lean corpus."""
import cmath, math
from mpmath import mp, mpf, mpc, besselk as K, besseli as I, bessely as Y, besselj as J, log, euler, pi, diff, besseljzero, findroot, nstr
mp.dps = 25
def ok(s, c):
    print("  [%s] %s" % ("PASS" if c else "FAIL", s)); assert c, s
inw = lambda p: p*K(1, p)/K(2, p)
out = lambda p: p*I(1, p)/I(2, p)
print("[1] Kernels follow from the mode functions")
for p in (mpf('0.3'), mpf(2)):
    hk = lambda z: z**2*K(2, p*z); hi = lambda z: z**2*I(2, p*z)
    ode = lambda h: diff(lambda z: diff(h, z)/z**3, mpf('1.7')) - p**2*h(mpf('1.7'))/mpf('1.7')**3
    ok("p=%s: both modes solve the bulk equation" % nstr(p, 3), abs(ode(hk)) < 1e-9 and abs(ode(hi)) < 1e-9)
    ok("p=%s: -h'/h = p K1/K2 inward, h'/h = p I1/I2 outward" % nstr(p, 3), abs(-diff(hk, 1)/hk(1) - inw(p)) < 1e-12 and abs(diff(hi, 1)/hi(1) - out(p)) < 1e-12)
print("[2] Inward side at long distance: Einstein term first, conformal (p^4 log p) term next")
ser = lambda p: p**2/2 + p**4/4*(log(p/2) + euler)
r = [abs((inw(mpf(p)) - ser(mpf(p)))/mpf(p)**4) for p in ('0.1', '0.01', '0.001')]
ok("Gamma = p^2/2 + (p^4/4)(log(p/2) + gamma_E) + o(p^4): remainder/p^4 = " + ", ".join(nstr(x, 3) for x in r), r[0] > r[1] > r[2] and r[2] < 1e-5)
ok("Einstein coefficient +1/2 > 0: attractive gravity, healthy massless graviton", abs(inw(mpf('1e-4'))/mpf('1e-8') - 0.5) < 1e-6)
print("[3] Inward side: no ghost and no tachyon in the exact kernel")
def zeros(g, R=200., e=1e-3, n=1500):
    im = [e*(R/e)**(k/n) for k in range(n + 1)]
    P = [-1j*y for y in reversed(im)] + [e*cmath.exp(1j*(-math.pi/2 + math.pi*k/200)) for k in range(1, 200)] + [1j*y for y in im] + [R*cmath.exp(1j*(math.pi/2 - math.pi*k/n)) for k in range(1, n)]
    a = [complex(g(p)) for p in P]; a.append(a[0]); s = [cmath.phase(a[k+1]/a[k]) for k in range(len(a) - 1)]
    assert max(map(abs, s)) < 0.5
    return -sum(s)/(2*math.pi)
mp.dps = 16
ok("control: the counter finds the one zero of p - 3", abs(zeros(lambda p: p - 3) - 1) < 1e-6)
ok("K1/K2 has no zero with Re p > 0 (|p| from 1e-3 to 200)", abs(zeros(lambda p: K(1, p)/K(2, p))) < 1e-6)
rho = lambda m: (K(2, mpc(0, -m))/(mpc(0, -m)*K(1, mpc(0, -m)))).imag/pi
closed = lambda m: 2/(pi**2*m**2*(J(1, m)**2 + Y(1, m)**2))
M = [mpf(10)**(mpf(k)/10) for k in range(-20, 21)]
ok("continuum weight = 2/[pi^2 m^2 (J1^2 + Y1^2)], positive for every m", all(abs(rho(m)/closed(m) - 1) < 1e-8 and closed(m) > 0 for m in M))
print("[4] Local truncation p^2/2 + c p^4 with constant c (the November model's form, a R + b C^2)")
from mpmath import sqrt
for c in (mpf('0.1'), mpf('-0.1')):
    p2 = -1/(2*c); # 1/Gamma = 2/p^2 + (1/c)/(p2) * 1/(p^2 - p2)
    lhs = 1/(mpf('0.7')**2/2 + c*mpf('0.7')**4); rhs = 2/mpf('0.7')**2 + (1/(c*p2))/(mpf('0.7')**2 - p2)
    ok("c=%s: one extra pole at p^2 = %s with residue %s, opposite to the graviton's +2 (%s)" % (nstr(c, 2), nstr(p2, 3), nstr(1/(c*p2), 3), "massive ghost" if p2 < 0 else "tachyon"), abs(lhs - rhs) < 1e-12 and abs(1/(c*p2) + 2) < 1e-12)
print("     The exact inward kernel [3] has neither: the extra pole comes from cutting the series, not from the 5D theory.")
g = lambda p: p/2 + p**3/4*(log(p/2) + euler)
print("     (Series kept with its logarithm: zeros with Re p > 0, |p| < 200 = %d)" % round(zeros(g)))
print("[5] Outward side (November's), metric held fixed at the far boundary")
ok("Gamma(0) = 4: no massless graviton of its own", abs(out(mpf('1e-4')) - 4) < 1e-6)
ok("poles of the edge propagator at m = zeros of J1 (Mannheim & Simbotin's discrete M4- spectrum)", all(abs(out(mpc(0, besseljzero(1, n)))) < 1e-10 for n in (1, 2, 3)))
print("[6] Adding the edge's own Einstein term rho p^2")
for q in (0.5, 0.0, -0.1, -0.3, -0.5):
    print("     rho = %5.2f: Einstein coefficient %.2f, tachyons %d" % (q, .5 + q, round(zeros(lambda p: K(1, p)/K(2, p) + q*p))))
x = [(inw(mpf(p)) - mpf(p)**2/2)/(mpf(p)**4/4*(log(mpf(p)/2) + euler)) for p in ('0.01', '0.001')]
ok("rho = -1/2 leaves the conformal p^4 log p term alone: ratio " + ", ".join(nstr(y, 8) for y in x), abs(x[1] - 1) < 1e-5)
print("ALL PASS")
