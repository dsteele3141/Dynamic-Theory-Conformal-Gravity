"""check7 (WP2 step 1): numbers that follow from check6 on the INWARD side, plus the outward side when the
far-boundary metric is free. l = 1 throughout. Uses mpmath."""
from mpmath import *
mp.dps = 20
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
w = lambda m: 2/(pi**2*m**2*(besselj(1, m)**2 + bessely(1, m)**2))       # check5: 1/Gamma = 2/p^2 + Int dm^2 w/(p^2+m^2)
G = lambda p: p*besselk(1, p)/besselk(2, p)
pts = [0, .1, .5, 1, 2, 5, 10, 20, 50, 200, 1000]
print("[1] Spectral form of the exact kernel")
for p in (mpf('0.5'), mpf(3)):
    v = 2/p**2 + quad(lambda m: 2*m*w(m)/(p**2 + m**2), pts + [10**4, 10**5]) + 2/(pi*mpf(10)**5)
    ok("p = %s: massless graviton + positive continuum = 1/Gamma (relative error %s)" % (nstr(p, 2), nstr(abs(v*G(p) - 1), 2)), abs(v*G(p) - 1) < 2e-6)
print("[2] Potentials of a point mass, relative to Newton's -G M/r")
def Y(r): return quad(lambda m: 2*m*w(m)*exp(-m*r), [x/r for x in (0, .1, .5, 1, 2, 5, 10, 20, 45)])/2      # continuum / massless
Phi = lambda r: 2*(mpf(2)/3*(1 + Y(r)) - mpf(1)/6); Psi = lambda r: 2*(mpf(1)/3*(1 + Y(r)) + mpf(1)/6)
for r in ('0.1', '1', '10', '100'):
    r = mpf(r); print("     r = %5s l: Phi/Newton = %s, Psi/Newton = %s, gamma = %s" % (nstr(r, 3), nstr(Phi(r), 7), nstr(Psi(r), 7), nstr(Psi(r)/Phi(r), 7)))
r = mpf(300)
ok("long distance: Phi correction x r^2 = %s (2/3 expected)" % nstr((Phi(r) - 1)*r**2, 6), abs((Phi(r) - 1)*r**2 - mpf(2)/3) < 2e-3)
ok("long distance: Psi correction x r^2 = %s (1/3 expected)" % nstr((Psi(r) - 1)*r**2, 6), abs((Psi(r) - 1)*r**2 - mpf(1)/3) < 2e-3)
print("     No linear term appears: the first correction to Newton falls faster than 1/r, it does not grow.")
print("[3] Binary pulsar: extra energy loss into the continuum, units of (omega l)^2")
c = quad(lambda x: 2*x*(19 + 22*x**2 + 4*x**4)/18*sqrt(1 - x**2), [0, 1])/4     # November's helicity sum, weight 1/2 against 2
print("     P/P_GR = 1 + %s (omega l)^2 for omega l << 1 (massive-mode factors taken from the November script)" % nstr(c, 6))
om = 4*pi/27907; L = mpf('5e-5')/299792458
print("     PSR B1913+16 with l = 50 micrometres: correction = %s (measured to about 1e-3)" % nstr(c*(om*L)**2, 3))
print("[4] OUTWARD side with a free far-boundary metric: kernel for that metric, far cutoff e")
e = mpf('1e-4')
def far(p):
    h = e**2*(besselk(2, p*e)*besseli(1, p) + besseli(2, p*e)*besselk(1, p)); d = p*e**2*(-besselk(1, p*e)*besseli(1, p) + besseli(1, p*e)*besselk(1, p))
    return -d/h/e**3 - G(p*e)*0 - p*besselk(1, p*e)/besselk(2, p*e)/e**3
for p in (mpf('0.1'), mpf(1)):
    ok("p = %s: edge's contribution = -(p^4/4) K1/I1" % nstr(p, 2), abs(far(p)/(-p**4/4*besselk(1, p)/besseli(1, p)) - 1) < 1e-5)
p = mpf('1e-3')
ok("small p: -p^2/2, Einstein's term with the WRONG sign (November's a < 0, now with the edge's full weight)", abs(-p**4/4*besselk(1, p)/besseli(1, p)/(-p**2/2) - 1) < 1e-4)
print("[5] Laboratory bound on l (INWARD side)")
# Adelberger et al., PRL 98, 131104 (2007), arXiv:hep-ph/0611223, Table I, k = 3, 68% confidence:
# V = -(G M m/r) beta3 (1 mm/r)^2 with |beta3| < 1.3e-4. Here beta3 (1 mm)^2 = (2/3) l^2.
lmax = sqrt(mpf('1.3e-4')*3/2)
ok("l < %s mm, i.e. 14 micrometres (68%% confidence)" % nstr(lmax, 3), abs(lmax*1000 - 14) < 0.1)
print("     The potentials in [2] at the 50 micrometre separations tested: r/l = 3.6, exact/leading correction = %s" % nstr((Phi(mpf('3.6')) - 1)*mpf('3.6')**2*3/2, 3))
print("ALL PASS")
