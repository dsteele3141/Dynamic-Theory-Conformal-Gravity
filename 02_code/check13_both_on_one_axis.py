"""check13 (WP5): Einstein's and Mannheim's gravity on one mass axis. sympy (exact) + mpmath (full 5D kernel).
A(y) = log scale of the 4D metric along the axis. Region curvature lengths l2 (before the wall), l1 (after it)."""
import sympy as sp
from mpmath import mp, mpf, besselk as BK, besseli as BI, log as mlog, exp as mexp, matrix, lu_solve
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
l1, l2, k2, f = sp.symbols('l1 l2 kappa2 phi', positive=True); Q = sp.Rational
sig = 3/k2*(1/l1 - 1/l2)
print("[A] One wall, a region on each side: A falls with slope -1/l2 before it and -1/l1 after it (Mannheim side | Einstein side)")
E1 = (l1 - l2)/(4*k2)                                              # coefficient of R: + inward (check6), - outward (check11), far boundary renormalised
ok("wall energy sigma = (3/kappa^2)(1/l1 - 1/l2) and Einstein coefficient (l1 - l2)/4kappa^2: product = -(3/4)(l1 - l2)^2/(kappa^4 l1 l2) <= 0",
   sp.simplify(sig*E1 + Q(3, 4)*(l1 - l2)**2/(k2**2*l1*l2)) == 0)
print("     So with nothing else on the axis, positive energy and attractive gravity exclude each other.")
print("[B] DT's half-line: starts at an edge (x4 = 0, positive energy, slope -1/l2), wall at distance D, then infinite with l1")
t = sp.symbols('t'); w = sp.Function('omega')(t)
def L_region(s, l):                                                # s = -1: region before the wall (check11); s = +1: region after it, same steps
    e = sp.symbols('e'); Z = sp.Function('zeta')(t); Zd, Zdd = e*sp.diff(Z, t), e**2*sp.diff(Z, t, 2); n = sp.sqrt(1 - Zd**2)
    K = (-4/l)/n + Z/l*(Zdd/n + Zd**2*Zdd/n**3)
    L = -s*(l**3/(k2*Z**4) + l**4/Z**4*n*K/k2) - (3*s/(k2*l))*l**4/Z**4*n
    return sp.expand(sp.series(L, e, 0, 3).removeO().subs(e, 1).subs(Z, l/w).doit())
def EL(X):
    a0, a1, a2 = sp.symbols('a0 a1 a2'); Y = X.subs(sp.diff(w, t, 2), a2).subs(sp.diff(w, t), a1).subs(w, a0); b = lambda v: v.subs({a0: w, a1: sp.diff(w, t), a2: sp.diff(w, t, 2)}, simultaneous=True)
    return sp.simplify(b(sp.diff(Y, a0)) - sp.diff(b(sp.diff(Y, a1)), t) + sp.diff(b(sp.diff(Y, a2)), t, 2))
ok("wall position omega, both regions: L = (3/2kappa^2)(l2 - l1)(d omega/dt)^2", EL(sp.expand(L_region(-1, l2) + L_region(1, l1)) - Q(3, 2)*(l2 - l1)/k2*sp.diff(w, t)**2) == 0)
ok("so Mannheim's S is healthy <=> l1 < l2 <=> the wall's energy is positive", sp.simplify((l2 - l1) - sig*k2*l1*l2/3) == 0)
print("     Total: L = sqrt(g)/(4kappa^2) [ l2 R - (l2 - l1)(omega^2 R + 6 (d omega)^2) ] + Weyl term + quartic, omega = phi = e^(-D/l2)")
print("            = Einstein (from the edge) + Mannheim's -(1/2)(dS)^2 - S^2 R/12 (from the wall). Einstein coefficient l2 - (l2 - l1)phi^2 > 0 always.")
print("[C] Same thing from the full 5D equations (tensor modes), measured at the edge")
mp.dps = 40
def Gam(p, L1, L2, D):                                             # Gamma = -h'(0)/h(0); h = z^2 (a K2 + b I2)(pz) before the wall, K2 after
    ph = mexp(-D/L2); zw = L2/ph; dK = lambda z: -p*z**2*BK(1, p*z); dI = lambda z: p*z**2*BI(1, p*z)
    r = -(p/ph)*BK(1, p*L1/ph)/BK(2, p*L1/ph)                      # dh/dy / h just after the wall; h and h' continuous
    cK, cI = zw**2*BK(2, p*zw), zw**2*BI(2, p*zw); dy = zw/L2
    b = -(dK(zw)*dy - r*cK)/(dI(zw)*dy - r*cI)
    return -(dK(L2) + b*dI(L2))/(L2**2*(BK(2, p*L2) + b*BI(2, p*L2)))
L1, L2 = mpf('0.6'), mpf(1)
for D in (mpf(1), mpf(3)):
    ph = mexp(-D/L2); p = mpf('1e-9'); F = (L2 - (L2 - L1)*ph**2)/2
    ok("D = %s: Gamma/p^2 -> [l2 - (l2 - l1)phi^2]/2 (error %s)" % (D, mp.nstr(abs(Gam(p, L1, L2, D)/p**2/F - 1), 2)), abs(Gam(p, L1, L2, D)/p**2/F - 1) < 1e-12)
def c4(D): p = mpf('1e-7'); return (Gam(p, L1, L2, D)/p**2 - (L2 - (L2 - L1)*mexp(-2*D/L2))/2)/p**2
sl = (c4(mpf(9)) - c4(mpf(8))); ok("next term p^4 (conformal gravity) grows with D at the rate -(l2^3 - l1^3)/(4 l2) (error %s): the axis between edge and wall supplies it" % mp.nstr(abs(sl/(-(L2**3 - L1**3)/4/L2) - 1), 2), abs(sl/(-(L2**3 - L1**3)/4/L2) - 1) < 1e-3)
ok("no ghost or tachyon: Gamma > 0 for real p from 1e-4 to 1e2; every mode has norm Int e^(2A) h^2 > 0", all(Gam(mpf(10)**(mpf(k)/8), L1, L2, mpf(2)) > 0 for k in range(-32, 17)))
print("[D] Gravity felt at the edge and at the wall (massless S)")
q = sp.symbols('q', positive=True); F = 1 - q*f**2                 # q = 1 - l1/l2, 0 < q < 1
Kin = sp.simplify(Q(3, 2)*(sp.diff(F, f)/F)**2 + 6*q/F); ok("Einstein frame: R - 6q/(1 - q phi^2)^2 (d phi)^2: positive energy", sp.simplify(Kin - 6*q/F**2) == 0)
norm = sp.sqrt(3*q)/F; a0 = sp.simplify(sp.diff(-sp.log(F)/2, f)/norm); aw = sp.simplify(sp.diff(sp.log(f) - sp.log(F)/2, f)/norm)
ok("coupling to S: at the edge alpha^2 = q phi^2/3, at the wall alpha^2 = 1/(3 q phi^2)", sp.simplify(a0**2 - q*f**2/3) == 0 and sp.simplify(aw**2 - 1/(3*q*f**2)) == 0)
ok("agrees with Kanno & Soda 2002 when the axis ends at the wall (q = 1): 3 + 2 omega_BD = 3/phi^2 (edge), 3 phi^2 (wall)",
   all(sp.simplify(c) == 0 for c in ((3 + 2*Q(3, 2)*(1 - f**2)/f**2) - 1/a0.subs(q, 1)**2, (3 - 2*Q(3, 2)*(1 - f**2)) - 1/aw.subs(q, 1)**2)))
g0 = sp.simplify((1 - a0**2)/(1 + a0**2)); gw = sp.simplify((1 - aw**2)/(1 + aw**2))
ok("matter at the edge: Psi/Phi = 1 - (2/3) q phi^2 + ...: normal light bending", sp.simplify(sp.series(g0, f, 0, 4).removeO() - (1 - Q(2, 3)*q*f**2)) == 0)
ok("matter at the wall: 1/2 - Psi/Phi = 3(1 - q phi^2)/(2(1 + 3 q phi^2)) > 0, so below 1/2 (as check12)", sp.simplify(Q(1, 2) - gw - 3*(1 - q*f**2)/(2*(1 + 3*q*f**2))) == 0)
ok("edge matter and wall matter attract: strength 1 + 1/3, light deflection 3/4 of the dynamical mass, for every D", sp.simplify(a0*aw - Q(1, 3)) == 0)
b = 2.5e-5; import math; print("     Cassini (2 sigma, 1 - Psi/Phi < 2.5e-5): (l2 - l1)/l2 e^(-2D/l2) < %.1e; for l1 << l2, D > %.1f l2" % (1.5*b, -0.5*math.log(1.5*b)))
print("ALL PASS")
