"""check19: the smooth edge of Davidson & Mannheim (hep-th/0009064; Mannheim, 0807.3685, Eqs. 61-62) is the first pressure
rise of check14-15. sympy, exact. Their f = our A, their kappa_5^2 = k, T55 = phi'^2/2 - V = our pressure P."""
import sympy as sp
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
t, a, b, k = sp.symbols('t a beta k', positive=True)                 # t = tanh(beta w/2), t = 0 at the edge; phi = a arctan(t)
d = lambda q: sp.diff(q, t)*b*(1 - t**2)/2                          # d/dw
T = 2*t/(1 + t**2); ph1 = d(a*sp.atan(t)); A1 = -(k*a**2*b/12)*T    # tanh(beta w) = T; A = -(k a^2/12) ln cosh(beta w), A' = -(k a^2 beta/12) T
ok("phi'^2 = -3A''/k: it solves check15's background equation", sp.simplify(ph1**2 + 3*d(A1)/k) == 0)
P = 6*A1**2/k; V = ph1**2/2 - P; sin2 = T**2                         # sin(2 arctan t) = 2t/(1 + t^2)
ok("its potential is their sine-Gordon form: V = a^2 b^2/8 - (a^2 b^2/8)(1 + k a^2/3) sin^2(2 phi/a)", sp.simplify(V - a**2*b**2/8 + (a**2*b**2/8)*(1 + k*a**2/3)*sin2) == 0)
ok("at the edge: phi = 0, A' = 0, P = 0; P = (k a^4 b^2/24) tanh^2(beta w) = (k a^4 b^2/24) sin^2(2 phi/a) rises steadily", P.subs(t, 0) == 0 and sp.simplify(sp.expand_trig(sp.sin(2*sp.atan(t))) - T) == 0 and A1.subs(t, 0) == 0 and sp.simplify(P - k*a**4*b**2/24*T**2) == 0 and sp.simplify(sp.diff(T, t) - 2*(1 - t**2)/(1 + t**2)**2) == 0)
print("     So with phi read as mass density, Mannheim's own smooth brane is DT's edge, and V(phi) gives an explicit equation of state P(phi).")
print("ALL PASS")
