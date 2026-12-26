"""check16: numbers for check15. Smooth edge + smooth wall (thickness w, wall centre D), l1 = 0.6, l2 = 1.
Scalar ripples: u_zz = (theta_zz/theta - m^2) u, theta = A'/(e^{3A/2} f'), f'^2 = -3A''."""
import numpy as np
from multiprocessing import Pool
from scipy.integrate import solve_ivp, quad
from scipy.special import hankel1e, kve
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
l1, l2 = .6, 1.
def mk(w, D):
    k = 1/l1 - 1/l2; th_ = np.tanh; s2 = lambda x: 1/np.cosh(np.clip(x, -300, 300))**2
    a1 = lambda s: -th_(s/w)/l2 - k*(th_((s - D)/w) + th_((s + D)/w))/2
    c = lambda s: ((s/w, 1/l2), ((s - D)/w, k/2), ((s + D)/w, k/2))
    lc = lambda x: np.logaddexp(x, -x) - np.log(2); a0 = lambda s: -w*(lc(s/w)/l2 + k/2*(lc((s - D)/w) + lc((s + D)/w) - 2*lc(D/w)))
    def t12(s):
        S = [(p*s2(x), th_(x)) for x, p in c(s)]; a2 = -sum(p for p, _ in S)/w; a3 = sum(2*p*q for p, q in S)/w**2; a4 = sum(2*p*(1 - q*q) - 4*p*q*q for p, q in S)/w**3; A_ = a1(s)
        return a2/A_ - 1.5*A_ - .5*a3/a2, a3/A_ - (a2/A_)**2 - 1.5*a2 - .5*(a4/a2 - (a3/a2)**2), A_
    return a0, a1, t12
def slope(M2, w, D, y0=1e-3):                                       # u_y/u at the edge of the solution that decays (M2 < 0) or is outgoing (M2 > 0)
    a0, a1, t12 = mk(w, D); Y = D + 8*w; nu = 1 + l1/w; z = l1*np.exp(-a0(Y)); M = np.sqrt(abs(M2)); x = M*z
    L = (.5/z + M*((hankel1e(nu - 1, x)/hankel1e(nu, x) if M2 > 0 else -kve(nu - 1, x)/kve(nu, x)) - nu/x))*np.exp(-a0(Y))
    def rhs(s, r): t1, t2, A_ = t12(s); return -r*r - A_*r + t2 + t1*t1 + A_*t1 - M2*np.exp(-2*a0(s))
    s = solve_ivp(rhs, [Y, y0], [complex(L)], method='DOP853', rtol=1e-9, atol=1e-11); assert s.success; return s.y[0, -1]
def resp(ms, w, D, y0=1e-3):                                       # |Im u/u'| at the edge, outgoing waves, all masses at once (linear equation)
    a0, a1, t12 = mk(w, D); Y = D + 6*w; nu = 1 + l1/w; z = l1*np.exp(-a0(Y)); x = ms*z; n = len(ms)
    L = (.5/z + ms*(hankel1e(nu - 1, x)/hankel1e(nu, x) - nu/x))*np.exp(-a0(Y))
    def rhs(s, q): t1, t2, A_ = t12(s); u, v = q[:n], q[n:]; return np.concatenate([v, -A_*v + (t2 + t1*t1 + A_*t1 - ms**2*np.exp(-2*a0(s)))*u])
    s = solve_ivp(rhs, [Y, y0], np.concatenate([np.ones(n, complex), L]), method='DOP853', rtol=1e-8, atol=1e-10); assert s.success
    return np.abs((s.y[:n, -1]/s.y[n:, -1]).imag)
def peak(job):
    w, D = job; ms = np.geomspace(.01, 2., 160); r = resp(ms, w, D); out = []
    for j in range(1, len(ms) - 1):
        if r[j] > r[j-1] and r[j] > r[j+1]:
            z = np.linspace(ms[j-1], ms[j+1], 81); v = resp(z, w, D); k = int(np.argmax(v)); h = np.where(v > v[k]/2)[0]; out.append((z[k], v[k], z[h[-1]] - z[h[0]]))
    return w, D, np.exp(mk(w, D)[0](D)), out, r[0], r[-1]
if __name__ == '__main__':
    print("[1] Growing modes")
    for w, D in ((.5, 2.), (.3, 2.)):
        a0 = mk(w, D)[0]; I0 = quad(lambda s: np.exp(2*a0(s)), 0, 30, limit=300)[0]; A20 = -(1/l2 + (1/l1 - 1/l2)/np.cosh(D/w)**2)/w
        v = [slope(-q, w, D).real for q in (1e-6, .01, .1, 1., 10.)]
        ok("w = %.1f: slope at m^2 = 0 is 2A''(0) Int e^{2A} = %.3f (numerical %.3f), falling for m^2 < 0: %s" % (w, 2*A20*I0, v[0], ", ".join("%.2f" % q for q in v[1:])), abs(v[0]/(2*A20*I0) - 1) < 2e-2 and all(np.diff(v) < 0))
    print("[2] What Mannheim's S becomes when the wall is thick: a resonance with a mass")
    with Pool(6) as P:
        for w, D, a, o, lo, hi in P.map(peak, [(.5, 1.5), (.5, 2.), (.5, 2.5), (.3, 1.5), (.3, 2.), (.2, 1.5)]):
            print("     w = %.1f, D = %.1f, D/w = %.1f, wall scale factor %.3f: peaks at m = %s; background %.1e (m = 0.01) to %.1e (m = 2)" % (w, D, D/w, a, ", ".join("%.4f (height %.1e, width < %.1e)" % q for q in o) or "none", lo, hi))
    print("DONE")
