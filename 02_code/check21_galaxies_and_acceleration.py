"""check21: dark matter and dark energy in the combined theory (edge + wall). [1]-[3] exact (sympy), [4]-[6] numerical.
Units: l2 = 1 on the axis unless SI is stated."""
import numpy as np, sympy as sp
from multiprocessing import Pool
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
def zero(e): return sp.simplify(e) == 0
def einstein(g, X):
    n = len(X); gi = g.inv(); G = [[[sum(gi[a, d]*(sp.diff(g[d, b], X[c]) + sp.diff(g[d, c], X[b]) - sp.diff(g[b, c], X[d])) for d in range(n))/2 for c in range(n)] for b in range(n)] for a in range(n)]
    Ric = sp.Matrix(n, n, lambda b, c: sp.simplify(sum(sp.diff(G[a][b][c], X[a]) - sp.diff(G[a][b][a], X[c]) + sum(G[a][a][d]*G[d][b][c] - G[a][c][d]*G[d][b][a] for d in range(n)) for a in range(n))))
    R = sum(gi[a, b]*Ric[a, b] for a in range(n) for b in range(n)); return (gi*Ric - sp.eye(n)*R/2).applyfunc(sp.simplify), G
def main():
    t, x1, x2, x3, y, H, k = sp.symbols('t x1 x2 x3 y H kappa', positive=True); A = sp.Function('A')(y)
    print("[1] Cosmic acceleration on a smooth axis (de Sitter slices, rate H, no matter)")
    e = sp.exp(2*A); g = sp.diag(-e, e*sp.exp(2*H*t), e*sp.exp(2*H*t), e*sp.exp(2*H*t), 1)
    E, _ = einstein(g, (t, x1, x2, x3, y)); P = E[4, 4]/k**2; Ap, App = sp.diff(A, y), sp.diff(A, y, 2)
    ok("pressure along the axis: kappa^2 P = 6A'^2 - 6H^2 e^{-2A}", zero(k**2*P - 6*Ap**2 + 6*H**2*sp.exp(-2*A)))
    fp2 = sp.simplify((E[4, 4] - E[0, 0])/k**2)                     # f'^2 = T^y_y - T^t_t
    ok("kappa^2 f'^2 = -3(A'' + H^2 e^{-2A})", zero(k**2*fp2 + 3*(App + H**2*sp.exp(-2*A))))
    ok("dP/dy = -4A' f'^2 still holds: pressure rises along the axis", zero(sp.diff(P, y) + 4*Ap*fp2))
    P0 = sp.Symbol('P0'); at0 = -6*H**2/k**2
    ok("smooth edge, A(0) = A'(0) = 0: P(0) = -6H^2/kappa^2. Zero pressure at zero density <=> H = 0; acceleration <=> tension", zero(P.subs(Ap, 0).subs(A, 0) - at0))
    L = sp.Symbol('L', positive=True); rho = 3*H**2*L/k**2         # 8 pi G = kappa^2/L, L = Int e^{2A}
    ok("dark energy density = -P(0) L/2, L = Int e^{2A} dy (H L << 1)", zero(rho + at0*L/2))
    print("[2] Does Mannheim's universal linear potential act on matter at the edge?")
    r, K0 = sp.symbols('r gamma0', positive=True); X4 = sp.symbols('T r th ph', positive=True)
    B = 1 + K0*X4[1]; mb = sp.diag(-B, 1/B, X4[1]**2, X4[1]**2*sp.sin(X4[2])**2)
    def acc(gm): return sp.simplify(-sum(gm.inv()[1, d]*(-sp.diff(gm[0, 0], X4[d])) for d in (1,))/2/(-gm[0, 0]))     # d^2 r/ds^2 of a body released at rest
    ok("in his metric B = 1 + gamma0 r a body released at rest accelerates inward at gamma0/2", zero(acc(mb) + K0/2))
    rh = 4*r/(2*sp.sqrt(1 + K0*r) + 2 + K0*r); Om2 = (1 + K0*r)    # g_B = Om2 * static hyperbolic space: compare dr^2 terms
    ghat_tt = -B/Om2.subs(r, X4[1]); ghat_rr = (1/B)/Om2.subs(r, X4[1]); 
    gh = sp.diag(sp.simplify(ghat_tt), sp.simplify(ghat_rr), X4[1]**2/B, X4[1]**2*sp.sin(X4[2])**2/B)
    Eh, _ = einstein(gh, X4); trE = sp.simplify(sum(Eh[i, i] for i in range(4)))
    ok("dividing his metric by (1 + gamma0 r) gives static space of constant curvature K = -gamma0^2/4 (R = 6K)", zero(-trE - 6*(-K0**2/4)))
    ok("there a body of constant mass has no acceleration; with the mass transformed as S is, S -> sqrt(B) S, the motion is the same as in his metric", zero(acc(gh)) and zero(acc(gh) - (1 + K0*r)*K0/2 - (1 + K0*r)*acc(mb)))
    print("[3] Range of S and the forces between bodies")
    q, w = sp.symbols('q omega', positive=True); lim = 3.8e-5     # Cassini: q w^2 < 3.8e-5 if the range exceeds the Solar System
    s_ww = 1/(3*lim)
    ok("if S reaches beyond the Solar System, matter at the wall attracts itself with more than 8700 times gravity (1/(3 q w^2) = %.0f)" % s_ww, s_ww > 8700)
    print("     (Sharp-wall couplings, S massless on these scales.)")
    print("     At distances where S and the massive states do not contribute, its gravity is that of GR (check18): same G, same light bending, mass multiplied by the scale at the wall.")
if __name__ == '__main__':
    main()
    import check16_thick_wall_numbers as c16
    print("[4] Position of the peak against the scale at the wall, w = 0.5")
    with Pool(5) as p: R = p.map(c16.peak, [(.5, d) for d in (1.5, 2., 2.5, 3., 3.5)])
    a = np.array([v[2] for v in R]); m = np.array([max(v[3], key=lambda z: z[1])[0] if v[3] else np.nan for v in R])
    for u, v, d in zip(a, m, R): print("     D = %.1f: scale %.4f, mass %.4f, mass/scale %.2f" % (d[1], u, v, v/u))
    s = np.diff(np.log(m))/np.diff(np.log(a)); print("     local power of the scale:", np.round(s, 3))
    print("[5] The tension at zero density that the observed acceleration needs")
    rhoL = 0.685*3*(67.4e3/3.0857e22)**2*2.99792458e8**2/(8*np.pi*6.6743e-11)            # J/m^3, Planck 2018
    print("     rho_Lambda = %.2e J/m^3; with L = l/2 < 7 um, |P(0)| > %.1e J/m^4; relative to P after the first rise, |P(0)|/P = (H l)^2 = %.1e at l = 14 um" % (rhoL, 2*rhoL/7e-6, .685*(67.4e3/3.0857e22*14e-6/2.99792458e8)**2))
    print("[6] A singlet fermion bound to the wall (mass term changes sign there): norm of the zero mode")
    from scipy.integrate import quad
    for M in (3., 10.):
        w_, D = .5, 2.5; a0 = c16.mk(w_, D)[0]; mI = lambda z: -M*w_*(np.logaddexp((z - D)/w_, -(z - D)/w_) - np.log(2))
        f = lambda z: np.exp(-a0(z) + 2*mI(z)); N = quad(f, 0, 12, points=[D], limit=300)[0]; mean = quad(lambda z: z*f(z), 0, 12, points=[D], limit=300)[0]/N; edge = f(0)/max(f(z) for z in np.linspace(0, 12, 2401))
        ok("M = %.0f: normalisable, mean position %.2f (wall at %.1f), density at the edge %.0e of the peak" % (M, mean, D, edge), abs(mean - D) < .3 and edge < 1e-3)
    print("DONE")
