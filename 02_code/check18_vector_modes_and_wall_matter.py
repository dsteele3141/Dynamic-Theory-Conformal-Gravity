"""check18: (a) vector ripples of the smooth axis; (b) long-distance gravity of matter anywhere on the axis. sympy, exact.
Background of check15: e^{2A} eta + dy^2, scalar f, f'^2 = -3A'', V = f'^2/2 - 6A'^2, kappa = 1."""
import sympy as sp
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
y, t, x, z, th, ph, r, e, m, M = sp.symbols('y t x z theta phi r epsilon m M', positive=True); A = sp.Function('A')(y)
def ricci(g, X, lin=False):
    n = len(X); gi = g.inv().applyfunc(sp.simplify); G = [[[sum(gi[i, s]*(sp.diff(g[s, j], X[k]) + sp.diff(g[s, k], X[j]) - sp.diff(g[j, k], X[s])) for s in range(n))/2 for k in range(n)] for j in range(n)] for i in range(n)]
    return lambda p, q: sum(sp.diff(G[s][p][q], X[s]) - sp.diff(G[s][p][s], X[q]) + sum(G[s][s][u]*G[u][p][q] - G[s][q][u]*G[u][p][s] for u in range(n)) for s in range(n))
A1, A2 = sp.diff(A, y), sp.diff(A, y, 2); V = -sp.Rational(3, 2)*A2 - 6*A1**2
print("[a] Vector ripple h_{x5} = v(y) cos(m t) (transverse; the other vector part is a coordinate choice)")
v = sp.Function('v')(y); g = sp.diag(-sp.exp(2*A), *[sp.exp(2*A)]*3, 1); g[1, 4] = g[4, 1] = e*v*sp.cos(m*t)
Rc = ricci(g, [t, x, z, r, y]); L = lambda p, q: sp.simplify(sp.diff(Rc(p, q) - sp.Rational(2, 3)*g[p, q]*V, e).subs(e, 0).doit())
Ex5, Ext = L(1, 4), L(0, 1)
ok("(x5): (m^2/2) e^{-2A} v cos(mt) = 0, so only m = 0 is possible", sp.simplify(Ex5 - m**2*sp.exp(-2*A)*v*sp.cos(m*t)/2) == 0 or sp.simplify(Ex5 + m**2*sp.exp(-2*A)*v*sp.cos(m*t)/2) == 0)
ok("(xt): (e^{2A} v)' = 0 up to a factor, so v = c e^{-2A}", sp.simplify(Ext.subs(v, sp.exp(-2*A)).doit()) == 0 and sp.simplify(Ext) != 0)
print("     The edge carries no shear stress, so the shear part of K_ab, d_(i v_j), vanishes there: v(0) = 0 and c = 0. No vector modes at all.")
print("[b] The long-distance field: e^{2A(y)} x (any Ricci-flat 4D metric) + dy^2, with the scalar unchanged")
F = 1 - 2*M/r; S = sp.diag(*[sp.exp(2*A)*q for q in (-F, 1/F, r**2, r**2*sp.sin(th)**2)], 1); Rs = ricci(S, [t, r, th, ph, y])
res = [sp.simplify(Rs(i, j) - sp.Rational(2, 3)*S[i, j]*V + (3*A2 if i == j == 4 else 0)) for i in range(5) for j in range(i, 5)]
ok("Schwarzschild on every surface solves the full 5D equations exactly, for any pressure profile", all(q == 0 for q in res))
print("     Modes: one massless graviton (norm Int e^{2A}), no massless scalar (check15), no vector. So beyond the range of S and of the")
print("     continuum, the field of matter ANYWHERE on the axis is this one: Newton, Psi = Phi, normal lensing, the same G = kappa^2/(8 pi Int e^{2A} dy)")
print("     at the edge, with the source's 4D energy m e^{A(position)}. The 3/4 ratio of check13 belongs to a sharp wall, where S is massless.")
print("ALL PASS")
