"""check10 (WP4a): the outward side's far boundary, for a GENERIC 4D metric. l = 1. numpy, truncated Taylor series
(all derivatives exact, float64 rounding only). Metric near the boundary: drho^2/(4 rho^2) + g(x,rho)/rho,
g = g0 + rho g2 + rho^2 (g4 + h4 ln rho). Signature -+++, R > 0 on a sphere."""
import numpy as np, itertools
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
class Jets:
    def __init__(s, n, deg):
        s.n, s.deg = n, deg; s.ix = [e for e in itertools.product(range(deg + 1), repeat=n) if sum(e) <= deg]; s.pos = {e: i for i, e in enumerate(s.ix)}; s.N = len(s.ix)
        t = [(i, j, s.pos[tuple(map(sum, zip(a, b)))]) for i, a in enumerate(s.ix) for j, b in enumerate(s.ix) if sum(a) + sum(b) <= deg]
        s.I, s.J, s.K = map(np.array, zip(*t)); s.D = np.zeros((n, s.N, s.N))
        for i, e in enumerate(s.ix):
            for m in range(n):
                if e[m]: f = list(e); f[m] -= 1; s.D[m, s.pos[tuple(f)], i] = e[m]
        s.M = np.zeros((s.N, s.N, s.N)); s.M[s.K, s.I, s.J] = 1
    def ein(s, spec, a, b):                                       # tensor product of two arrays of series
        l, r = spec.split('->'); p, q = l.split(','); return np.einsum('zXY,%sX,%sY->%sz' % (p, q, r), s.M, a, b, optimize=True)
    def d(s, a): return np.moveaxis(np.einsum('mzX,...X->...mz', s.D, a), -1, -1)       # derivative index appended last
    def inv(s, g):
        g0 = np.linalg.inv(g[..., 0]); h = np.zeros_like(g); h[..., 0] = g0
        for _ in range(s.deg.bit_length() + 1): t = -s.ein('ab,bc->ac', g, h); t[..., 0] += 2*np.eye(len(g)); h = s.ein('ab,bc->ac', h, t)
        return h
    def geom(s, g):
        gi = s.inv(g); dg = s.d(g)                                                       # dg[a,b,c] = d_c g_ab
        low = (np.einsum('abcz->acbz', dg) + dg - np.einsum('bcaz->abcz', dg))/2         # Gamma_{a,bc}
        G = s.ein('ad,dbc->abc', gi, low); dG = s.d(G)
        R = np.einsum('abdcz->abcdz', dG) - dG; GG = s.ein('ace,edb->abcd', G, G)        # R^a_{bcd}
        R = R + GG - np.einsum('abdcz->abcdz', GG); return gi, G, R, np.einsum('abadz->bdz', R)
    def cov(s, T, G):                                             # covariant derivative of an all-lower tensor
        k = T.ndim - 1; L = 'abcdef'[:k]; o = s.d(T)
        for i in range(k): o = o - s.ein('%s,xmy->%sm' % (L[:i] + 'x' + L[i+1:], L.replace(L[i], 'y')), T, G)
        return o
rng = np.random.default_rng(1)
def rand_metric(J, nm, size=0.25):
    g = np.zeros((nm, nm, J.N)); r = rng.normal(size=(nm, nm, J.N))*size; g += (r + r.transpose(1, 0, 2))/2; g[..., 0] = np.diag([-1] + [1]*(nm - 1)) + g[..., 0]*0.4; return g
print("[1] The 5D Einstein equations near the boundary, tested on random 5D metrics")
J5 = Jets(5, 2)
def one(J, e): v = np.zeros(J.N); v[J.pos[e]] = 1; return v
ww = []
for k in range(3):
    r0 = 0.5 + 0.3*k; g = rand_metric(J5, 4); rho = r0*one(J5, (0,)*5) + one(J5, (0, 0, 0, 0, 1)); mul = lambda a, b: np.einsum('zXY,X,...Y->...z', J5.M, a, b)
    ri = one(J5, (0,)*5)/r0
    for _ in range(3): ri = 2*ri - mul(ri, mul(rho, ri))
    G5 = np.zeros((5, 5, J5.N)); G5[:4, :4] = mul(ri, g); G5[4, 4] = mul(ri, ri)/4
    Ric5 = J5.geom(G5)[3][..., 0]; J4s = Jets(4, 2); g4d = np.stack([g[..., J5.pos[e + (0,)]] for e in J4s.ix], -1); Ric = J4s.geom(g4d)[3][..., 0]
    g_, gp, gpp = g[..., 0], g[..., J5.pos[(0, 0, 0, 0, 1)]], 2*g[..., J5.pos[(0, 0, 0, 0, 2)]]; gi = np.linalg.inv(g_); A = gi @ gp
    ab = Ric + 2*gp + np.trace(A)*g_ - r0*(2*gpp - 2*gp @ gi @ gp + np.trace(A)*gp); rr = -np.trace(gi @ gpp)/2 + np.trace(A @ A)/4
    ww += [abs(Ric5[:4, :4] + 4*G5[:4, :4, 0] - ab).max(), abs(Ric5[4, 4] + 4*G5[4, 4, 0] - rr)]
ok("R_ab + 4G_ab = Ric + 2g' + tr(g')g - rho(2g'' - 2g'g^-1g' + tr(g')g'), R_rr likewise (max error %.0e)" % max(ww), max(ww) < 1e-10)
print("[2] Solve order by order from an arbitrary boundary metric; compare with Mannheim's field equation")
J = Jets(4, 4)
def solve(g0):
    gi, G, R, Ric = J.geom(g0); Rs = J.ein('ab,ab->', gi, Ric); P = (Ric - J.ein('ab,->ab', g0, Rs)/6)/2; g2 = -P
    dg2 = J.cov(g2, G); dd = J.cov(dg2, G)                       # dd[a,b,c,d] = D_d D_c g2_ab ; linearised Ricci of g2:
    tr = J.ein('ab,ab->', gi, g2); t1 = np.einsum('cabdz->abdcz', dd)       # [a,b,d,c] = D_d D_b g2_ca
    c = lambda T: np.einsum('dc,abdc->ab', gi[..., 0], T[..., 0])
    s1 = c(t1) + c(np.einsum('abdcz->badcz', t1)); box = c(np.einsum('abcdz->abdcz', dd)); trdd = np.einsum('ef,efba->ab', gi[..., 0], dd[..., 0])
    Ric1 = (s1 - box - trdd)/2; G0, g0i, p2 = g0[..., 0], gi[..., 0], g2[..., 0]; sq = p2 @ g0i @ p2; t2 = np.trace(g0i @ sq)
    h4 = (2*sq + Ric1 - t2*G0/2)/4
    Rl = J.ein('ae,ebcd->abcd', g0, R)
    gP = J.ein('ac,bd->abcd', g0, P); W = Rl - (gP - np.einsum('abdcz->abcdz', gP) + np.einsum('badcz->abcdz', gP) - np.einsum('bacdz->abcdz', gP))
    DDW = J.cov(J.cov(W, G), G)[..., 0]                          # [a,c,b,d,e,f] = D_f D_e W_acbd
    Bach = np.einsum('ce,df,acbdfe->ab', g0i, g0i, DDW) + np.einsum('ce,df,ef,acbd->ab', g0i, g0i, Ric[..., 0], W[..., 0])/2
    W0 = W[..., 0]; W2 = np.einsum('abcd,efgh,ae,bf,cg,dh->', W0, W0, g0i, g0i, g0i, g0i, optimize=True); R0 = Rl[..., 0]; Rm2 = np.einsum('abcd,efgh,ae,bf,cg,dh->', R0, R0, g0i, g0i, g0i, g0i, optimize=True)
    r2 = np.einsum('ab,cd,ac,bd->', Ric[..., 0], Ric[..., 0], g0i, g0i); s0 = Rs[0]
    return h4, Bach, g0i, W2, Rm2 - 4*r2 + s0**2, r2 - s0**2/3, t2, np.trace(g0i @ p2)
tc = []; er = []; e2 = []; e3 = []
for k in range(4):
    h4, B, gi, W2, GB, Q, t2, t1 = solve(rand_metric(J, 4)); c = (h4*B).sum()/(B*B).sum(); tc.append(c); er.append(abs(h4 - c*B).max()/abs(B).max()); e2.append(abs(np.trace(gi @ h4))/abs(h4).max()); e3.append(abs(Q - (W2 - GB)/2)/abs(Q) + abs(t2 - t1**2 - Q/4)/abs(Q))
ok("the log term is trace-free without being told to be (%.0e)" % max(e2), max(e2) < 1e-8)
ok("log term h4 = c x Bach, all 10 components, 4 random metrics with no symmetry (error %.0e); c = %s" % (max(er), ", ".join("%.6f" % c for c in tc)), max(er) < 1e-8 and max(abs(c - 0.125) for c in tc) < 1e-8)
ok("its action density: tr g2^2 - (tr g2)^2 = (Ric^2 - R^2/3)/4 = (C^2 - GB)/8 (%.0e)" % max(e3), max(e3) < 1e-8)
print("     So a smooth far boundary (no log term) <=> Bach = 0 <=> Mannheim's vacuum field equation, for every metric.")
print("[3] The Mannheim-Kazanas solution, with its linear (galactic) term")
def mk(be, ga, kk, spoil=0.):
    r0 = 2.; o = one(J, (0,)*4); x = r0*o + one(J, (0, 1, 0, 0)); inv = o/r0
    m = lambda a, b: np.einsum('zXY,X,Y->z', J.M, a, b)
    for _ in range(4): inv = 2*inv - m(inv, m(x, inv))
    B = (1 - 3*be*ga)*o - be*(2 - 3*be*ga)*inv + ga*x - kk*m(x, x) + spoil*m(inv, inv); Bi = o/B[0]
    for _ in range(4): Bi = 2*Bi - m(Bi, m(B, Bi))
    th = one(J, (0, 0, 1, 0)); s = np.sin(1.)*o + np.cos(1.)*th - np.sin(1.)/2*m(th, th) - np.cos(1.)/6*m(th, m(th, th)) + np.sin(1.)/24*m(m(th, th), m(th, th))
    g = np.zeros((4, 4, J.N)); g[0, 0] = -B; g[1, 1] = Bi; g[2, 2] = m(x, x); g[3, 3] = m(m(x, x), m(s, s)); return g
v = solve(mk(.1, .07, .02)); w = solve(mk(.1, .07, .02, .3))
ok("B(r) = 1 - 3bg - b(2 - 3bg)/r + g r - k r^2: Bach and the log term vanish (%.0e); a spoiled B(r) gives %.2f" % (max(abs(v[0]).max(), abs(v[1]).max()), abs(w[0]).max()), max(abs(v[0]).max(), abs(v[1]).max()) < 1e-10 and abs(w[0]).max() > 1e-3)
print("ALL PASS")
