"""check6 (WP2 step 1): gravity at an edge that has its own weight and carries matter, on both sides
of a curved mass axis. Exact algebra (Sage). Run with the Sage environment's python.
Bulk: 5D Einstein gravity, Lambda_5 = -6/l^2, coupling kappa^2. Signature here (-,+,+,+,+); DT's (+,-,-,-,-)
flips the sign of g, R and K_ab but not of mixed components K^a_b, R^a_b, nor of any conclusion below.
s = +1 INWARD side kept (warp falls away from the edge, M4+); s = -1 OUTWARD (warp grows, M4-).
K_ab uses the normal pointing out of the kept region. Edge equation: K^a_b - K d^a_b = kappa^2 S^a_b."""
from sage.all import *
def ok(t, c):
    c = bool(c); print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
zero = lambda e: bool(SR(e).expand().simplify_full() == 0)
l, k2, H, Hd, R, s = var('l k2 H Hd R s'); assume(l > 0, k2 > 0)
SS = lambda e: SR(e).expand().subs({s**4: 1, s**3: s, s**2: 1})

print("[1] Edge gravity for ANY edge metric: derivative expansion of the constraint K^2 - K_ab K^ab = 12/l^2 + R")
RR = var('RR')                              # RR = R_ab R^ab
P2 = (RR - 2*R*R/6 + 4*R**2/36)/4; trP = R/6      # Schouten P_ab = (R_ab - R g_ab/6)/2 : P_ab P^ab and trace
t2, t4 = var('t2 t4')
c2 = SS(6*s*t2/l - R).subs(t2=s*l*trP)
ok("order 2: K_ab = s( g_ab/l + l P_ab ), P_ab - P g_ab = G_ab/2: Einstein term with sign s", zero(SS(c2)))
sol = s*l/6*(l**2*P2 - l**2*trP**2)
ok("order 4: trace K4 = s (l^3/24)(R_ab R^ab - R^2/3), i.e. (C^2 - Gauss-Bonnet)/2: the conformal term",
   zero(SS(sol - s*l**3/24*(RR - R**2/3))))
print("     => on both sides the edge has Einstein's term first and the conformal term next; all signs follow s.")

print("[2] Tests on exact curved edges")
e = var('e')
Kex = 4/l*sqrt(1 + e*R*l**2/12)             # de Sitter slicing, exact
ser = Kex.taylor(e, 0, 2)
ok("de Sitter edge: exact K = (4/l) sqrt(1 + R l^2/12) reproduces both orders",
   zero(ser.coefficient(e, 1) - l*R/6) and zero(ser.coefficient(e, 2) - l**3/24*(R**2/4 - R**2/3)))
Kth = sqrt(1/l**2 + e*H**2)                 # expanding edge, any a(t); K_tt from Codazzi (d/dt counts one e^(1/2) with H)
Kt = Kth + e*Hd/Kth                         # Kth + (dKth/dt)/H
a1 = [f.taylor(e, 0, 2) for f in (Kth, Kt)]
Rt, Rth = 3*Hd + 3*H**2, Hd + 3*H**2; Rs = Rt + 3*Rth
ok("expanding edge, any a(t): K = 1/l + l P, component by component",
   zero(a1[0].coefficient(e, 1) - l*(Rth - Rs/6)/2) and zero(a1[1].coefficient(e, 1) - l*(Rt - Rs/6)/2))
ok("expanding edge: trace at fourth order = (l^3/24)(R_ab R^ab - R^2/3)",
   zero(a1[1].coefficient(e, 2) + 3*a1[0].coefficient(e, 2) - l**3/24*(Rt**2 + 3*Rth**2 - Rs**2/3)))

print("[3] The edge's weight and the strength of gravity")
sig, rho = var('sig rho')
# flat edge: K^a_b - K d = -3 s/l d = -kappa^2 sigma d
ok("flat edge needs tension sigma = 3 s/(kappa^2 l): POSITIVE inward, NEGATIVE outward", zero(-3*s/l + k2*(3*s/(k2*l))))
# matter density rho: tt equation -3 s sqrt(H^2 + 1/l^2) = -kappa^2 (sigma + rho)
H2 = SS(((k2*(3*s/(k2*l) + rho)/3)**2 - 1/l**2).expand())
ok("expansion law H^2 = (kappa4^2/3) rho + (kappa^4/9) rho^2, with kappa4^2 = 2 s kappa^2/l: gravity attracts inward, repels outward",
   zero(H2 - (2*s*k2/l)/3*rho - k2**2/9*rho**2))

print("[4] A static mass on the edge: full linearised 5D solution, both sides, l = 1")
tt, x1, x2, x3, z, k, ep, q, X, m = var('tt x1 x2 x3 z k ep q X m'); assume(k > 0, z > 0)
f = function('f')(z); c = cos(k*x3); C = [tt, x1, x2, x3, z]
def lin(e): return SR(e).subs({ep: 0}), SR(e).diff(ep).subs({ep: 0})
def redu(e):
    e = SR(e).subs({diff(f, z, 2): 3*diff(f, z)/z + k**2*f}); return e.expand().simplify_full()
def metric(a0, a1): return [(-1 + ep*a0*f*c)/z**2, (1 + ep*a1*f*c)/z**2, (1 + ep*a1*f*c)/z**2, 1/z**2, 1/z**2]
def gam(g):
    G = [[[0]*5 for _ in range(5)] for _ in range(5)]
    for i in range(5):
        for j in range(5):
            if i != j:
                G[i][i][j] = G[i][j][i] = diff(g[i], C[j])/(2*g[i]); G[i][j][j] = -diff(g[j], C[i])/(2*g[i])
        G[i][i][i] = diff(g[i], C[i])/(2*g[i])
    return G
def trunc(e):
    a, b = lin(e); return a + ep*b
def ric(g):
    G = [[[trunc(G_) if G_ != 0 else 0 for G_ in r] for r in M] for M in gam(g)]; out = {}
    for a in range(5):
        for b in range(a, 5):
            v = sum(diff(G[n][a][b], C[n]) - diff(G[n][a][n], C[b]) + sum(G[n][n][p]*G[p][a][b] - G[n][b][p]*G[p][a][n] for p in range(5)) for n in range(5))
            out[a, b] = v
    return out, G
def einstein_ok(g):
    r, G = ric(g); res = []
    for (a, b), v in r.items():
        w = lin(v + (4*g[a] if a == b else 0)); res += [redu(w[0]), redu(w[1])]
    return all(bool(y == 0) for y in res), G
g = metric(2*q, q); good, G = einstein_ok(g)
ok("bulk field equations hold with h_00 : h_11 : h_22 : h_33 = 2 : 1 : 1 : 0 and f'' = 3f'/z + k^2 f", good)
ok("control: the ratio 1 : 1 : 1 : 0 fails", not einstein_ok(metric(q, q))[0])
F, Fp = var('F Fp'); xi = ep*X*c
def edge(sv):
    n = [sv*diff(xi, C[a]) for a in range(4)] + [-sv]            # outward covector times 1/z, z = 1 + xi
    E = [[1 if M == a else 0 for M in range(4)] + [diff(xi, C[a])] for a in range(4)]
    K = {}
    for a in range(4):
        for b in range(a, 4):
            v = sum(-n[M]*((diff(xi, C[a], C[b]) if M == 4 else 0) + sum(G[M][i][j]*E[a][i]*E[b][j] for i in range(5) for j in range(5) if G[M][i][j] != 0)) for M in range(5))/z
            K[a, b] = v
    at = lambda e: (lambda w: (w[0].subs(z=1), (w[1] + X*c*diff(w[0], z)).subs(z=1)))(lin(e))
    gam4 = [g[a] for a in range(4)]
    mix = {}
    for a in range(4):
        w = at(K[a, a]/gam4[a]); mix[a] = [SR(y).subs({f.subs(z=1): F}).expand() for y in w]
    off = [at(K[a, b])[1] for a in range(4) for b in range(a + 1, 4)]
    return mix, off, [at(y) for y in gam4]
def clean(e):
    e = SR(e); D1 = diff(f, z).subs(z=1)
    return e.subs({D1: Fp}).subs({f.subs(z=1): F}).simplify_full()
for sv, name in ((1, 'INWARD'), (-1, 'OUTWARD')):
    mix, off, gm = edge(sv); tr = [sum(mix[a][i] for a in range(4)) for i in (0, 1)]
    sg = 3*sv/k2
    ok("%s: zeroth order fixes sigma = %+d/kappa^2" % (name, 3*sv), all(zero(clean(mix[a][0] - tr[0] + k2*sg)) for a in range(4)))
    eq = [clean((mix[a][1] - tr[1] + (k2*m*c if a == 0 else 0))/c) for a in range(4)]
    so = solve([eq[0] == 0, eq[1] == 0], X, q, solution_dict=True)[0]
    ok("%s: all edge equations hold, including the off-diagonal ones" % name, all(zero(y.subs(so)) for y in eq) and all(zero(clean(y).subs(so)) for y in off))
    Phi = clean(-gm[0][1]/2/c).subs(so); Psi = clean(-gm[1][1]/2/c).subs(so); Gam = -sv*Fp/F
    ok("%s: Phi = -kappa^2 m [ (2/3)/Gamma - s/(3k^2) ]" % name, zero(Phi + k2*m*(QQ(2)/3/Gam - sv/(3*k**2))))
    ok("%s: Psi = -kappa^2 m [ (1/3)/Gamma + s/(3k^2) ]" % name, zero(Psi + k2*m*(QQ(1)/3/Gam + sv/(3*k**2))))
print("     Gamma = tensor kernel of check5. The second term is the bending of the edge: exactly Einstein's k^2, no k^4 term.")
G0 = k**2/2
ok("INWARD, long distance (Gamma = k^2/2): Phi = Psi = -kappa^2 m/k^2, Newton's law with normal light bending",
   zero(QQ(2)/3/G0 - 1/(3*k**2) - 1/k**2) and zero(QQ(1)/3/G0 + 1/(3*k**2) - 1/k**2))
print("     OUTWARD, long distance, far boundary fixed (Gamma -> 4): Phi -> -kappa^2 m/(3k^2), Psi -> +kappa^2 m/(3k^2):")
print("     attraction, but Psi = -Phi, so light is not bent (gamma_PPN = -1, as the November model found).")
print("ALL PASS")
