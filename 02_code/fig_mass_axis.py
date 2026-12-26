"""Figure 1 of the manuscript: the curved mass axis. Upper panel: ln of the scale, A(y). Lower panel: pressure along the axis,
kappa^2 P/6 = A'^2. Same smooth profile as check14 and check16 (l2 = 1, l1 = 0.6, wall at D = 2.5, thickness w = 0.2).
Run: python fig_mass_axis.py [outdir]"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#2a78d6", "#eb6834"      # default categorical slots 1, 2, as in the DT-YM figure
INK, MUTED = "#222222", "#777777"
l1, l2, D, w, Y = 0.6, 1.0, 2.5, 0.2, 4.2
lc = lambda z: np.logaddexp(z, -z) - np.log(2)
A = lambda z: -w*lc(z/w)/l2 - (1/l1 - 1/l2)*w*(lc((z - D)/w) + lc((z + D)/w) - 2*lc(D/w))/2
Ap = lambda z: -np.tanh(z/w)/l2 - (1/l1 - 1/l2)*(np.tanh((z - D)/w) + np.tanh((z + D)/w))/2
y = np.linspace(0, Y, 1601); P = Ap(y)**2
assert abs(P[0]) < 1e-12 and np.all(np.diff(P) > -1e-12)                       # zero at the edge, never falls
assert np.max(np.abs(np.gradient(A(y), y)[1:-1] - Ap(y)[1:-1])) < 1e-3        # A' is the slope of A
assert abs(P[-1] - 1/l1**2) < 1e-3

plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm", "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.2, 4.7), sharex=True, gridspec_kw={"height_ratios": [1.45, 1]})
for a in (a1, a2):
    a.axvline(0, color=BLUE, lw=4, clip_on=False, zorder=5); a.axvline(D, color=ORANGE, lw=2, ls="--")
    for s in ("top", "right"): a.spines[s].set_visible(False)
a1.plot([0, Y], [0, 0], color=MUTED, lw=1.2, ls=":")
a1.plot(y, A(y), color=INK, lw=2); a2.plot(y, P, color=INK, lw=2)

a1.text(0.1, 1.62, "EDGE: zero density", fontsize=8.5, color=INK, weight="bold", va="top")
a1.text(0.1, 1.2, "Einstein's gravity,\nordinary matter", fontsize=8.5, color=INK, va="top")
a1.text(D + .08, 1.62, "WALL: pressure rises again", fontsize=8.5, color=INK, weight="bold", va="top")
a1.text(D + .08, 1.2, "Mannheim's scalar $S$\n(position of the wall)", fontsize=8.5, color=INK, va="top")
a1.text(D/2 + .05, -2.75, "between them: Weyl's term $C^2$", fontsize=8.5, color=INK, ha="center")
a1.annotate("", xy=(0.04, -3.05), xytext=(D - .03, -3.05), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1))
a1.text(D/2 + .05, -3.65, "$D$", fontsize=9, color=INK, ha="center")
a1.text(Y, -.12, "flat axis (no pressure)", fontsize=7.5, color=MUTED, ha="right", va="top")
a1.text(0.75, -1.55, "slope $-1/\\ell_2$", fontsize=8.5, color=INK, ha="right"); a1.text(3.2, -4.6, "slope $-1/\\ell_1$", fontsize=8.5, color=INK, ha="right")
a1.set_ylim(-5.4, 1.7); a1.set_yticks([0, -2, -4]); a1.set_ylabel("log of the scale, $A(y)$")
a2.text(.55, 1.12, "first rise, from zero", fontsize=8.5, color=INK, va="bottom"); a2.text(D + .3, 1.75, "second rise", fontsize=8.5, color=INK, va="top")
a2.set_ylim(0, 3.1); a2.set_yticks([0, 1/l2**2, 1/l1**2]); a2.set_yticklabels(["0", "$1/\\ell_2^2$", "$1/\\ell_1^2$"])
a2.set_ylabel("pressure, $\\kappa^2P/6$"); a2.set_xlabel("distance along the mass axis, $y/\\ell_2$ (mass density increases to the right)")
a2.set_xlim(0, Y); a2.set_xticks([0, 1, 2, 3, 4])
fig.tight_layout()
out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
for e in ("pdf", "png"): fig.savefig(os.path.join(out, "mass_axis." + e), dpi=170)
print("ok: P(0) = 0, pressure never falls, slope checked")
