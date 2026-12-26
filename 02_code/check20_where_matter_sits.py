"""check20: can the fluid label x4 = gamma/a0 of GR-SM be a distance along the CURVED axis? No: matter must sit where its field
modes sit, at the edge. Input from GR-SM (section on the equivalence principle): a0/gamma = 1e4 per metre for ordinary solids."""
import math
def ok(t, c): print("  [%s] %s" % ("PASS" if c else "FAIL", t), flush=True); assert c, t
l = 14e-6; x4 = 1/1e4                                             # laboratory limit on l (check7); solid's label, m
print("[1] Label of an ordinary solid: x4 = gamma/a0 = %.0f micrometres; laboratory limit on l = %.0f micrometres" % (x4*1e6, l*1e6))
f = math.exp(-x4/l); print("     If the label were the position, a solid's rest energy would be scaled by e^A = %.1e relative to a dilute gas" % f)
ok("the label cannot be the position on the curved axis: the shift would be of order one", 1 - f > .99)
print("[2] Smallest curvature length for which the label could be the position: smooth edge, A = -(w/l) ln cosh(y/w), y << w: A = -y^2/(2 w l)")
for s in (1e-6, 1e-9): print("     rest energies equal to %.0e: sqrt(w l) > %.2g m" % (s, x4/math.sqrt(2*s)))
ok("sqrt(w l) would have to exceed 7 cm even at 1e-6, against l < 14 micrometres", x4/math.sqrt(2e-6) > .07)
print("[3] Field modes at the edge: fermion profile scale 1/M, M = 0.89 TeV")
hbarc = 1.973269804e-7*1e-9*1e0                                   # 197.3269804 MeV fm = 1.973269804e-7 eV m = ... in GeV m
b = hbarc/890.; ok("1/M = %.1e m, far smaller than l = 14 micrometres (ratio %.0e): the shift of the rest energy is negligible" % (b, b/l), b/l < 1e-10)
print("     So on a curved axis the position of matter is that of its field modes (GR-SM: 'there x4 is an argument, not a label'); the density of a")
print("     fluid stays a label. On GR-SM's flat axis the two could not be told apart, because no position on it is special.")
print("ALL PASS")
