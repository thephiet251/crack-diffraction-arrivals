"""The same test at a junction, which is what the reconstruction uses.

A two-segment crack has a junction between its two tips.  The source and the
receiver are placed in the sector of angle greater than pi on the outside of
the wedge, on opposite sides of it, so that the straight path is blocked and
the first arrival is the one diffracting once at the junction; the later ones
diffract twice, at the two tips or at a tip and the junction.
"""
import numpy as np
from wave_panels import Screen
import read_arrivals as ar
from itertools import product

z = np.load("data/wedge_cfg.npz")
V = [tuple(p) for p in z["V"]]
SRC, REC = z["src"], z["rec"]
KMAX, DK, NPAN = 90.0, 0.25, 1400
ks = np.arange(1, int(KMAX/DK)+1)*DK


def seg_cross(p1, p2, p3, p4, eps=1e-9):
    o = lambda a, b, c: (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    d = (o(p3, p4, p1), o(p3, p4, p2), o(p1, p2, p3), o(p1, p2, p4))
    if min(abs(x) for x in d) < eps:
        return False
    return (d[0] > 0) != (d[1] > 0) and (d[2] > 0) != (d[3] > 0)


def freep(p, q):
    return not any(seg_cross(p, q, V[i], V[i+1]) for i in range(len(V)-1))


d = lambda a, b: float(np.linalg.norm(np.asarray(a)-np.asarray(b)))
G = {}
if freep(SRC, REC):
    G["direct"] = (0, d(SRC, REC))
for i in range(3):
    if freep(SRC, V[i]) and freep(V[i], REC):
        G["via V%d" % (i+1)] = (1, d(SRC, V[i])+d(V[i], REC))
for i, j in product(range(3), repeat=2):
    if i != j and freep(SRC, V[i]) and freep(V[j], REC) and \
       (abs(i-j) == 1 or freep(V[i], V[j])):
        G["via V%d,V%d" % (i+1, j+1)] = (2, d(SRC, V[i])+d(V[i], V[j])
                                         + d(V[j], REC))
print("crack %s" % ", ".join("(%.4f,%.4f)" % p for p in V))
print("source (%.4f,%.4f)  receiver (%.4f,%.4f)" % (*SRC, *REC))
for nmm, (m, t) in sorted(G.items(), key=lambda kv: kv[1][1]):
    print("   %-14s m=%d  t=%.4f" % (nmm, m, t))

scr = Screen(V, npanel=NPAN)
print("\npanels %d, largest %.4f, %.1f points per wavelength at k=%g"
      % (scr.N, scr.h.max(), 2*np.pi/KMAX/scr.h.max(), KMAX))
u = np.array([scr.field(k, SRC, [REC])[0] for k in ks])
np.savez("data/wave_wedge.npz", ks=ks, u=u)

taus = np.linspace(0.0, 8.0, 4001)
U = ar.trace(ks, u, taus)
print("\npeaks of the transformed field")
for t, a in ar.peaks(taus, U, tmin=1.0, rel=0.02):
    lab = min(G.items(), key=lambda kv: abs(kv[1][1]-t))
    print("   t=%.4f  height %.3e   nearest: %-14s (t=%.4f, m=%d)"
          % (t, a, lab[0], lab[1][1], lab[1][0]))

from fit_orders import fit
order = sorted(G.items(), key=lambda kv: kv[1][1])
ts = np.array([t for _, (m, t) in order])
for lo, hi in ((8.0, 45.0), (8.0, 80.0)):
    sel = (ks >= lo) & (ks <= hi)
    r = fit(ks[sel], u[sel], ts)
    print("\nband k in [%g, %g]: relative residual %.2e" % (lo, hi, r["rel"]))
    print("   %-14s %3s %9s %9s %9s %9s" % ("geodesic", "m", "t", "t fitted",
                                            "order", "predicted"))
    for i, (nmm, (m, t)) in enumerate(order):
        print("   %-14s %3d %9.4f %9.4f %9.3f %9.3f   (+/- %.3f)"
              % (nmm, m, t, r["t"][i], r["p"][i], (1.0+m)/2.0, r["err"][i]))
