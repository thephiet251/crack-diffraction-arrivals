"""The grading, on two disjoint slits, where a double diffraction is generic.

On a single slit the leg joining the two tips runs along the slit, so the
second tip lies on the shadow boundary of the first diffraction and the double
diffraction is grazing; its amplitude is far below what the grading predicts,
as the single-slit computation shows.  With two slits apart from each other
the chord between a tip of one and a tip of the other is free, and the double
diffraction is the one the grading describes.

The field is computed to machine accuracy over a band and the model

    u(k) = sum_j c_j k^{-p_j} e^{i k t_j}

is fitted, with the times given by the geodesics and c_j, p_j free.
Prediction: p_j = (1+m_j)/2.
"""
import numpy as np
from itertools import product
from wave_slits_soft import Slits
from fit_orders import fit

z = np.load("data/slits_cfg.npz")
segs = [tuple(map(tuple, sg)) for sg in z["segs"]]
SRC, REC = z["src"], z["rec"]
KMAX, DK = 200.0, 0.25
ks = np.arange(1, int(KMAX/DK)+1)*DK

V = [p for sg in segs for p in sg]
owner = [0, 0, 1, 1]


def cross(p1, p2, p3, p4, eps=1e-9):
    o = lambda a, b, c: (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    d = (o(p3, p4, p1), o(p3, p4, p2), o(p1, p2, p3), o(p1, p2, p4))
    if min(abs(x) for x in d) < eps:
        return False
    return (d[0] > 0) != (d[1] > 0) and (d[2] > 0) != (d[3] > 0)


free = lambda p, q: not any(cross(p, q, *sg) for sg in segs)
d = lambda a, b: float(np.linalg.norm(np.asarray(a)-np.asarray(b)))


def legok(i, j):
    return True if owner[i] == owner[j] else free(V[i], V[j])


def kind(ch):
    return "grazing" if any(owner[ch[a]] == owner[ch[a+1]]
                            for a in range(len(ch)-1)) else "chord"


G = []
if free(SRC, REC):
    G.append(("direct", 0, d(SRC, REC), "clear"))
for i in range(4):
    if free(SRC, V[i]) and free(V[i], REC):
        G.append(("T%d" % i, 1, d(SRC, V[i])+d(V[i], REC), "tip"))
for ch in product(range(4), repeat=2):
    if ch[0] == ch[1] or not legok(*ch):
        continue
    if free(SRC, V[ch[0]]) and free(V[ch[1]], REC):
        G.append(("T%d,T%d" % ch, 2, d(SRC, V[ch[0]])+d(V[ch[0]], V[ch[1]])
                  + d(V[ch[1]], REC), kind(ch)))
for ch in product(range(4), repeat=3):
    if len(set(ch)) < 3 or not legok(ch[0], ch[1]) or not legok(ch[1], ch[2]):
        continue
    if free(SRC, V[ch[0]]) and free(V[ch[2]], REC):
        t = d(SRC, V[ch[0]])+d(V[ch[0]], V[ch[1]])+d(V[ch[1]], V[ch[2]]) \
            + d(V[ch[2]], REC)
        G.append(("T%d,T%d,T%d" % ch, 3, t, kind(ch)))
G.sort(key=lambda g: g[2])
print("slits %s" % segs)
print("source (%.4f,%.4f)  receiver (%.4f,%.4f)" % (*SRC, *REC))
print("the admissible geodesics")
for nmm, m, t, kd in G:
    print("   %-12s m=%d  t=%.4f  %s" % (nmm, m, t, kd))

print("\nsolving")
u = np.empty(len(ks), complex)
for i, k in enumerate(ks):
    n = max(40, int(np.ceil(2.0*k)))
    u[i] = Slits(segs, n=n).field(k, SRC, [REC])[0]
    if i % 200 == 0:
        print("   k=%.2f (n=%d)" % (k, n), flush=True)
np.savez("data/wave_slits.npz", ks=ks, u=u)
n1, n2 = 2*int(np.ceil(2.0*KMAX)), int(np.ceil(2.6*KMAX))
print("   check at k=%g: n=%d gives %s, n=%d gives %s"
      % (KMAX, n1//2, Slits(segs, n=n1//2).field(KMAX, SRC, [REC])[0],
         n2, Slits(segs, n=n2).field(KMAX, SRC, [REC])[0]))

# keep the terms that can be separated: drop any whose time is within half a
# resolution of an earlier one
keep = []
for g in G:
    if keep and g[2]-keep[-1][2] < 0.04:
        continue
    keep.append(g)
ts = np.array([g[2] for g in keep])
for lo, hi in ((10.0, 60.0), (40.0, 200.0), (10.0, 200.0)):
    sel = (ks >= lo) & (ks <= hi)
    r = fit(ks[sel], u[sel], ts, p0=[(1.0+g[1])/2.0 for g in keep])
    print("\nband k in [%g, %g]:  relative residual %.2e" % (lo, hi, r["rel"]))
    print("   %-12s %3s %8s %9s %9s %9s %8s"
          % ("geodesic", "m", "t", "t fitted", "order", "predicted", "kind"))
    for i, (nmm, m, t, kd) in enumerate(keep):
        print("   %-12s %3d %8.4f %9.4f %9.3f %9.3f   (+/- %.3f)  %s"
              % (nmm, m, t, r["t"][i], r["p"][i], (1.0+m)/2.0, r["err"][i], kd))
