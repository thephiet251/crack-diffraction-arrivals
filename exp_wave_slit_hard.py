"""The same slit, now sound-hard, where the grazing arrivals should survive.

The configuration is the one used for the sound-soft computation, so the two
can be compared term by term.  The geodesics are: round one tip, round the
other, and reach the far tip along the slit and diffract there.  The last is
the kind of arrival the reconstruction lives on; on a soft crack it is absent,
and the question is whether a hard one carries it at the order the grading
predicts.
"""
import numpy as np
from wave_slit_hard import HardSlit
from wave_slit_soft import Slit
from fit_orders import fit
import read_arrivals as ar

A = np.array([-1.0, 0.0])
B = np.array([1.0, 0.0])
SRC = np.array([-0.2, -1.0])
REC = np.array([0.5, 0.9])
KMAX, DK = 200.0, 0.25
ks = np.arange(1, int(KMAX/DK)+1)*DK
d = lambda p, q: float(np.linalg.norm(p-q))
L = d(A, B)
G = [("tip B", 1, d(SRC, B)+d(B, REC)),
     ("tip A", 1, d(SRC, A)+d(A, REC)),
     ("B via A, grazing", 2, d(SRC, A)+L+d(B, REC)),
     ("A via B, grazing", 2, d(SRC, B)+L+d(A, REC))]
print("geodesics")
for nmm, m, t in G:
    print("   %-18s m=%d  t=%.4f" % (nmm, m, t))

u = np.empty(len(ks), complex)
for i, k in enumerate(ks):
    n = max(64, int(np.ceil(2.4*k)))
    u[i] = HardSlit(A, B, n=n).field(k, SRC, [REC])[0]
    if i % 200 == 0:
        print("   k=%.2f (n=%d)" % (k, n), flush=True)
np.savez("data/wave_hard.npz", ks=ks, u=u)
print("   check at k=%g: n=%d %s, n=%d %s"
      % (KMAX, 480, HardSlit(A, B, n=480).field(KMAX, SRC, [REC])[0],
         620, HardSlit(A, B, n=620).field(KMAX, SRC, [REC])[0]))

taus = np.linspace(2.0, 6.2, 4201)
sel = (ks >= 40) & (ks <= 200)
print("\narrival peaks of the transform, hard against soft")
us = np.load("data/wave_slit2.npz")["u"]
for lab, uu in (("hard", u), ("soft", us)):
    U = ar.trace(ks[sel], uu[sel], taus)
    ref = np.abs(U).max()
    row = []
    for nmm, m, t in G:
        w = (taus > t-0.08) & (taus < t+0.08)
        row.append(np.abs(U)[w].max()/ref)
    q = (taus > 5.6) & (taus < 6.2)
    print("   %-5s  " % lab + "  ".join("%-18s %.3e" % (g[0], v)
                                        for g, v in zip(G, row))
          + "   | quiet window %.3e" % (np.abs(U)[q].max()/ref))

ts = np.array([g[2] for g in G])
for lo, hi in ((40.0, 200.0), (80.0, 200.0)):
    s = (ks >= lo) & (ks <= hi)
    r = fit(ks[s], u[s], ts, p0=[(1.0+g[1])/2.0 for g in G], refine_t=False)
    print("\nhard crack, band [%g, %g]: relative residual %.2e" % (lo, hi, r["rel"]))
    for i, (nmm, m, t) in enumerate(G):
        print("   %-18s m=%d  order %7.3f (+/- %.3f)  predicted %.2f"
              % (nmm, m, r["p"][i], r["err"][i], (1.0+m)/2.0))
