"""The graded arrivals, read off a wave computation on a straight slit.

A straight slit is the simplest crack with cone points, and the admissible
geodesics from a source to a receiver on the other side of it round one tip,
the other, or both in turn.  The field is computed to machine accuracy over a
band of wavenumbers and the model

    u(k) = sum_j c_j k^{-p_j} e^{i k t_j}

is fitted to it, the times t_j being the geodesic lengths.  Geometrical optics
predicts p_j = (1+m_j)/2: one half from the point source in the plane and one
half for each diffraction, the latter being the grading the paper's data
assumes can be read.
"""
import numpy as np
from wave_slit_soft import Slit
from fit_orders import fit

A = np.array([-1.0, 0.0])
B = np.array([1.0, 0.0])
SRC = np.array([-0.2, -1.0])
REC = np.array([0.5, 0.9])
KMAX, DK = 200.0, 0.25
ks = np.arange(1, int(KMAX/DK)+1)*DK

d = lambda p, q: float(np.linalg.norm(np.asarray(p)-np.asarray(q)))
L = d(A, B)
G = [("direct (blocked)", 0, d(SRC, REC)),
     ("tip B",            1, d(SRC, B)+d(B, REC)),
     ("tip A",            1, d(SRC, A)+d(A, REC)),
     ("A then B",         2, d(SRC, A)+L+d(B, REC)),
     ("B then A",         2, d(SRC, B)+L+d(A, REC)),
     ("B, A, B",          3, d(SRC, B)+2*L+d(B, REC)),
     ("A, B, A",          3, d(SRC, A)+2*L+d(A, REC))]
print("the admissible geodesics")
for nmm, m, t in sorted(G, key=lambda g: g[2]):
    print("   %-18s m=%d  t=%.4f" % (nmm, m, t))

print("\nsolving")
u = np.empty(len(ks), complex)
for i, k in enumerate(ks):
    n = max(48, int(np.ceil(2.2*k)))
    u[i] = Slit(A, B, n=n).field(k, SRC, [REC])[0]
    if i % 200 == 0:
        print("   k=%.2f (n=%d)" % (k, n), flush=True)
np.savez("data/wave_slit2.npz", ks=ks, u=u)

# a convergence check at the top of the band
for n in (420, 520):
    print("   check at k=%g with n=%d: %+.10e%+.10ej"
          % (ks[-1], n, *np.array([Slit(A, B, n=n).field(ks[-1], SRC, [REC])[0]])
             .view(float)))

for lo, hi in ((8.0, 60.0), (8.0, 200.0), (40.0, 200.0)):
    sel = (ks >= lo) & (ks <= hi)
    ts = np.array([g[2] for g in G])
    r = fit(ks[sel], u[sel], ts)
    print("\nband k in [%g, %g]:  relative residual %.2e" % (lo, hi, r["rel"]))
    print("   %-18s %3s %9s %9s %9s %9s" % ("arrival", "m", "t", "t fitted",
                                            "order", "predicted"))
    for i, (nmm, m, t) in enumerate(G):
        print("   %-18s %3d %9.4f %9.4f %9.3f %9.3f   (+/- %.3f)"
              % (nmm, m, t, r["t"][i], r["p"][i], (1.0+m)/2.0, r["err"][i]))
