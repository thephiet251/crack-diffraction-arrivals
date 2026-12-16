"""Read the two time-domain traces and compare the grazing arrival.

The point is a presence-or-absence statement, so what is measured is the
envelope of the trace in a narrow window around each geodesic time, relative
to the strongest singly diffracted arrival in the same run.
"""
import numpy as np
from scipy.signal import hilbert

A = np.array([-1.0, 0.0])
B = np.array([1.0, 0.0])
SRC = np.array([-0.2, -1.0])
REC = np.array([0.5, 0.9])
d = lambda p, q: float(np.linalg.norm(p-q))
L = d(A, B)
T = [("tip B", 1, d(SRC, B)+d(B, REC)),
     ("tip A", 1, d(SRC, A)+d(A, REC)),
     ("B via A, grazing", 2, d(SRC, A)+L+d(B, REC)),
     ("A via B, grazing", 2, d(SRC, B)+L+d(A, REC))]

print("%-18s %3s %8s %12s %12s %10s"
      % ("arrival", "m", "t", "rigid", "soft", "ratio"))
res = {}
for mode in ("rigid", "soft"):
    z = np.load("fdtd_%s.npz" % mode)
    t, s = z["t"], z["trace"]
    env = np.abs(hilbert(s))
    dt = t[1]-t[0]
    half = int(round(0.11/dt))
    vals = []
    for nm, m, tt in T:
        i0 = int(round(tt/dt))
        vals.append(float(env[max(0, i0-half):i0+half].max()))
    res[mode] = np.array(vals)
    res[mode+"_norm"] = res[mode]/max(vals[0], vals[1])
for i, (nm, m, tt) in enumerate(T):
    r = res["rigid_norm"][i]
    s = res["soft_norm"][i]
    print("%-18s %3d %8.4f %12.3e %12.3e %10.1f"
          % (nm, m, tt, r, s, r/max(s, 1e-300)))
print("\nthe singly diffracted arrivals, absolute envelope peaks")
for mode in ("rigid", "soft"):
    print("   %-6s  tip B %.3e   tip A %.3e"
          % (mode, res[mode][0], res[mode][1]))
print("\nwhat the grading would predict for a double diffraction at the band "
      "centre k = 25: a relative amplitude of order k^{-1/2} = %.3f" % 25**-0.5)
