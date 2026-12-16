"""Experiment 2.  Every first-arrival boundary observable is hull-blind.

Over all boundary pairs we compare, for the two cracks of
diffraction, the first-arrival length L_ij and its pivot count
m_ij.  Both agree exactly, which is the numerical face of the statement that
the minimizing trajectory between two boundary points is itself determined by
the relative convex hull, so that every functional of it is."""
import numpy as np
from diffraction import CRACK_A, CRACK_B, best_paths, boundary_points

pts = boundary_points()
n = len(pts)


def table(cr):
    L = np.full((n, n), np.nan); M = np.full((n, n), -1)
    for i in range(n):
        for j in range(i+1, n):
            _, (ell, piv), _ = best_paths(pts[i], cr, tgt=pts[j])
            L[i, j] = L[j, i] = ell
            M[i, j] = M[j, i] = piv
    return L, M


LA, MA = table(CRACK_A)
LB, MB = table(CRACK_B)
off = ~np.eye(n, dtype=bool)

print("boundary pairs:", off.sum()//2)
print("max |L_A - L_B| =", np.nanmax(np.abs(LA-LB)[off]))
print("pivot counts m_ij identical:", np.array_equal(MA[off], MB[off]))
print("values of m_ij that occur:", sorted(set(MA[off].tolist())))
print("pairs joined by a straight segment:",
      int(sum(abs(LA[i, j]-np.linalg.norm(pts[i]-pts[j])) < 1e-9
              for i in range(n) for j in range(i+1, n))), "of", off.sum()//2)
