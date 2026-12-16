"""Experiment 3.  The diffraction arrival spectrum is not hull-blind, and it
determines the hidden vertices with a well-conditioned Jacobian.

For a source/receiver pair (x_i, x_j) every tip and junction V of the crack
acts as a secondary source and contributes an arrival at

    t_V(x_i, x_j) = d_A(x_i, V) + d_A(V, x_j),

of amplitude order k^{-m/2}, where m is the total number of diffracting
vertices on the two legs, V included.  The spectrum of the two cracks differs,
and the Jacobian of the hidden-vertex arrival times with respect to the hidden
vertices has full rank, whereas the first-arrival Jacobian vanishes
identically."""
import numpy as np
from diffraction import CRACK_A, CRACK_B, best_paths, legs, boundary_points

pts = boundary_points()
n = len(pts)


def spectrum(cr):
    d, p = legs(cr, pts)
    rows = []
    for i in range(n):
        for j in range(i+1, n):
            for k in range(len(cr["verts"])):
                if np.isfinite(d[i, k]) and np.isfinite(d[j, k]):
                    rows.append((i, j, k, d[i, k]+d[j, k], p[i, k]+p[j, k]+1))
    return rows


rowsA, rowsB = spectrum(CRACK_A), spectrum(CRACK_B)
print("spectrum size:  A", len(rowsA), "  B", len(rowsB))

for (i, j) in [(2, 3), (8, 17)]:
    print(f"\nx_{i} = {tuple(np.round(pts[i], 3))}   x_{j} = {tuple(np.round(pts[j], 3))}")
    for nm, rows, cr in (("A", rowsA, CRACK_A), ("B", rowsB, CRACK_B)):
        sel = sorted((t, m, cr["verts"][k]) for (a, b, k, t, m) in rows
                     if (a, b) == (i, j))
        print(f"  crack {nm}: " + ", ".join(
            f"t={t:.4f} at V={tuple(np.round(v, 2))} order k^(-{m}/2)"
            for t, m, v in sel))


# -- local identifiability of the hidden vertices ---------------------------
BASE = np.array([1.9, 1.8, 4.2, 2.0])       # E, F


def crack_of(theta):
    return dict(verts=[(0.8, 0.8), (5.2, 0.8), (5.2, 4.2), (1.6, 4.2),
                       (theta[0], theta[1]), (theta[2], theta[3])],
                segs=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])


def hidden_arrivals(theta):
    d, _ = legs(crack_of(theta), pts)
    return np.array([d[i, k] + d[j, k]
                     for i in range(n) for j in range(i+1, n) for k in (4, 5)])


def first_arrivals(theta):
    cr = crack_of(theta)
    return np.array([best_paths(pts[i], cr, tgt=tuple(pts[j]))[1][0]
                     for i in range(n) for j in range(i+1, n)])


def jacobian(fun, h=1e-4):
    f0 = fun(BASE)
    J = np.zeros((f0.size, 4))
    for a in range(4):
        tp = BASE.copy(); tp[a] += h
        tm = BASE.copy(); tm[a] -= h
        J[:, a] = (fun(tp) - fun(tm)) / (2*h)
    return J


J = jacobian(hidden_arrivals)
sv = np.linalg.svd(J, compute_uv=False)
print("\nJacobian of the hidden-vertex arrival times wrt (E_x, E_y, F_x, F_y):")
print("  shape", J.shape, "  singular values", np.round(sv, 4),
      "  rank", int(np.sum(sv > 1e-6*sv[0])),
      "  cond %.3f" % (sv[0]/sv[-1]))

J2 = jacobian(first_arrivals)
print("Jacobian of the first-arrival boundary data: max |entry| =",
      np.max(np.abs(J2)))
