"""Experiment 1.  Two cracks with the same relative convex hull have very
different diffraction-index fields in the interior.  Saves fields.npy for
make_figure.py."""
import os
import numpy as np
from scipy.spatial import ConvexHull
from diffraction import CRACK_A, CRACK_B, XSTAR, mfield

HERE = os.path.dirname(os.path.abspath(__file__))

hA = ConvexHull(np.array(CRACK_A["verts"]))
hB = ConvexHull(np.array(CRACK_B["verts"]))
print("hull A vertices:", np.array(CRACK_A['verts'])[hA.vertices].tolist())
print("hull B vertices:", np.array(CRACK_B['verts'])[hB.vertices].tolist())
print("hull areas: A = %.10f   B = %.10f" % (hA.volume, hB.volume))

N = 481
g = np.linspace(0.013, 5.987, N)
XX, YY = np.meshgrid(g, g)
LA, MA = mfield(XSTAR, CRACK_A, XX, YY)
LB, MB = mfield(XSTAR, CRACK_B, XX, YY)
np.save(os.path.join(HERE, "data/fields.npy"), np.stack([LA, MA, LB, MB]))

cell = (g[1]-g[0])**2
for nm, M in (("crack A", MA), ("crack B", MB)):
    print(f"{nm}: area m=0 {np.sum(M == 0)*cell:7.3f}   m=1 {np.sum(M == 1)*cell:7.3f}"
          f"   m=2 {np.sum(M == 2)*cell:7.3f}   m=3 {np.sum(M == 3)*cell:7.3f}"
          f"   (|Omega| = {M.size*cell:.2f})")
print("area{m >= 2}:  A =", np.sum(MA >= 2)*cell, "  B =", np.sum(MB >= 2)*cell)
print("max |u_A - u_B| over the interior grid =", np.nanmax(np.abs(LA-LB)))
