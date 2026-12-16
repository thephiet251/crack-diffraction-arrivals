"""Validation of sectors_exact against hand-computed configurations.

The point of computing these by hand is that the earlier solver,
solver_dijkstra, is the thing under test: it admits a trajectory that slides
up one lip of a crack segment and steps off on the other side at a junction,
which is crossing the crack.  So the new solver must not be checked against
it.

Two configurations, chosen to exercise the two ways a sliding leg can begin.

  L crack     J = (3,3) with segments to P = (3,1) and Q = (1,3).
              Source (5,5).  Sliding begins at a TIP, where the two lips join
              and both sectors at the far end are reached at the same cost.

  Z crack     P = (1,1), J1 = (3,1), J2 = (3,3), Q = (5,3).
              Source (5,1).  Sliding also runs from one JUNCTION to another,
              where the lip has to be inherited across the segment.
"""
import numpy as np
from sectors_exact import prep, arrivals

R5, R2 = np.sqrt(20.0), 2*np.sqrt(2.0)

CASES = [
    dict(name="L crack, source (5,5)",
         verts=[(3.0, 3.0), (3.0, 1.0), (1.0, 3.0)],
         segs=[(0, 1), (0, 2)],
         names=["J", "P", "Q"],
         src=(5.0, 5.0),
         expect={"J": [(R2, 0), (R5+2, 1)],      # near sector direct; far one
                 "P": [(R5, 0)],                 # rounds nothing
                 "Q": [(R5, 0)]}),
    dict(name="Z crack, source (5,1)",
         verts=[(1.0, 1.0), (3.0, 1.0), (3.0, 3.0), (5.0, 3.0)],
         segs=[(0, 1), (1, 2), (2, 3)],
         names=["P", "J1", "J2", "Q"],
         src=(5.0, 1.0),
         expect={"P":  [(4.0, 0)],
                 "Q":  [(2.0, 0)],
                 "J1": [(2.0, 0), (6.0, 1)],
                 "J2": [(R2, 0), (4.0, 1)]}),
]


def run(case, tol=1e-9):
    cr = dict(verts=case["verts"], segs=case["segs"])
    pr = prep(cr)
    A = arrivals(np.array(case["src"]), cr, pr)
    got = {}
    for (v, s), (d, m) in A.items():
        got.setdefault(case["names"][v], []).append((d, m))
    ok = True
    print(case["name"])
    for nm in case["names"]:
        g = sorted(got.get(nm, []))
        e = sorted(case["expect"][nm])
        same = (len(g) == len(e) and
                all(abs(a[0]-b[0]) < tol and a[1] == b[1] for a, b in zip(g, e)))
        ok &= same
        print("   %-3s computed %s   hand %s   %s"
              % (nm, [(round(d, 6), m) for d, m in g],
                 [(round(d, 6), m) for d, m in e], "ok" if same else "MISMATCH"))
    return ok


if __name__ == "__main__":
    allok = True
    for c in CASES:
        allok &= run(c)
        print()
    print("ALL HAND CHECKS PASS" if allok else "A CHECK FAILED")
