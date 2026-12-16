"""Which pairs of the recovered vertices are joined?

Theorem 4.7 gives the vertex set and attaches every branch to one of them, so
the number of sectors at each vertex, hence its degree, is known.  A crack with
that vertex set and that degree sequence is a disjoint union of c simple paths
covering the vertices, and there are finitely many of them.  Each is a complete
hypothesis about the crack, so each predicts the data, and the ones that do not
reproduce it are discarded.  What is left is the crack.

This is cheaper than it sounds.  A candidate is killed by the first boundary
point at which its predicted arrivals differ from the observed ones, so the
comparison stops after a couple of points for almost every candidate, and the
self-intersecting candidates are discarded before any wave computation.
"""
import numpy as np
from itertools import permutations
from crack_spiral import CRACK_E, NAMES_E
from sectors_exact import prep, chains
from sectors_fast import boundary

z = np.load("data/data_E.npz")
xs, D0, LAB, keys = z["xs"], z["D"], z["Mlab"], z["keys"]
V = np.array(CRACK_E["verts"])
N = len(V)
TRUE = tuple(range(N))
deg = np.zeros(N, int)
for k in keys:
    deg[k[0]] += 1
ends = [v for v in range(N) if deg[v] == 1]
print("degrees from the branch count:",
      ", ".join("%s:%d" % (NAMES_E[v], deg[v]) for v in range(N)))
print("so the crack is a single path with endpoints %s"
      % " and ".join(NAMES_E[v] for v in ends))


def seg_cross(p1, p2, p3, p4, eps=1e-9):
    o = lambda a, b, c: (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    d = (o(p3, p4, p1), o(p3, p4, p2), o(p1, p2, p3), o(p1, p2, p4))
    if min(abs(x) for x in d) < eps:
        return False
    return (d[0] > 0) != (d[1] > 0) and (d[2] > 0) != (d[3] > 0)


def simple(order):
    for a in range(N-1):
        for b in range(a+2, N-1):
            if seg_cross(V[order[a]], V[order[a+1]],
                         V[order[b]], V[order[b+1]]):
                return False
    return True


mid = [v for v in range(N) if deg[v] == 2]
cands = []
for perm in permutations(mid):
    order = (ends[0],)+perm+(ends[1],)
    if order[0] > order[-1]:
        continue                                   # the two directions are one
    if simple(order):
        cands.append(order)
print("orderings with the right degrees: %d, of which not self-crossing: %d"
      % (__import__("math").factorial(len(mid)), len(cands)))


def data_at(cr, pr, x):
    _, d = chains(x, cr, pr)
    return sorted((round(t, 9), m) for t, m in d.values())


OBS = {}
XS = boundary(len(xs))
probe = [0, 240, 480, 720, 120, 360, 600, 840, 60, 300]
for i in probe:
    OBS[i] = sorted((round(D0[i, j], 9), int(LAB[i, j]))
                    for j in range(len(keys)))

kept = []
used = 0
for order in cands:
    cr = dict(verts=[tuple(V[v]) for v in order],
              segs=[(a, a+1) for a in range(N-1)])
    try:
        pr = prep(cr)
    except Exception:
        continue
    ok = True
    for i in probe:
        used += 1
        try:
            pred = data_at(cr, pr, XS[i])
        except Exception:
            ok = False
            break
        if len(pred) != len(OBS[i]) or \
           max(abs(a[0]-b[0]) for a, b in zip(pred, OBS[i])) > 1e-7 or \
           any(a[1] != b[1] for a, b in zip(pred, OBS[i])):
            ok = False
            break
    if ok:
        kept.append(order)
print("candidates reproducing the data at up to %d boundary points: %d "
      "(%d solves in all)" % (len(probe), len(kept), used))
for order in kept:
    nm = "-".join(NAMES_E[v] for v in order)
    print("   %s   %s" % (nm, "this is the truth"
                          if order in (TRUE, TRUE[::-1]) else "NOT the truth"))
