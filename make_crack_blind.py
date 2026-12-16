"""A generic pair of cracks with a common relative convex hull.

The grid configuration of the first draft has right angles at B, C, D, which
by (2.x) are non-diffractive, so the inner sector of every junction there
emits nothing and the spectrum paragraph would be measuring arrivals that do
not exist.  The pair below is perturbed off the grid and tested for:

   E and F strictly inside the hull of {A,B,C,D}, so the two hulls agree;
   the dead-end condition, here simply that the added legs do not reach a
   free chord of the hull;
   every inner angle away from pi/N;
   no three of the six vertices collinear.
"""
import numpy as np
from math import pi, atan2

BASE = dict(A=(0.8,0.8), B=(5.2,0.8), C=(5.2,4.2), D=(1.6,4.2),
            E=(1.9,1.8), F=(4.2,2.0))
NM = list("ABCDEF")


def hull(P):
    P = sorted(map(tuple, P))
    def half(Q):
        h = []
        for p in Q:
            while len(h) >= 2 and ((h[-1][0]-h[-2][0])*(p[1]-h[-2][1]) -
                                   (h[-1][1]-h[-2][1])*(p[0]-h[-2][0])) <= 0:
                h.pop()
            h.append(p)
        return h
    return half(P)[:-1] + half(P[::-1])[:-1]


def inside(p, H):
    n = len(H)
    for i in range(n):
        a, b = H[i], H[(i+1) % n]
        if (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) <= 1e-9:
            return False
    return True


def ang_margin(P, idx):
    worst = 1.0
    for v in idx:
        u = P[v-1]-P[v]; w = P[v+1]-P[v]
        th = abs(atan2(u[1],u[0])-atan2(w[1],w[0])) % (2*pi)
        th = min(th, 2*pi-th)
        for N in range(1, 20):
            worst = min(worst, abs(th-pi/N)/(pi/N))
    return worst


def min_sine(P):
    m = 1.0
    n = len(P)
    for i in range(n):
        for j in range(i+1,n):
            for k in range(j+1,n):
                u = P[j]-P[i]; w = P[k]-P[i]
                m = min(m, abs(u[0]*w[1]-u[1]*w[0]) /
                        (np.linalg.norm(u)*np.linalg.norm(w)))
    return m


rng = np.random.default_rng(11)
best = None
for _ in range(20000):
    P = np.array([BASE[n] for n in NM], float) + 0.35*rng.uniform(-1,1,(6,2))
    H = hull(P[:4])
    if not (inside(P[4], H) and inside(P[5], H)):
        continue
    # the two arcs: A-B-C-D and A-B-C-D-E-F; junctions of the second are B,C,D,E
    am = ang_margin(P, [1,2,3,4])
    if am < 0.10:
        continue
    ms = min_sine(P)
    if ms < 0.04:
        continue
    # keep E, F well inside: distance to every hull edge
    def dist_edge(p, a, b):
        a = np.array(a); b = np.array(b); e = b-a
        return abs(e[0]*(p[1]-a[1]) - e[1]*(p[0]-a[0]))/np.linalg.norm(e)
    dmin = min(min(dist_edge(P[k], H[i], H[(i+1) % len(H)])
                   for i in range(len(H))) for k in (4, 5))
    if dmin < 0.35:
        continue
    sc = min(am/0.10, ms/0.04, dmin/0.35)
    if best is None or sc > best[0]:
        best = (sc, P.copy(), am, ms, dmin, H)

sc, P, am, ms, dmin, H = best
for i, n in enumerate(NM):
    print("   %s = (%.4f, %.4f)" % (n, P[i,0], P[i,1]))
print("   angle margin from pi/N      %.4f" % am)
print("   min sine over triples       %.4f" % ms)
print("   clearance of E, F from dH   %.4f" % dmin)
A = 0.0
for i in range(len(H)):
    a, b = H[i], H[(i+1) % len(H)]
    A += a[0]*b[1]-b[0]*a[1]
print("   hull area                   %.4f" % (abs(A)/2))
np.save("data/blind_cfg.npy", P)
