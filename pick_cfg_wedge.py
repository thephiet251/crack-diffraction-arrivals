"""Choose a two-segment crack and a source-receiver pair for the junction test.

What the test needs: the straight path blocked, so that the first arrival is
diffracted; an arrival that diffracts once at the junction, which is the point
of the experiment; and arrival times far enough apart to be separated in the
conjugate variable, whose resolution is about 2 pi / k_max.
"""
import numpy as np
from itertools import product

KMAX = 80.0
RESOL = 2*np.pi/KMAX


def seg_cross(p1, p2, p3, p4, eps=1e-9):
    o = lambda a, b, c: (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    d = (o(p3, p4, p1), o(p3, p4, p2), o(p1, p2, p3), o(p1, p2, p4))
    if min(abs(x) for x in d) < eps:
        return False
    return (d[0] > 0) != (d[1] > 0) and (d[2] > 0) != (d[3] > 0)


def free(p, q, V):
    return not any(seg_cross(p, q, V[i], V[i+1]) for i in range(len(V)-1))


def arrivals(V, s, r):
    """Legs are straight pieces between the source, the vertices and the
    receiver; a leg along the crack counts as admissible and diffracts at both
    its ends.  Enumerate paths with at most three legs."""
    d = lambda a, b: float(np.linalg.norm(np.asarray(a)-np.asarray(b)))
    out = {}
    if free(s, r, V):
        out["direct"] = (0, d(s, r))
    n = len(V)
    for i in range(n):
        if free(s, V[i], V) and free(V[i], r, V):
            out["via %d" % i] = (1, d(s, V[i])+d(V[i], r))
    for i, j in product(range(n), repeat=2):
        if i == j:
            continue
        if free(s, V[i], V) and free(V[j], r, V):
            seg = (abs(i-j) == 1) or free(V[i], V[j], V)
            if seg:
                out["via %d,%d" % (i, j)] = (2, d(s, V[i])+d(V[i], V[j])
                                             + d(V[j], r))
    return out


def gap(ts):
    t = np.sort(np.array(ts))
    return float(np.min(np.diff(t))) if len(t) > 1 else np.inf


best = None
rng = np.random.default_rng(3)
for _ in range(40000):
    V = [(-1.0+0.3*rng.uniform(-1, 1), -0.3+0.3*rng.uniform(-1, 1)),
         (0.0+0.2*rng.uniform(-1, 1), 0.55+0.2*rng.uniform(-1, 1)),
         (1.0+0.3*rng.uniform(-1, 1), -0.35+0.3*rng.uniform(-1, 1))]
    u = np.array(V[0])-np.array(V[1])
    w = np.array(V[2])-np.array(V[1])
    th = abs(np.arctan2(u[1], u[0])-np.arctan2(w[1], w[0])) % (2*np.pi)
    th = min(th, 2*np.pi-th)
    if th < 1.0:
        continue
    marg = min(abs(th-np.pi/N)/(np.pi/N) for N in range(1, 8))
    if marg < 0.10:
        continue
    s = (-1.9+0.6*rng.uniform(-1, 1), 0.0+0.6*rng.uniform(-1, 1))
    r = (1.9+0.6*rng.uniform(-1, 1), 0.0+0.6*rng.uniform(-1, 1))
    A = arrivals(V, s, r)
    if "direct" in A:
        continue
    if "via 1" not in A:                      # the junction must be usable
        continue
    ts = [t for _, t in A.values()]
    g = gap(ts)
    if g < 2.2*RESOL:
        continue
    orders = sorted({m for m, _ in A.values()})
    if orders != [1, 2]:
        continue
    sc = min(g/(2.2*RESOL), marg/0.10)
    if best is None or sc > best[0]:
        best = (sc, V, s, r, A, th, marg, g)

sc, V, s, r, A, th, marg, g = best
print("crack")
for i, p in enumerate(V):
    print("   V%d = (%.4f, %.4f)" % (i+1, p[0], p[1]))
print("   inner angle %.4f rad = %.4f pi, relative margin from pi/N %.3f"
      % (th, th/np.pi, marg))
print("source   (%.4f, %.4f)\nreceiver (%.4f, %.4f)" % (s[0], s[1], r[0], r[1]))
print("arrivals, smallest gap %.4f against a resolution of %.4f" % (g, RESOL))
for nm, (m, t) in sorted(A.items(), key=lambda kv: kv[1][1]):
    print("   %-12s m=%d   t=%.4f" % (nm, m, t))
np.savez("data/wedge_cfg.npz", V=np.array(V), src=np.array(s), rec=np.array(r))
