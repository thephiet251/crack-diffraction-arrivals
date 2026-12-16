"""Choose two disjoint slits, a source and a receiver for the grading test.

What is wanted: the straight path blocked; a singly diffracted arrival; a
doubly diffracted arrival whose middle leg is a free chord between a tip of
one slit and a tip of the other, so that neither diffraction is grazing; and
arrival times separated by more than the resolution of the band.
"""
import numpy as np
from itertools import product

KMAX = 200.0
RESOL = 2*np.pi/KMAX


def cross(p1, p2, p3, p4, eps=1e-9):
    o = lambda a, b, c: (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    d = (o(p3, p4, p1), o(p3, p4, p2), o(p1, p2, p3), o(p1, p2, p4))
    if min(abs(x) for x in d) < eps:
        return False
    return (d[0] > 0) != (d[1] > 0) and (d[2] > 0) != (d[3] > 0)


def arrivals(segs, s, r):
    V = [p for sg in segs for p in sg]
    owner = [0, 0, 1, 1]
    free = lambda p, q: not any(cross(p, q, *sg) for sg in segs)
    d = lambda a, b: float(np.linalg.norm(np.asarray(a)-np.asarray(b)))
    out = {}
    if free(s, r):
        out["direct"] = (0, d(s, r), "clear")
    for i in range(4):
        if free(s, V[i]) and free(V[i], r):
            out["T%d" % i] = (1, d(s, V[i])+d(V[i], r), "tip")
    for i, j in product(range(4), repeat=2):
        if i == j:
            continue
        kind = "chord" if owner[i] != owner[j] else "along"
        if owner[i] == owner[j]:
            ok = True                       # the leg runs along that slit
        else:
            ok = free(V[i], V[j])
        if ok and free(s, V[i]) and free(V[j], r):
            out["T%d,T%d" % (i, j)] = (2, d(s, V[i])+d(V[i], V[j])+d(V[j], r),
                                       kind)
    return out


best = None
rng = np.random.default_rng(11)
for _ in range(60000):
    a1 = np.array([-1.4+0.4*rng.uniform(-1, 1), 0.0+0.3*rng.uniform(-1, 1)])
    b1 = a1+np.array([1.0+0.3*rng.uniform(-1, 1), 0.2*rng.uniform(-1, 1)])
    a2 = np.array([0.5+0.4*rng.uniform(-1, 1), 0.35+0.3*rng.uniform(-1, 1)])
    b2 = a2+np.array([1.0+0.3*rng.uniform(-1, 1), 0.2*rng.uniform(-1, 1)])
    segs = [(tuple(a1), tuple(b1)), (tuple(a2), tuple(b2))]
    if cross(*segs[0], *segs[1]):
        continue
    s = (-0.9+0.5*rng.uniform(-1, 1), -1.1+0.4*rng.uniform(-1, 1))
    r = (1.0+0.5*rng.uniform(-1, 1), 1.3+0.4*rng.uniform(-1, 1))
    A = arrivals(segs, s, r)
    if "direct" in A:
        continue
    ones = [v for v in A.values() if v[0] == 1]
    chords = [v for v in A.values() if v[0] == 2 and v[2] == "chord"]
    if not ones or not chords:
        continue
    ts = np.sort(np.array([v[1] for v in A.values()]))
    if len(ts) < 2:
        continue
    g = float(np.min(np.diff(ts)))
    if g < 6*RESOL:
        continue
    # the doubly diffracted chord should not be far weaker than the strongest
    # single, which in practice means its time should not be much larger
    spread = ts[-1]-ts[0]
    sc = min(g/(6*RESOL), 1.2/spread)
    if best is None or sc > best[0]:
        best = (sc, segs, s, r, A, g, spread)

sc, segs, s, r, A, g, spread = best
print("slits")
for i, sg in enumerate(segs):
    print("   slit %d: (%.4f,%.4f) - (%.4f,%.4f)" % (i+1, *sg[0], *sg[1]))
print("source   (%.4f, %.4f)" % s)
print("receiver (%.4f, %.4f)" % r)
print("smallest gap %.4f against a resolution of %.4f; total spread %.4f"
      % (g, RESOL, spread))
for nm, (m, t, kind) in sorted(A.items(), key=lambda kv: kv[1][1]):
    print("   %-8s m=%d  t=%.4f   %s" % (nm, m, t, kind))
np.savez("data/slits_cfg.npz", segs=np.array(segs), src=np.array(s),
         rec=np.array(r))
