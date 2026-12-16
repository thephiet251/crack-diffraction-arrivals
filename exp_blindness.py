"""Local identifiability of the hidden vertices from the diffraction arrivals."""
import numpy as np
from sectors_exact import prep, solve
P = np.load("data/blind_cfg.npy")
SEGS = [(0,1),(1,2),(2,3),(3,4),(4,5)]
h = 1e-5


def bpts(n=8):
    out = []
    for t in np.linspace(0.11, 5.89, n):
        out += [(t,0.0),(t,6.0),(0.0,t),(6.0,t)]
    return [np.array(p, float) for p in out]


def spec(Q, pairs):
    cr = dict(verts=[tuple(p) for p in Q], segs=SEGS)
    pr = prep(cr)
    sol = {}
    out = []
    for x, y in pairs:
        for z in (x, y):
            kz = tuple(np.round(z, 9))
            if kz not in sol:
                sol[kz] = solve(z, cr, pr)
        dx = sol[tuple(np.round(x, 9))][0]; dy = sol[tuple(np.round(y, 9))][0]
        for k in sorted(set(dx) & set(dy)):
            if k[0] >= 4:                       # a hidden vertex
                out.append(dx[k]+dy[k])
    return np.array(out)


pts = bpts()
print("%6s  %6s  %-34s %6s %8s" % ("pairs", "rows", "singular values", "rank", "cond"))
for npair in (1, 2, 3, 6):
    pairs = [(pts[i], pts[(i*7+17) % len(pts)]) for i in range(npair)]
    t0 = spec(P, pairs)
    J = []
    for k in (4, 5):
        for c in (0, 1):
            Q = P.copy(); Q[k, c] += h
            J.append((spec(Q, pairs)-t0)/h)
    J = np.array(J).T
    sv = np.linalg.svd(J, compute_uv=False)
    print("%6d  %6d  %-34s %6d %8.2f"
          % (npair, J.shape[0], ", ".join("%.2f" % s for s in sv[:4]),
             np.linalg.matrix_rank(J, tol=1e-8), sv[0]/sv[min(3, len(sv)-1)]))
