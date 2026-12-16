"""
Core geometry for the diffraction-arrival paper.

A crack C is a polygonal arc (ordered vertex list + segment list) inside a
convex domain Omega.  Admissible paths may touch C and run along it but may
not cross it.  Because Omega is convex and C is polygonal, every
length-minimizing admissible path is a polyline whose interior vertices are
vertices of C, so the whole theory is exact on the visibility graph.

Two quantities are computed here.

  u(x)  = admissible geodesic distance from the source x*,
  m(x)  = minimal number of interior crack vertices (pivots) over all
          LENGTH-MINIMIZING admissible paths x* -> x,

m being the lexicographic second criterion: minimize length first, pivot
count second.  Under the geometric theory of diffraction each pivot costs one
factor k^{-1/2} in the leading amplitude, so m is the diffraction index and
k^{-m/2} is the order of the arrival.

Admissibility at a crack vertex V is a sector condition: the reversed
incoming direction and the outgoing direction must lie in one and the same
connected sector of the complement of C near V.  A tip has a single sector
(the full circle), a junction of two segments has two.  This is the discrete
form of "a trajectory may round a tip but may not cross the crack".
"""
import os
import numpy as np
from math import atan2, pi
from itertools import permutations

TOL = 1e-9

# -- reference configuration ------------------------------------------------
# Omega = [0,6]^2.  Two cracks with the SAME relative convex hull: the hook
# C_A, and C_B obtained from it by adding the re-entrant legs D-E and E-F,
# whose vertices E, F lie strictly inside the hull and are therefore invisible
# to any first-arrival boundary measurement (see exp_boundary.py).
# The configuration is the one make_crack_blind.py writes: perturbed off the
# grid, because a grid has right angles whose inner sectors are non-diffractive
# and the spectrum would then count arrivals that do not exist.  The grid
# values are kept only as a fallback for a checkout without the data folder.
_CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "data", "blind_cfg.npy")
if os.path.exists(_CFG):
    A, B, C, D, E, F = (tuple(float(c) for c in p) for p in np.load(_CFG))
else:
    A = (0.8, 0.8); B = (5.2, 0.8); C = (5.2, 4.2); D = (1.6, 4.2)
    E = (1.9, 1.8); F = (4.2, 2.0)

CRACK_A = dict(verts=[A, B, C, D], segs=[(0, 1), (1, 2), (2, 3)])
CRACK_B = dict(verts=[A, B, C, D, E, F],
               segs=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])

XSTAR = (0.4, 0.4)          # source, outside the convex hull
BOX = (0.0, 6.0)


def boundary_points(n_per_side=8):
    """Generic points on dOmega, offset so that no degeneracy is hit."""
    pts = []
    for t in np.linspace(0.11, 5.89, n_per_side):
        pts += [(t, 0.0), (t, 6.0), (0.0, t), (6.0, t)]
    return [np.array(p, float) for p in pts]


# -- primitives -------------------------------------------------------------
def build(cr):
    V = [np.array(v, float) for v in cr["verts"]]
    S = [(V[i], V[j]) for i, j in cr["segs"]]
    nbrs = [[] for _ in V]
    for i, j in cr["segs"]:
        nbrs[i].append(V[j]); nbrs[j].append(V[i])
    return V, S, nbrs


def cross(o, u, v):
    return (u[0]-o[0])*(v[1]-o[1]) - (u[1]-o[1])*(v[0]-o[0])


def blocked(p, q, S):
    """True iff the open segment pq properly crosses the interior of some
    crack segment.  Touching at a shared endpoint is allowed: that case is
    governed by the sector condition, not by visibility."""
    for a, b in S:
        d1 = cross(a, b, p); d2 = cross(a, b, q)
        d3 = cross(p, q, a); d4 = cross(p, q, b)
        if ((d1 > TOL and d2 < -TOL) or (d1 < -TOL and d2 > TOL)) and \
           ((d3 > TOL and d4 < -TOL) or (d3 < -TOL and d4 > TOL)):
            return True
    return False


def sectors(v, nb):
    """Connected sectors of the complement of C at the vertex v, as a list of
    arcs (lo, width).  A tip (one neighbour) has the full circle."""
    if len(nb) <= 1:
        return [(0.0, 2*pi)]
    ang = sorted(atan2(n[1]-v[1], n[0]-v[0]) for n in nb)
    return [(ang[i], (ang[(i+1) % len(ang)]-ang[i]) % (2*pi))
            for i in range(len(ang))]


def sec_ids(secs, a):
    """Indices of the sectors containing the angle a (a ray lying on a crack
    segment belongs to both adjacent sectors: grazing is admissible)."""
    return {i for i, (lo, w) in enumerate(secs)
            if ((a-lo) % (2*pi)) <= w + 1e-9}


def pass_ok(secs, d_in, d_out):
    """May a path arriving at the vertex along d_in leave along d_out?"""
    return bool(sec_ids(secs, atan2(-d_in[1], -d_in[0])) &
                sec_ids(secs, atan2(d_out[1], d_out[0])))


# -- exact enumeration on the visibility graph ------------------------------
def best_paths(src, cr, tgt=None):
    """Enumerate every simple sequence of crack vertices.  Returns

        states[(vertex index, predecessor point)] = (length, pivots)

    the lexicographic best way of reaching that vertex from that predecessor,
    and, when tgt is given, the lexicographic best (length, pivots) for
    src -> tgt.  The vertex count is small, so enumeration is exact and
    avoids the tie-breaking subtleties of a weighted shortest-path code."""
    V, S, nbrs = build(cr)
    secs = [sectors(V[i], nbrs[i]) for i in range(len(V))]
    n = len(V)
    src = np.array(src, float)
    states, best_t = {}, (np.inf, 10**6)

    if tgt is not None:
        tgt = np.array(tgt, float)
        if not blocked(src, tgt, S):
            best_t = (float(np.linalg.norm(tgt-src)), 0)

    for k in range(1, n+1):
        for seq in permutations(range(n), k):
            pts = [src] + [V[i] for i in seq]
            ok, L = True, 0.0
            for t in range(len(pts)-1):
                if blocked(pts[t], pts[t+1], S):
                    ok = False; break
                L += float(np.linalg.norm(pts[t+1]-pts[t]))
            if not ok:
                continue
            for t in range(1, len(pts)-1):
                if not pass_ok(secs[seq[t-1]], pts[t]-pts[t-1], pts[t+1]-pts[t]):
                    ok = False; break
            if not ok:
                continue
            vi = seq[-1]
            key = (vi, tuple(np.round(pts[-2], 12)))
            cur, cand = states.get(key), (L, k)
            if cur is None or cand[0] < cur[0]-TOL or \
               (abs(cand[0]-cur[0]) <= TOL and cand[1] < cur[1]):
                states[key] = cand
            if tgt is not None and (not blocked(V[vi], tgt, S)) and \
               pass_ok(secs[vi], pts[-1]-pts[-2], tgt-pts[-1]):
                c = (L + float(np.linalg.norm(tgt-V[vi])), k)
                if c[0] < best_t[0]-TOL or \
                   (abs(c[0]-best_t[0]) <= TOL and c[1] < best_t[1]):
                    best_t = c
    return states, best_t, (V, S, nbrs, secs)


def legs(cr, pts):
    """d[i,k], p[i,k]: length and pivot count from boundary point i to the
    crack vertex k."""
    V = cr["verts"]
    d = np.full((len(pts), len(V)), np.nan)
    p = np.full((len(pts), len(V)), -1)
    for i in range(len(pts)):
        for k in range(len(V)):
            _, (L, q), _ = best_paths(pts[i], cr, tgt=tuple(V[k]))
            d[i, k] = L; p[i, k] = q
    return d, p


# -- the fields u and m, vectorised over a grid -----------------------------
def mfield(src, cr, XX, YY):
    states, _, (V, S, nbrs, secs) = best_paths(src, cr)
    P = np.stack([XX.ravel(), YY.ravel()], 1)
    bL = np.full(P.shape[0], np.inf)
    bP = np.full(P.shape[0], 10**6, dtype=int)

    def vis(o):
        o = np.asarray(o, float)
        ok = np.ones(P.shape[0], bool)
        for a, b in S:
            d1 = (b[0]-a[0])*(o[1]-a[1]) - (b[1]-a[1])*(o[0]-a[0])
            d2 = (b[0]-a[0])*(P[:, 1]-a[1]) - (b[1]-a[1])*(P[:, 0]-a[0])
            d3 = (P[:, 0]-o[0])*(a[1]-o[1]) - (P[:, 1]-o[1])*(a[0]-o[0])
            d4 = (P[:, 0]-o[0])*(b[1]-o[1]) - (P[:, 1]-o[1])*(b[0]-o[0])
            ok &= ~((((d1 > TOL) & (d2 < -TOL)) | ((d1 < -TOL) & (d2 > TOL))) &
                    (((d3 > TOL) & (d4 < -TOL)) | ((d3 < -TOL) & (d4 > TOL))))
        return ok

    def relax(o, L0, p0, secs_v=None, d_in=None):
        o = np.asarray(o, float)
        ok = vis(o)
        if secs_v is not None:
            ang = np.arctan2(P[:, 1]-o[1], P[:, 0]-o[0])
            inside = np.zeros(P.shape[0], bool)
            for i in sec_ids(secs_v, atan2(-d_in[1], -d_in[0])):
                lo, w = secs_v[i]
                inside |= (((ang-lo) % (2*pi)) <= w + 1e-9)
            ok &= inside
        L = L0 + np.hypot(P[:, 0]-o[0], P[:, 1]-o[1])
        upd = ok & ((L < bL-TOL) | ((np.abs(L-bL) <= TOL) & (p0 < bP)))
        bL[upd] = L[upd]; bP[upd] = p0

    relax(src, 0.0, 0)
    for (vi, predr), (L0, p0) in states.items():
        relax(V[vi], L0, p0, secs[vi], V[vi]-np.array(predr, float))
    return bL.reshape(XX.shape), bP.reshape(XX.shape)
