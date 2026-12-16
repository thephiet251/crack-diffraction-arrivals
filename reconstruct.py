"""Reconstruction with no appeal to the crack, branches ungrouped.

Nothing in the data says which branches belong to the same vertex.  Seven of
the fourteen branches of C_E carry the label 0 on some arc and are placed
directly; the other seven are not, and four of them sit at vertices that the
first seven already give, but the data does not say so.  The unknown is
therefore a MAP from branches to the plane, and the vertex set is its image.

Two things single out the truth.  It realizes every record coming from a
pivot relation, and its image is as small as it can be: a branch at a vertex
already placed is placed there again rather than somewhere new.  The search
below enumerates, for each branch still undetermined, the already recovered
positions compatible with its records, and only when none is compatible does
it open a new point; among the complete assignments it keeps the one with the
most records realized and the fewest distinct positions.
"""
import sys
import numpy as np
from itertools import product

SIG = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
FLAGS = sys.argv[3:]
ORACLE = "oracle" in FLAGS
FREE = "nofree" not in FLAGS
QUIET = "quiet" in FLAGS
NAMES = list("ABCDEFGH")

z = np.load("data/data_E.npz")
xs, D0, LAB, keys, TRUEV = z["xs"], z["D"], z["Mlab"], z["keys"], z["verts"]
M, K = D0.shape

#  Index-perturbation hook for the robustness study of Section 5.2.  The
#  environment variable FLIP_INDEX = "b,delta,n" adds delta to the diffraction
#  index of branch b on n consecutive samples; n >= M perturbs every sample.
#  It is applied to LAB before anything reads it, so it reaches BOTH places the
#  index is consumed: the separation of the branches, which uses the orders to
#  decide at a meeting, and the reconstruction, which uses them to find the
#  depth-zero arcs and to test the record condition m_a = m_b + 1.
#  Unset, nothing happens and this file behaves exactly as before.
import os as _os
_flip = _os.environ.get("FLIP_INDEX", "")
if _flip:
    _b, _d, _n = (int(float(t)) for t in _flip.split(","))
    LAB = LAB.copy()
    if _n >= M:
        LAB[:, _b] += _d
    else:
        LAB[:_n, _b] += _d
rng = np.random.default_rng(SEED)
D = D0*(1.0+SIG*rng.standard_normal(D0.shape)) if SIG else D0.copy()
sig_abs = max(SIG*float(D0.mean()), 1e-12)
TOLF = max(4*sig_abs, 1e-9)
TAU = max(4.0*sig_abs*np.sqrt(2.0), 1e-7)
SAME = max(20*sig_abs, 1e-6)

# The separation of the branches is performed whenever it is the thing under
# test; "oracle" is the explicit opt-out used by the noise table, which
# measures the geometry with the assignment supplied.
if ORACLE:
    p0 = np.argsort(D[0])
    val = np.array([[D[i, p0[b]] for b in range(K)] for i in range(M)])
    lab = np.array([[LAB[i, p0[b]] for b in range(K)] for i in range(M)])
else:
    from branches import separate
    trk, VS, LS, ev, sw = separate(D, LAB, tau=0.08, W=40, deg=2, SM=9,
                                   noise=sig_abs)
    val = np.array([[VS[i, trk[i, b]] for b in range(K)] for i in range(M)])
    lab = np.array([[LS[i, trk[i, b]] for b in range(K)] for i in range(M)])


def fit(obs, p):
    p = np.asarray(p, float).copy()
    for _ in range(300):
        r = np.array([np.linalg.norm(p-a)-t for a, t in obs])
        J = np.array([(p-a)/max(np.linalg.norm(p-a), 1e-12) for a, t in obs])
        st = np.linalg.lstsq(J, r, rcond=None)[0]
        p = p-st
        if np.linalg.norm(st) < 1e-15:
            break
    r = np.array([np.linalg.norm(p-a)-t for a, t in obs])
    return p, float(np.sqrt(np.mean(r**2)))


def arcs_of(mask):
    out, i = [], 0
    while i < M:
        if mask[i]:
            j = i
            while j < M and mask[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    if len(out) > 1 and out[0][0] == 0 and out[-1][1] == M:
        a0, b0 = out[0]; a1, b1 = out[-1]
        out = out[1:-1]+[(a1, b1+b0)]
    return out


pos = {}
for b in range(K):
    best = None
    for lo, hi in arcs_of(lab[:, b] == 0):
        stack = [(lo, hi)]
        while stack:
            l, h = stack.pop()
            if h-l < 24:
                continue
            idx = [j % M for j in range(l, h)]
            o = [(xs[j], val[j, b]) for j in idx]
            p, rms = fit(o, np.mean([xs[j] for j in idx], 0)+np.array([.37, .29]))
            if rms < TOLF:
                if best is None or len(idx) > best[0]:
                    best = (len(idx), p)
            else:
                m = (l+h)//2
                stack += [(l, m), (m, h)]
    if best is not None:
        pos[b] = best[1]
if not QUIET:
    print("placed directly: %d of %d branches" % (len(pos), K))

WIN, STEP = 48, 8
raw = {}
for a in range(K):
    for b in range(K):
        if a == b:
            continue
        ok = (lab[:, a] == lab[:, b]+1)
        phi = val[:, a]-val[:, b]
        s = np.arange(WIN, dtype=float)
        A = np.vstack([s, np.ones(WIN)]).T
        for i0 in range(0, M-WIN, STEP):
            if not ok[i0:i0+WIN].all():
                continue
            y = phi[i0:i0+WIN]
            (bb, aa), *_ = np.linalg.lstsq(A, y, rcond=None)
            resid = float(np.sqrt(np.mean((y-(aa+bb*s))**2)))
            sg = max(sig_abs*np.sqrt(2.0), 1e-12)
            if abs(bb)*WIN > 4*sg or resid > 3*sg or float(np.mean(y)) < 0.05:
                continue
            raw.setdefault((a, b), []).append(float(np.mean(y)))
REC = []
for (a, b), cs in raw.items():
    cs = np.array(sorted(cs)); grp, cur = [], [cs[0]]
    for c in cs[1:]:
        if c-cur[-1] < max(4*sig_abs, 1e-9):
            cur.append(c)
        else:
            grp.append(cur); cur = [c]
    grp.append(cur)
    for g in grp:
        REC.append((a, b, float(np.mean(g))))
if not QUIET:
    print("records: %d" % len(REC))

NB = [[] for _ in range(K)]
for a, b, c in REC:
    NB[a].append((b, c)); NB[b].append((a, c))


def inters(cl):
    out = []
    for i in range(len(cl)):
        for j in range(i+1, len(cl)):
            Pa, ra = cl[i]; Pb, rb = cl[j]
            dd = float(np.linalg.norm(Pb-Pa))
            if dd < 1e-9:
                continue
            ra2, rb2 = ra, rb
            if dd > ra+rb:
                sh = (dd-ra-rb)/2+1e-9; ra2, rb2 = ra+sh, rb+sh
            elif dd < abs(ra-rb):
                sh = (abs(ra-rb)-dd)/2+1e-9
                ra2 = ra-np.sign(ra-rb)*sh; rb2 = rb+np.sign(ra-rb)*sh
            aa = (ra2*ra2-rb2*rb2+dd*dd)/(2*dd)
            hh = np.sqrt(max(ra2*ra2-aa*aa, 0.0))
            mid = Pa+aa*(Pb-Pa)/dd
            pp = np.array([-(Pb-Pa)[1], (Pb-Pa)[0]])/dd
            for sg in (+1, -1):
                zz = mid+sg*hh*pp
                if 0 < zz[0] < 6 and 0 < zz[1] < 6:
                    out.append(zz)
    u = []
    for zz in out:
        if not any(np.linalg.norm(zz-w) < SAME for w in u):
            u.append(zz)
    return u


def image(P):
    im = []
    for p in P.values():
        if not any(np.linalg.norm(p-q) < SAME for q in im):
            im.append(p)
    return im


def seg_cross(p, q, known, eps=1e-7):
    def o(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    for a, b in known:
        d = (o(a, b, p), o(a, b, q), o(p, q, a), o(p, q, b))
        if min(abs(x) for x in d) < eps:
            continue
        if (d[0] > 0) != (d[1] > 0) and (d[2] > 0) != (d[3] > 0):
            return True
    return False


def score(P):
    n = 0
    for a, b, c in REC:
        if a in P and b in P and abs(np.linalg.norm(P[a]-P[b])-c) < TAU:
            n += 1
    return n


def known_segs(P):
    im = image(P)
    out = []
    for i in range(len(im)):
        for j in range(i+1, len(im)):
            d = np.linalg.norm(im[i]-im[j])
            if any(abs(c-d) < TAU for _, _, c in REC):
                out.append((im[i], im[j]))
    return out


best = None
NVISIT = [0]
NODES = [b for b in range(K) if b not in pos]
TOPN = 8


def candidates(u, P):
    """Positions for branch u: points already in the image, intersections of
    the circles its determined records give, and, when one record is not
    enough, the circles obtained by putting an undetermined neighbour at a
    point of the image.  Each is scored by the number of u's determined
    records it realizes, and a point already in the image wins a tie, which
    is the minimality of the image used as a rule of search."""
    cl = [(P[v], c) for v, c in NB[u] if v in P]
    im = image(P)
    ks = known_segs(P)
    out = []

    def add(zz, extra=()):
        if FREE and any(abs(np.linalg.norm(zz-p)-c) < TAU and
                        seg_cross(p, zz, ks) for p, c in cl):
            return
        n = sum(1 for p, c in cl if abs(np.linalg.norm(zz-p)-c) < TAU)
        if n == 0:
            return
        isim = any(np.linalg.norm(zz-q) < SAME for q in im)
        out.append((-n, 0 if isim else 1, zz, extra))

    for q in im:
        add(q)
    if len(cl) >= 2:
        for zz in inters(cl):
            add(zz)
    for v, cuv in NB[u]:
        if v in P:
            continue
        for q in im:
            for zz in inters(cl+[(q, cuv)]):
                if abs(np.linalg.norm(zz-q)-cuv) < TAU:
                    add(zz, ((v, q),))
    out.sort(key=lambda t: (t[0], t[1]))
    keep = []
    for t in out:
        if not any(np.linalg.norm(t[2]-w[2]) < SAME and t[3] == w[3]
                   for w in keep):
            keep.append(t)
        if len(keep) >= TOPN:
            break
    return keep


def search(P, depth=0):
    global best
    NVISIT[0] += 1
    if NVISIT[0] > 300000:
        return
    und = [u for u in NODES if u not in P]
    if not und:
        k = (len(image(P)), -score(P))
        if best is None or k < best[0]:
            best = (k, dict(P))
        return
    if best is not None and len(image(P)) > best[0][0]:
        return
    ndet = {u: sum(1 for v, c in NB[u] if v in P) for u in und}
    u = max(und, key=lambda x: ndet[x])
    for _, _, zz, extra in candidates(u, P):
        P[u] = zz
        for v, q in extra:
            P[v] = q
        search(P, depth+1)
        del P[u]
        for v, q in extra:
            P.pop(v, None)


search(dict(pos))
P = best[1] if best else dict(pos)
VREC = image(P)
if not QUIET:
    print("branches placed: %d of %d;  distinct positions: %d;  records %d/%d"
          % (len(P), K, len(VREC), score(P), len(REC)))

from scipy.optimize import linear_sum_assignment
C = np.array([[np.linalg.norm(np.array(v)-w) for w in VREC] for v in TRUEV])
if C.shape[1] >= C.shape[0]:
    r, c = linear_sum_assignment(C)
    errs = C[r, c]
    if not QUIET:
        for i, j in zip(r, c):
            print("   %-2s (%.6f, %.6f)   err %.3e"
                  % (NAMES[i], VREC[j][0], VREC[j][1], C[i, j]))
else:
    errs = np.array([np.inf])
DIAM = max(np.linalg.norm(np.array(TRUEV[i])-np.array(TRUEV[j]))
           for i in range(len(TRUEV)) for j in range(len(TRUEV)))
print("search nodes %d" % NVISIT[0])
print("RESULT positions %d   max err %.3e = %.4f%%"
      % (len(VREC), errs.max(), 100*errs.max()/DIAM))
