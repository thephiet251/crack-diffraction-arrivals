"""The rest of the enumeration: pairs in which only one new point is pinned
by two circles about placed points.

With the number of vertices known, a competing map must have an image of
exactly eight, so it uses two new points X and Y.  Write a for the records it
realizes between a branch at X and a placed point, b for those at Y, and c
for those between X and Y.  All of these are circles: a + b + c equations on
the four coordinates of X and Y.  Two records tying X to Y carry different
lengths and cannot both hold, so c <= 1, and a map whose new points are
isolated needs a + b + c >= 4, hence a >= 2 or b >= 2.  The scan already made
covers a >= 2 and b >= 2 together; what is left is a >= 2 with b <= 1, where X
lies on two circles about placed points but Y lies on one such circle and one
about X.  Those pairs are enumerated here.
"""
import numpy as np
from math import sqrt
from itertools import combinations
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
src = open("rigid2_pairs.py").read().split("C = Xc")[0]
g = {}
exec(compile(src, "pre", "exec"), g)
for k_ in ("KN", "NK", "NU", "U", "RUK", "RUU", "LENS", "TOL", "Xc", "TRUEV",
           "score", "base_matrix", "nm", "_combos", "TRUE8"):
    globals()[k_] = g[k_]
tb = g["tb"]
print("the truth realizes %g records; candidates with two placed circles: %d"
      % (tb, len(Xc)))

LE = np.array(LENS)
nL = len(LE)
# circles about placed points: centre index and radius
CC = np.array([[kk, c] for kk in range(NK) for c in LE], float)
CENT = KN[CC[:, 0].astype(int)]
RAD = CC[:, 1]
print("circles about placed points: %d" % len(RAD))

mk = base_matrix(KN).max(axis=1)
DKK = np.linalg.norm(KN[:, None, :]-KN[None, :, :], axis=2)
DKKhit = {c: bool(np.any(np.abs(DKK-c) < TOL)) for c in LENS}


def nb_of(P):
    out = np.zeros((NU, len(P)))
    for i, kk, c in RUK:
        out[i] += (np.abs(np.linalg.norm(P-KN[kk], axis=1)-c) < TOL)
    return out


def hasc_of(P):
    D = np.linalg.norm(P[:, None, :]-KN[None, :, :], axis=2)
    return {c: np.any(np.abs(D-c) < TOL, axis=1) for c in LENS}


def circle_pair(c1, r1, c2, r2):
    """Intersections of many circle pairs at once; nan where they miss."""
    d = c2-c1
    dd = np.linalg.norm(d, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = (r1*r1-r2*r2+dd*dd)/(2*dd)
        h2 = r1*r1-a*a
        ok = (dd > 1e-12) & (dd <= r1+r2) & (dd >= np.abs(r1-r2)) & (h2 >= 0)
        h = np.sqrt(np.where(h2 > 0, h2, 0.0))
        u = d/dd[:, None]
        m = c1+a[:, None]*u
        p = np.stack([-u[:, 1], u[:, 0]], axis=1)
    out = np.concatenate([m+h[:, None]*p, m-h[:, None]*p], axis=0)
    good = np.concatenate([ok, ok])
    return out, good


# every (circle about a placed point, radius about X) pair
PAIR_C = np.repeat(CENT, nL, axis=0)
PAIR_R1 = np.repeat(RAD, nL)
PAIR_R2 = np.tile(LE, len(RAD))
print("circle pairs per X: %d" % (2*len(PAIR_R1)))

found = []
for ix in range(len(Xc)):
    X = Xc[ix]
    Yc, good = circle_pair(PAIR_C, PAIR_R1,
                           np.broadcast_to(X, PAIR_C.shape), PAIR_R2)
    Yc = Yc[good]
    if len(Yc) == 0:
        continue
    inside = (Yc[:, 0] > 0) & (Yc[:, 0] < 6) & (Yc[:, 1] > 0) & (Yc[:, 1] < 6)
    Yc = Yc[inside]
    if len(Yc) == 0:
        continue
    # drop duplicates coarsely
    keyq = np.round(Yc*1e6).astype(np.int64)
    _, uniq = np.unique(keyq[:, 0]*10**8+keyq[:, 1], return_index=True)
    Yc = Yc[uniq]
    nbY = nb_of(Yc)
    nbX = nb_of(X[None, :])[:, 0]
    hcY = hasc_of(Yc)
    hcX = hasc_of(X[None, :])
    first = np.zeros(len(Yc))
    for i in range(NU):
        first += np.maximum(np.maximum(mk[i], nbX[i]), nbY[i])
    dXY = np.linalg.norm(Yc-X, axis=1)
    second = np.zeros(len(Yc))
    for i, j, c in RUU:
        if DKKhit[c]:
            second += 1.0
            continue
        second += (hcX[c][0] | hcY[c] | (np.abs(dXY-c) < TOL))
    sel = np.where(first+second >= tb)[0]
    for s in sel:
        A = np.vstack([KN, X, Yc[s]])
        v = score(A)
        if v >= tb:
            d = min(max(np.linalg.norm(X-TRUEV[6]),
                        np.linalg.norm(Yc[s]-TRUEV[7])),
                    max(np.linalg.norm(X-TRUEV[7]),
                        np.linalg.norm(Yc[s]-TRUEV[6])))
            found.append((v, tuple(X), tuple(Yc[s]), d))
    if ix % 400 == 0:
        print("   X %d of %d, pairs reaching the count so far: %d"
              % (ix, len(Xc), len(found)), flush=True)

print("pairs reaching the truth's count: %d" % len(found))
seen = []
for v, xa, xb, d in sorted(found, key=lambda t: (-t[0], t[3])):
    if any(abs(xa[0]-s[0]) < 1e-5 and abs(xa[1]-s[1]) < 1e-5 and
           abs(xb[0]-s[2]) < 1e-5 and abs(xb[1]-s[3]) < 1e-5 for s in seen):
        continue
    seen.append((xa[0], xa[1], xb[0], xb[1]))
    print("   %g records   X=(%.5f,%.5f) Y=(%.5f,%.5f)   distance to the true "
          "pair %.3e" % (v, xa[0], xa[1], xb[0], xb[1], d))
    if len(seen) >= 12:
        break
