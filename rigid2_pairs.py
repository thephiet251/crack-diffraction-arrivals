"""Is the truth the only map with a minimal image realizing the most records?

Six points are fixed by the boundary.  A map whose image has eight points
adds two, X and Y, and each of the seven branches that carry no label 0 goes
to one of the eight.  A record is realized when the distance between the
images of its two branches is the measured length.

A new point that carries a branch realizing a record to a placed point lies
on a circle about that point whose radius is a measured length; a new point
carrying a branch that realizes two of them lies on two such circles.  All
intersections of two such circles are enumerated, which is every candidate
except those used by a branch realizing at most one record to a placed point
and otherwise only records to the other new point.  For each pair an upper
bound on the number of records any map can realize is computed in closed
form, the pair is dropped when the bound falls below what the truth reaches,
and the survivors are scored exactly by maximizing over all 8^7 maps.
"""
import numpy as np
from math import sqrt
from itertools import combinations

src = open("reconstruct.py").read().split("NVISIT = [0]")[0]
src = src.replace('SIG = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0',
                  'SIG = 0.0')
src = src.replace('SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0',
                  'SEED = 0')
src = src.replace('FLAGS = sys.argv[3:]', 'FLAGS = ["quiet"]')
g = {}
exec(compile(src, "pre", "exec"), g)
K, keys, D0, TRUEV = g["K"], g["keys"], g["D0"], g["TRUEV"]
REC, pos = g["REC"], g["pos"]
TOL = 1e-6
p0 = np.argsort(D0[0])
nm = lambda b: "ABCDEFGH"[keys[p0[b]][0]]+"^%d" % keys[p0[b]][1]

KNOWN = []
for b in sorted(pos):
    if not any(np.linalg.norm(pos[b]-q) < 1e-6 for q in KNOWN):
        KNOWN.append(np.asarray(pos[b], float))
KN = np.array(KNOWN)
NK = len(KNOWN)
U = [b for b in range(K) if b not in pos]
NU = len(U)
UI = {b: i for i, b in enumerate(U)}
print("placed points %d; branches to place %d: %s"
      % (NK, NU, ", ".join(nm(b) for b in U)))

RUK, RUU = set(), set()
for a, b, c in REC:
    for x, y in ((a, b), (b, a)):
        if x in UI and y in pos:
            k = min(range(NK), key=lambda t: np.linalg.norm(KN[t]-pos[y]))
            RUK.add((UI[x], k, round(c, 9)))
    if a in UI and b in UI:
        RUU.add((min(UI[a], UI[b]), max(UI[a], UI[b]), round(c, 9)))
RUK, RUU = sorted(RUK), sorted(RUU)
LENS = sorted({c for _, _, c in RUK} | {c for _, _, c in RUU})
print("records: %d to a placed point, %d between two branches; lengths %d"
      % (len(RUK), len(RUU), len(LENS)))

NP = NK+2                                   # eight positions


def base_matrix(A):
    """base[i, s] = branch-to-placed records branch i realizes at position s."""
    B = np.zeros((NU, len(A)))
    for i, k, c in RUK:
        B[i] += (np.abs(np.linalg.norm(A-KN[k], axis=1)-c) < TOL)
    return B


COMB = None


def _combos(n):
    global COMB
    if COMB is None:
        grids = np.meshgrid(*[np.arange(n, dtype=np.int8)]*NU, indexing="ij")
        COMB = np.stack([gg.ravel() for gg in grids], axis=1)
    return COMB


def score(A):
    """Exact maximum over all maps of the branches into the rows of A."""
    n = len(A)
    B = base_matrix(A).astype(np.float32)
    DD = np.linalg.norm(A[:, None, :]-A[None, :, :], axis=2)
    C = _combos(n)
    tot = np.zeros(len(C), np.float32)
    for i in range(NU):
        tot += B[i][C[:, i]]
    for i, j, c in RUU:
        m = (np.abs(DD-c) < TOL).astype(np.float32)
        tot += m[C[:, i], C[:, j]]
    return float(tot.max())


def bound_block(C, lo, hi, nb, mk, hasc, DKKhit):
    """Upper bound on the records any map can realize, for the pairs whose
    first member is C[lo:hi].  Every branch is allowed its best position
    independently and every between-branch record is granted as soon as some
    pair of the eight positions realizes it, so the bound is never below the
    exact value."""
    A = C[lo:hi]
    nA = len(A)
    nC = len(C)
    first = np.zeros((nA, nC))
    for i in range(NU):
        first += np.maximum(np.maximum(mk[i], nb[i, lo:hi][:, None]),
                            nb[i][None, :])
    DCC = np.linalg.norm(A[:, None, :]-C[None, :, :], axis=2)
    second = np.zeros((nA, nC))
    for i, j, c in RUU:
        if DKKhit[c]:
            second += 1.0
            continue
        ok = hasc[c][lo:hi][:, None] | hasc[c][None, :]
        ok = ok | (np.abs(DCC-c) < TOL)
        second += ok
    return first+second


def cints(Pa, ra, Pb, rb):
    dd = sqrt((Pb[0]-Pa[0])**2+(Pb[1]-Pa[1])**2)
    if dd < 1e-12 or dd > ra+rb or dd < abs(ra-rb):
        return []
    aa = (ra*ra-rb*rb+dd*dd)/(2*dd)
    h2 = ra*ra-aa*aa
    if h2 < 0:
        return []
    hh = sqrt(h2)
    mx = Pa[0]+aa*(Pb[0]-Pa[0])/dd
    my = Pa[1]+aa*(Pb[1]-Pa[1])/dd
    px = -(Pb[1]-Pa[1])/dd
    py = (Pb[0]-Pa[0])/dd
    return [(mx+s*hh*px, my+s*hh*py) for s in (1, -1)]


CIRC = [(tuple(KN[k]), c) for k in range(NK) for c in LENS]
raw = []
for (Pa, ra), (Pb, rb) in combinations(CIRC, 2):
    raw += cints(Pa, ra, Pb, rb)
Xc = []
for p in raw:
    if 0 < p[0] < 6 and 0 < p[1] < 6 and \
       not any(abs(p[0]-q[0]) < 1e-6 and abs(p[1]-q[1]) < 1e-6 for q in Xc):
        Xc.append(p)
Xc = np.array(Xc)
nbh = np.zeros(len(Xc))
for i, k, c in RUK:
    nbh += (np.abs(np.linalg.norm(Xc-KN[k], axis=1)-c) < TOL)
print("candidate new points %d" % len(Xc))

TRUE8 = np.vstack([KN, TRUEV[6], TRUEV[7]])
tb = score(TRUE8)
print("the truth, image 8: the best map realizes %g records" % tb)

C = Xc
nC = len(C)
nb = np.zeros((NU, nC))
for i, k, c in RUK:
    nb[i] += (np.abs(np.linalg.norm(C-KN[k], axis=1)-c) < TOL)
mk = base_matrix(KN).max(axis=1)
DKK = np.linalg.norm(KN[:, None, :]-KN[None, :, :], axis=2)
hasc, DKKhit = {}, {}
for c in LENS:
    hasc[c] = np.any(np.abs(np.linalg.norm(C[:, None, :]-KN[None, :, :],
                                           axis=2)-c) < TOL, axis=1)
    DKKhit[c] = bool(np.any(np.abs(DKK-c) < TOL))
for q in (6, 7):
    j = int(np.argmin(np.linalg.norm(C-TRUEV[q], axis=1)))
    print("   the true point %s is candidate %d, at distance %.2e"
          % ("GH"[q-6], j, np.linalg.norm(C[j]-TRUEV[q])))

print("candidates %d, pairs %d" % (nC, nC*(nC-1)//2))
BLK = 150
pairs = []
for lo in range(0, nC, BLK):
    hi = min(lo+BLK, nC)
    UB = bound_block(C, lo, hi, nb, mk, hasc, DKKhit)
    ii, jj = np.where(UB >= tb)
    for a1, b1 in zip(ii, jj):
        if lo+a1 < b1:
            pairs.append((lo+a1, b1))
print("pairs passing the bound: %d" % len(pairs))

riv = []
for a1, b1 in pairs:
    A = np.vstack([KN, C[a1], C[b1]])
    v = score(A)
    if v >= tb:
        d = min(max(np.linalg.norm(C[a1]-TRUEV[6]),
                    np.linalg.norm(C[b1]-TRUEV[7])),
                max(np.linalg.norm(C[a1]-TRUEV[7]),
                    np.linalg.norm(C[b1]-TRUEV[6])))
        riv.append((v, tuple(C[a1]), tuple(C[b1]), d))
print("pairs reaching the truth's count: %d" % len(riv))
riv.sort(key=lambda t: (-t[0], t[3]))
for v, xa, xb, d in riv[:12]:
    print("   %g records   X=(%.4f,%.4f) Y=(%.4f,%.4f)   distance to the true "
          "pair %.3e" % (v, xa[0], xa[1], xb[0], xb[1], d))
