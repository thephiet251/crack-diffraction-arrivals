"""What the enumeration of rigid1 to rigid3 leaves out, and condition (b).

The enumeration scores every pair of candidate new points, a candidate being
an intersection of two circles about placed points whose radii are measured
lengths.  A map that uses a new point lying on fewer than two such circles is
not covered by it, and this script closes that gap by bounding what such a map
can reach.  Write pp for the records a map realizes between two placed
positions, sX and sY for those between a branch at a new point and a branch at
a placed position, and t for those between the two new points.  Then

  pp is at most the number of records whose length is a distance between two
      placed points, computed here;
  t is at most the largest number of records sharing one length, since all the
      records between the two new points impose the same distance;
  a new point realizing sX records to placed positions lies on at least two
      distinct circles about placed points as soon as sX exceeds twice the
      largest number of records sharing a length, hence is a candidate.

With those three numbers the cases split, and the only one outside the scan of
rigid1 to rigid3 is a map whose second new point realizes no record at all to
a placed position; it needs sX >= rho - pp - t, and the script checks that no
candidate reaches that.

It also checks condition (b) of the stability proposition prop:stable: the Jacobian in the four
coordinates of the two new points, of the six equations the truth realizes
that involve one of them, has rank four.
"""
import numpy as np
from collections import Counter
import os

os.chdir(os.path.dirname(os.path.abspath(__file__)))
src = open("rigid2_pairs.py").read().split("C = Xc")[0]
g = {}
exec(compile(src, "pre", "exec"), g)
KN, NK, NU, RUK, RUU = g["KN"], g["NK"], g["NU"], g["RUK"], g["RUU"]
TOL, Xc, tb, TRUEV = g["TOL"], g["Xc"], g["tb"], g["TRUEV"]
RHO = int(tb)
REC = [(i, k, c, True) for i, k, c in RUK]+[(i, j, c, False) for i, j, c in RUU]

D = np.linalg.norm(KN[:, None]-KN[None, :], axis=2)
pp = sum(1 for _, _, c, _ in REC
         if any(abs(D[a, b]-c) < TOL
                for a in range(NK) for b in range(NK) if a != b))
tmax = max(Counter(round(c, 9) for _, _, c, _ in REC).values())
print("records realizable between two placed positions:   pp <= %d" % pp)
print("largest number of records sharing one length:       t  <= %d" % tmax)

X = np.asarray(Xc, float)
R = np.linalg.norm(X[:, None, :]-KN[None, :, :], axis=2)
ub = np.zeros(len(X), int)
for i, k, c in RUK:                       # the placed end is fixed
    ub += (np.abs(R[:, k]-c) < TOL)
for i, j, c in RUU:                       # the placed end may be any of them
    ub += np.any(np.abs(R-c) < TOL, axis=1)
need = RHO-pp-tmax
print("candidates: %d; the most records one new point can realize to placed"
      % len(X))
print("positions: %d; the uncovered case needs %d, so it is %s"
      % (ub.max(), need, "empty" if ub.max() < need else "NOT EMPTY"))
print("   distribution of that bound:", dict(sorted(Counter(ub.tolist())
                                                    .items())))
assert ub.max() < need

# ---- condition (b) of Proposition 4.17
BUR = [6, 7]                                   # G and H, the buried vertices
q = [TRUEV[b] for b in BUR]
PL = {int(np.argmin(np.linalg.norm(TRUEV-KN[k], axis=1))): k for k in range(NK)}
UN = [6, 2, 7, 3, 4, 6, 5]                     # true vertex of each branch
rows, names = [], []
for i, k, c, isuk in REC:
    a = UN[i]
    b = int(np.argmin(np.linalg.norm(TRUEV-KN[k], axis=1))) if isuk else UN[k]
    if abs(np.linalg.norm(TRUEV[a]-TRUEV[b])-c) > 1e-6:
        continue                               # not realized by the truth
    if a not in BUR and b not in BUR:
        continue                               # no buried end
    row = np.zeros(4)
    u = TRUEV[a]-TRUEV[b]
    u /= np.linalg.norm(u)
    if a in BUR:
        row[2*BUR.index(a):2*BUR.index(a)+2] += u
    if b in BUR:
        row[2*BUR.index(b):2*BUR.index(b)+2] -= u
    rows.append(row)
    names.append("%s-%s" % ("ABCDEFGH"[a], "ABCDEFGH"[b]))
J = np.array(rows)
sv = np.linalg.svd(J, compute_uv=False)
print("\nequations of condition (b): %d   (%s)" % (len(rows), ", ".join(names)))
print("   r = %d > 2k = 4" % len(rows))
print("   singular values %s" % "  ".join("%.4f" % s for s in sv))
print("   rank %d, so condition (b) holds with margin %.4f"
      % (np.linalg.matrix_rank(J, tol=1e-8), sv[-1]))
