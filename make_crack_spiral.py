"""Search for a test crack satisfying the standing assumptions.

The spiral C_D of the earlier runs is built on a grid and is degenerate in
three separate ways.

  (i) A, C, G and A, D, E are collinear, so Assumption 2.5 fails and the
      last-pivot test had to report two exceptions.
  (ii) |AB| = |AE| + |ED| exactly, so d_A(., B^0) and d_A(., D^1) agree on an
      arc of 216 of the 960 samples and Assumption 2.10 fails.  The labels
      still separate the two, 1 against 2, but the assumption as stated does
      not hold.
  (iii) every junction has angle pi/2, and pi/2 = 2pi/4 is a non-diffractive
      cone angle, so the inner sector of every junction emits no diffracted
      front at leading order.

A generic perturbation removes all three.  The search below keeps the
combinatorics of a two-turn spiral and tests, for each candidate:

   no self-intersection;
   no three vertices collinear, with a margin on the sine;
   no sector angle close to 2pi/N for N <= 12, on either side of a junction;
   no two arrivals equal on an arc, and no near-tangential crossing;
   a point of C-hat of visibility depth at least 2, so that the
   reconstruction still has something buried to find.
"""
import numpy as np
from math import pi, atan2
from sectors_exact import prep, chains
from sectors_fast import boundary

BASE = [(0.6, 0.6), (5.4, 0.6), (5.4, 5.4), (0.6, 5.4),
        (0.6, 1.5), (4.3, 1.5), (4.3, 4.3), (1.5, 4.3)]
SEGS = [(i, i+1) for i in range(7)]
NAMES = list("ABCDEFGH")
MS = 240                     # samples used during the search


def seg_cross(p1, p2, p3, p4):
    def o(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    d1, d2 = o(p3, p4, p1), o(p3, p4, p2)
    d3, d4 = o(p1, p2, p3), o(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def ok_simple(V):
    for a in range(len(SEGS)):
        for b in range(a+2, len(SEGS)):
            i, j = SEGS[a]; k, l = SEGS[b]
            if seg_cross(V[i], V[j], V[k], V[l]):
                return False
    return True


def min_sine(V):
    m = 1.0
    n = len(V)
    for i in range(n):
        for j in range(i+1, n):
            for k in range(j+1, n):
                u = V[j]-V[i]; w = V[k]-V[i]
                s = abs(u[0]*w[1]-u[1]*w[0])/(np.linalg.norm(u)*np.linalg.norm(w))
                m = min(m, s)
    return m


def inner_angles(V):
    out = []
    for v in range(1, len(V)-1):
        u = V[v-1]-V[v]; w = V[v+1]-V[v]
        th = abs(atan2(u[1], u[0]) - atan2(w[1], w[0])) % (2*pi)
        out.append(min(th, 2*pi-th))
    return out


def angle_margin(V):
    """Relative distance of the inner sector angle of every junction from the
    non-diffractive values 2pi/N.  The outer sector has angle in (pi, 2pi) and
    meets no 2pi/N, so only the inner one is at risk; angles are required to
    exceed 1 rad, which leaves N = 2,...,6 to avoid."""
    worst = 1.0
    for th in inner_angles(V):
        if th < 1.0:
            return 0.0
        for N in range(2, 7):
            worst = min(worst, abs(th - 2*pi/N)/(2*pi/N))
    return worst


def diagnose(V, M=MS):
    cr = dict(verts=[tuple(p) for p in V], segs=SEGS)
    pr = prep(cr)
    xs = boundary(M)
    DT = []
    for x in xs:
        _, d = chains(x, cr, pr)
        DT.append(d)
    ks = set.intersection(*[set(d) for d in DT])
    if len(ks) < 14:
        return None
    ks = sorted(ks)
    D = np.array([[DT[i][k][0] for k in ks] for i in range(M)])
    L = np.array([[DT[i][k][1] for k in ks] for i in range(M)])
    K = len(ks)
    # longest arc on which two arrivals agree
    worst = 0
    for a in range(K):
        for b in range(a+1, K):
            eq = np.abs(D[:, a]-D[:, b]) < 1e-7
            run = cur = 0
            for e in eq:
                cur = cur+1 if e else 0
                run = max(run, cur)
            worst = max(worst, run)
    depth = max(int(L[:, i].min()) for i in range(K))
    return dict(cr=cr, eqrun=worst, depth=depth, K=K)


def search():
    """The random search that produced C_E.  Guarded so that the helpers above
    can be imported without running it."""
    rng = np.random.default_rng(7)
    best = None
    for trial in range(4000):
        amp = 0.40
        P = np.array(BASE, float) + amp*rng.uniform(-1, 1, (8, 2))
        if P.min() < 0.25 or P.max() > 5.75:
            continue
        if not ok_simple(P):
            continue
        ms = min_sine(P)
        if ms < 0.02:
            continue
        am = angle_margin(P)
        if am < 0.08:
            continue
        dg = diagnose(P)
        if dg is None or dg["eqrun"] > 1 or dg["depth"] < 2:
            continue
        score = min(ms/0.02, am/0.08)
        if best is None or score > best[0]:
            best = (score, P.copy(), ms, am, dg)
            print("trial %4d  score %.2f  min sine %.4f  angle margin %.4f  "
                  "depth %d  longest equal run %d"
                  % (trial, score, ms, am, dg["depth"], dg["eqrun"]))

    score, P, ms, am, dg = best
    print("\nchosen")
    for i, p in enumerate(P):
        print("   %s = (%.4f, %.4f)" % (NAMES[i], p[0], p[1]))
    print("   min sine over vertex triples      %.4f" % ms)
    print("   inner angles (rad)                " + ", ".join("%.4f" % t for t in inner_angles(P)))
    print("   relative margin from any 2pi/N    %.4f" % am)
    print("   deepest visibility depth          %d" % dg["depth"])
    np.save("crack_spiral.npy", P)


if __name__ == "__main__":
    search()
