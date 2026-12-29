"""The separation assumption at C_E: every point of the finite set F where a
pivot chain changes, and every meeting of two arrival branches.  About one minute.
Expected: 24 points of F, one end coincidence (B^0, B^1 at (0, 0.1937)),
least gap 2.37e-3 at the others; 36 meetings, 35 of them crossings."""
import itertools
import numpy as np
from crack_spiral import CRACK_E, NAMES_E
from sectors_exact import prep, chains
PR = prep(CRACK_E)


def bd(s):
    s %= 24
    k = int(s//6)
    t = s-6*k
    return np.array([(t, 0.), (6., t), (6-t, 6.), (0., 6-t)][k])


def ev(s):
    ch, a = chains(bd(s), CRACK_E, PR)
    return np.array([a[k][0] for k in KEYS]), [tuple(ch[k]) for k in KEYS]


KEYS = sorted(chains(bd(1.234), CRACK_E, PR)[1])
K, N = len(KEYS), 9600
name = lambda j: "%s^%d" % (NAMES_E[KEYS[j][0]], KEYS[j][1])
S = (np.arange(N)+0.5)*24/N
D, C = zip(*(ev(s) for s in S))
D = np.array(D)
F = [0., 6., 12., 18.]
for i in range(N):
    for b in range(K):
        if C[i][b] != C[(i+1) % N][b]:
            lo, hi = S[i], S[i]+24/N
            for _ in range(45):
                m = (lo+hi)/2
                if ev(m)[1][b] == C[i][b]:
                    lo = m
                else:
                    hi = m
            if not any(abs(lo-f) < 1e-7 for f in F):
                F.append(lo)
rows = []
for f in F:
    d = ev(f)[0]
    o = np.argsort(d)
    g = np.diff(d[o])
    q = int(np.argmin(g))
    rows.append((g[q], tuple(np.round(bd(f), 4)), name(o[q]), name(o[q+1])))
rows.sort(key=lambda r: r[0])
print("points of F: %d;  least gaps:" % len(F))
for r in rows[:4]:
    print("   %.3e  at (%.4f, %.4f)  between %s and %s" % (r[0], *r[1], r[2], r[3]))
n = sum(int(np.sum((D[:, a]-D[:, b])*np.roll(D[:, a]-D[:, b], -1) < 0))
        for a, b in itertools.combinations(range(K), 2))
print("meetings of two branches: %d" % n)
