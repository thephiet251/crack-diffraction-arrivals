"""The records of C_E: the chain sums of the lemma on record lengths, the
count of true and spurious records, and the distance of C_E from the
exceptional set N.  Expected: 37 records, 21 true, 16 spurious, margin 9.5e-3."""
import itertools
from collections import Counter
import numpy as np
from crack_spiral import CRACK_E, NAMES_E
from sectors_exact import prep, chains
PR = prep(CRACK_E)
V = np.array(CRACK_E["verts"])
z = np.load("data/data_E.npz")
xs = z["xs"]
dist = lambda i, j: float(np.linalg.norm(V[i]-V[j]))
rows = [chains(x, CRACK_E, PR) for x in xs]
keys = sorted(rows[0][1])
K, M = len(keys), len(xs)
D = np.array([[a[k][0] for k in keys] for _, a in rows])
L = np.array([[a[k][1] for k in keys] for _, a in rows])
name = lambda k: "%s^%d" % (NAMES_E[k[0]], k[1])
edges = lambda ch: Counter(tuple(sorted((p[0], q[0]))) for p, q in zip(ch, ch[1:]))
rec = {}
for a, b in itertools.permutations(range(K), 2):
    phi = D[:, a]-D[:, b]
    ok = (L[:, a] == L[:, b]+1) & (np.abs(np.roll(phi, -1)-phi) < 1e-9)
    for i in np.where(ok)[0]:
        c = round(float(phi[i]), 8)
        if c > 0 and (a, b, c) not in rec:
            ea, eb = edges(rows[i][0][keys[a]]), edges(rows[i][0][keys[b]])
            rec[a, b, c] = {e: ea[e]-eb[e] for e in set(ea) | set(eb) if ea[e] != eb[e]}
true, margin = 0, np.inf
for (a, b, c), n in rec.items():
    assert abs(sum(m*dist(*e) for e, m in n.items())-c) < 1e-6
    true += n == {tuple(sorted((keys[a][0], keys[b][0]))): 1}
    for e in itertools.combinations(range(len(V)), 2):
        if n != {e: 1}:
            margin = min(margin, abs(c-dist(*e)))
    if max(map(abs, n.values())) > 1:
        print("coefficient 2:", name(keys[a]), name(keys[b]),
              {NAMES_E[i]+NAMES_E[j]: m for (i, j), m in n.items()})
print("records %d, true %d, spurious %d" % (len(rec), true, len(rec)-true))
print("distance from the exceptional set: %.2e" % margin)
