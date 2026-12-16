"""The last-pivot proposition, retested on sector-resolved arrivals.

The earlier run of this test used solver_dijkstra, which admits paths that
cross the crack at a junction, so its 45/45 agreement has to be discarded and
the test redone.  Everything here runs on sectors_exact, validated by hand in
test_sectors_exact.py.

For two points V^s, P^t of C-hat put phi = d_A(., V^s) - d_A(., P^t) and look
at the maximal arcs on which phi is exactly constant.  On such an arc the
proposition asserts, when P is a pivot of the minimizer to V^s entered in t:

    phi == d_A(P^t, V^s)                                        (the identity)
    P is the last pivot  <=>  m(.,V^s) = m(.,P^t) + 1           (i) <=> (ii)
    P is the last pivot  <=>  the final leg is the segment PV    (i) <=> (iii)

d_A(P^t, V^s) is read off the chain itself: a sub-path of a minimizer is a
minimizer, so the length of the chain from P^t onwards is that distance.  The
test therefore also checks the restriction lemma.
"""
import numpy as np
from crack_spiral import CRACK_E as CRACK_D, NAMES_E as NAMES_D
from sectors_exact import prep, chains
from sectors_fast import boundary

M = 960
EXACT = 1e-9
MINARC = 8

pr = prep(CRACK_D)
V, S, secs, nbr = pr
xs = boundary(M)

CH, DT = [], []
for x in xs:
    ch, d = chains(x, CRACK_D, pr)
    CH.append(ch); DT.append(d)

keys = sorted(set.intersection(*[set(d) for d in DT]))
K = len(keys)
Dm = np.array([[DT[i][k][0] for k in keys] for i in range(M)])
Mm = np.array([[DT[i][k][1] for k in keys] for i in range(M)])
print("points of C-hat tracked:", K, "  boundary samples:", M)


def tag(k):
    return "%s^%d" % (NAMES_D[k[0]], k[1])


rows = []
for a in range(K):
    for b in range(K):
        if a == b:
            continue
        diff = Dm[:, a] - Dm[:, b]
        i = 0
        while i < M:
            c0, k = diff[i], i
            while k < M and abs(diff[k]-c0) < EXACT:
                k += 1
            if k-i >= MINARC:
                mid = (i+k)//2
                chV = CH[mid].get(keys[a], [])
                chP = CH[mid].get(keys[b], [])
                Pin = keys[b] in chV[:-1]            # P^t a pivot of V's chain
                Vin = keys[a] in chP[:-1]
                last = (len(chV) >= 2 and chV[-2] == keys[b])
                # remaining length along the chain from P^t to V^s
                rest = np.nan
                if Pin:
                    j = chV.index(keys[b])
                    pts = [V[v] for v, s in chV[j:]]
                    rest = float(sum(np.linalg.norm(pts[t+1]-pts[t])
                                     for t in range(len(pts)-1)))
                drop = bool(np.all(Mm[i:k, a] == Mm[i:k, b] + 1))
                eu = float(np.linalg.norm(V[keys[a][0]]-V[keys[b][0]]))
                rows.append(dict(V=keys[a], P=keys[b], c=c0, arc=k-i,
                                 pivot=Pin, revpivot=Vin, last=last,
                                 rest=rest, drop=drop, eu=eu))
            i = max(k, i+1)

print("arcs of exact constancy of at least %d samples: %d" % (MINARC, len(rows)))

piv = [r for r in rows if r["pivot"]]
non = [r for r in rows if not r["pivot"]]
print("   of these, P is a pivot of the chain to V: %d; it is not: %d"
      % (len(piv), len(non)))
print("   neither vertex a pivot of the other's chain: %d"
      % len([r for r in rows if not r["pivot"] and not r["revpivot"]]))

bad_id = [r for r in piv if not abs(r["c"]-r["rest"]) < 1e-9]
print("\n(identity)  phi == length of the chain from P onwards:"
      "  %d of %d agree, %d fail" % (len(piv)-len(bad_id), len(piv), len(bad_id)))

agree = sum(1 for r in piv if r["last"] == r["drop"])
print("(i)<=>(ii)  last pivot and label drop agree on %d of %d pivot arcs"
      % (agree, len(piv)))
print("            last but no drop: %d;  drop but not last: %d"
      % (sum(1 for r in piv if r["last"] and not r["drop"]),
         sum(1 for r in piv if r["drop"] and not r["last"])))

lastr = [r for r in piv if r["last"]]
print("(i)=>(iii)  of %d last-pivot arcs, phi == |P-V| on %d"
      % (len(lastr), sum(1 for r in lastr if abs(r["c"]-r["eu"]) < 1e-9)))
print("            arcs with phi == |P-V| but P not the last pivot: %d"
      % sum(1 for r in rows if not r["last"] and abs(r["c"]-r["eu"]) < 1e-9))

print("\n(spurious anchors, feeding Assumption 4.10)")
print("   of the %d arcs where P is NOT a pivot, the label drop holds on %d"
      % (len(non), sum(1 for r in non if r["drop"])))
print("   of those, phi == |P-V| as well on %d"
      % sum(1 for r in non if r["drop"] and abs(r["c"]-r["eu"]) < 1e-9))

print("\nthe deep points of C-hat in detail")
dep = {k: int(Mm[:, i].min()) for i, k in enumerate(keys)}
for k in sorted(keys, key=lambda z: -dep[z])[:4]:
    print("  %s (depth %d)" % (tag(k), dep[k]))
    sel = sorted([r for r in rows if r["V"] == k], key=lambda r: -r["arc"])[:8]
    for r in sel:
        lab = ("LAST" if r["last"] else ("pivot" if r["pivot"] else
               ("rev" if r["revpivot"] else "prefix")))
        print("     P=%-5s c=%8.4f  |PV|=%7.4f  chainrest=%8s  arc=%4d  "
              "drop=%-5s %s" % (tag(r["P"]), r["c"], r["eu"],
                                ("%.4f" % r["rest"]) if r["pivot"] else "-",
                                r["arc"], r["drop"], lab))
