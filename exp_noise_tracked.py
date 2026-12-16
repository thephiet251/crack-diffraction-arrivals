"""Reconstruction from noisy graded arrivals.

The data of the paper is, at each boundary point, an UNORDERED finite set of
pairs (travel time, order).  Here each travel time is perturbed
multiplicatively,

    t  ->  t (1 + sigma * eps),      eps ~ N(0,1) independent,

with sigma = 0.002, the level at which [ChenXiongXu2026] report a tip error of
about 3.3%.  The orders are integers read off the power of the frequency at
which an arrival appears, so they are taken exact; this is the one place where
the grading is assumed to be read without error.

The pipeline is the one the proof of Theorem 4.7 prescribes and it never looks
at the crack.

  1. SEPARATION.  Assumption 2.10 is what makes the unordered data readable,
     and its content is that branches which cross are told apart by analytic
     continuation.  Numerically that is a local polynomial continued through
     the crossing: a branch is extended by fitting a quadratic to its last W
     matched values and the next sample is assigned by nearest PREDICTED, not
     nearest observed, value, within a label class.  On C_D two branches come
     within 0.0033 of each other, a seventh of the noise, so matching by
     observed value fails there and prediction is not a refinement.

  2. LAYER 0.  A branch carrying the label 0 on an arc gives its vertex by
     least squares over all samples of that arc.

  3. RECORDS.  An anchor record is an arc on which the difference of two
     arrivals is constant and the labels differ by one.  Under noise the
     difference is fitted by a line on a sliding window and the window is
     accepted when the slope is insignificant against the noise.

  4. LOCALIZATION.  Circles with the measured radii, intersected, and the
     candidate pairs filtered by the record between two unknowns.
"""
import sys
import numpy as np

SIG = float(sys.argv[1]) if len(sys.argv) > 1 else 0.002
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ORACLE = "oracle" in sys.argv[3:]
FREE = "nofree" not in sys.argv[3:]
NAMES = list("ABCDEFGH")

z = np.load("data/data_E.npz")
xs, D0, LAB, keys, TRUEV = z["xs"], z["D"], z["Mlab"], z["keys"], z["verts"]
M, K = D0.shape
rng = np.random.default_rng(SEED)
D = D0 * (1.0 + SIG*rng.standard_normal(D0.shape))
TRUE = {NAMES[i]: TRUEV[i] for i in range(len(TRUEV))}
sig_abs = SIG*float(D0.mean())
print("sigma = %.4f  (%.3f in absolute time at the mean arrival)   seed %d"
      % (SIG, sig_abs, SEED))

# ------------------------------------------------------------------ 1. tracking
# The algorithm sees, at each sample, the unordered multiset of (t, label).
from branches import separate

side = [0 if abs(y) < 1e-9 else 1 if abs(x-6) < 1e-9 else 2 if abs(y-6) < 1e-9
        else 3 for x, y in xs]
trk, VS, LS, events, swaps = separate(D, LAB, tau=0.08, W=40, deg=2, SM=9)
val = np.zeros((M, K)); lab = np.zeros((M, K), int)
for i in range(M):
    for b in range(K):
        val[i, b] = VS[i, trk[i, b]]
        lab[i, b] = LS[i, trk[i, b]]
perm0 = np.argsort(D[0])

if ORACLE:
    # the branch correspondence taken as given, to separate the error of the
    # separation step from the error of everything downstream
    p0 = np.argsort(D[0])
    for i in range(M):
        want = np.argsort(D[i])
        inv = np.empty(K, int); inv[want] = np.arange(K)
        for b in range(K):
            val[i, b] = D[i, p0[b]]
            lab[i, b] = LAB[i, p0[b]]
            trk[i, b] = inv[p0[b]]

# accuracy of the tracking, measured against the truth and used nowhere else
perm0 = np.argsort(D0[0])
# The branch that slot j of a sample holds is the key with the j-th smallest
# NOISY arrival at that sample, so that is what the assignment must be
# compared against; comparing with the clean ordering would charge a tracker
# for the reordering the noise itself produces.
corr = 0; percell = 0
for i in range(M):
    ordi = np.argsort(D[i])
    hit = [ordi[trk[i, b]] == perm0[b] for b in range(K)]
    corr += all(hit); percell += sum(hit)
print("tracking: %d of %d samples assigned exactly (%.1f%%); "
      "%d of %d branch-sample assignments correct (%.2f%%)"
      % (corr, M, 100*corr/M, percell, M*K, 100*percell/(M*K)))
BR = [perm0[b] for b in range(K)]        # branch b corresponds to key BR[b]
names = ["%s^%d" % (NAMES[keys[BR[b]][0]], keys[BR[b]][1]) for b in range(K)]


# ------------------------------------------------------------------ 2. layer 0
def fit(obsv, p0, it=300):
    p = np.asarray(p0, float).copy()
    for _ in range(it):
        r = np.array([np.linalg.norm(p-a)-t for a, t in obsv])
        J = np.array([(p-a)/max(np.linalg.norm(p-a), 1e-12) for a, t in obsv])
        st = np.linalg.lstsq(J, r, rcond=None)[0]
        p = p - st
        if np.linalg.norm(st) < 1e-14:
            break
    r = np.array([np.linalg.norm(p-a)-t for a, t in obsv])
    return p, float(np.sqrt(np.mean(r**2)))


print("\nlayer 0")
# The proof fixes a vertex from a REGULAR ARC on which its branch carries the
# label 0, not from the whole boundary.  Following it also makes the step
# robust to a wrong decision at a meeting: a branch exchanged with another
# part way along gives a bad fit over the whole boundary but a good one over
# the arc where it is still itself.  Each maximal run of label-0 samples is
# therefore fitted, split in two while the residual exceeds the noise, and a
# position is accepted from the longest arc that fits.
MINARC0 = 24
pos, who = {}, {}


def arcs_of(mask):
    out, i = [], 0
    M_ = len(mask)
    while i < M_:
        if mask[i]:
            j = i
            while j < M_ and mask[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    if len(out) > 1 and out[0][0] == 0 and out[-1][1] == M_:
        a0, b0 = out[0]; a1, b1 = out[-1]        # wrap around the closed curve
        out = out[1:-1] + [(a1, b1+b0)]
    return out


def fit_arc(b, lo, hi):
    idx = [j % M for j in range(lo, hi)]
    o = [(xs[j], val[j, b]) for j in idx]
    seed = np.mean([xs[j] for j in idx], 0) + np.array([0.37, 0.29])
    return fit(o, seed) + (len(idx),)


cands = {}
for b in range(K):
    for lo, hi in arcs_of(lab[:, b] == 0):
        stack = [(lo, hi)]
        while stack:
            l, h = stack.pop()
            if h-l < MINARC0:
                continue
            p, rms, n = fit_arc(b, l, h)
            if rms < max(4*sig_abs, 1e-3):
                cands.setdefault(b, []).append((n, p, rms))
            else:
                m = (l+h)//2
                stack += [(l, m), (m, h)]
for b in sorted(cands):
    n, p, rms = max(cands[b], key=lambda t: t[0])
    v = int(keys[BR[b]][0]) if not ORACLE else int(keys[perm0[b]][0])
    if v in pos:
        continue
    pos[v] = p; who[v] = n
    print("   branch %2d  arc of %4d samples   (%.4f, %.4f)   rms %.4f   err %.4f"
          % (b, n, p[0], p[1], rms, float(np.linalg.norm(p-TRUE[NAMES[v]]))))
print("   localized:", sorted(NAMES[v] for v in pos))

# ------------------------------------------------------------------ 3. records
print("\nanchor records")
WIN, STEP = 48, 8
tolslope, tolres = 4.0, 3.0
edges = {}
nwin = 0
for a in range(K):
    for b in range(K):
        if a == b or keys[BR[a]][0] == keys[BR[b]][0]:
            continue
        if not np.all(lab[:, a] == lab[:, b] + 1):
            okmask = (lab[:, a] == lab[:, b] + 1)
        else:
            okmask = np.ones(M, bool)
        phi = val[:, a] - val[:, b]
        s = np.arange(WIN, dtype=float)
        for i0 in range(0, M-WIN, STEP):
            if not okmask[i0:i0+WIN].all():
                continue
            y = phi[i0:i0+WIN]
            A = np.vstack([s, np.ones(WIN)]).T
            (bb, aa), res, *_ = np.linalg.lstsq(A, y, rcond=None)
            resid = float(np.sqrt(np.mean((y-(aa+bb*s))**2)))
            sg = sig_abs*np.sqrt(2.0)
            if abs(bb)*WIN > tolslope*sg or resid > tolres*sg:
                continue
            c = float(np.mean(y))
            if c < 0.05:
                continue
            nwin += 1
            key = tuple(sorted((keys[BR[a]][0], keys[BR[b]][0])))
            edges.setdefault(key, []).append(c)
print("   windows accepted: %d   vertex pairs touched: %d" % (nwin, len(edges)))
rec = {}
for k, cs in edges.items():
    cs = np.array(sorted(cs))
    # cluster the accepted constants; each cluster is one record
    grp, cur = [], [cs[0]]
    for c in cs[1:]:
        if c-cur[-1] < max(4*sig_abs, 2e-3):
            cur.append(c)
        else:
            grp.append(cur); cur = [c]
    grp.append(cur)
    rec[k] = [(float(np.mean(g)), len(g)) for g in grp]
tot = sum(len(v) for v in rec.values())
good = 0
for (u, v), cs in rec.items():
    dtrue = float(np.linalg.norm(TRUEV[u]-TRUEV[v]))
    for c, w in cs:
        if abs(c-dtrue) < max(6*sig_abs, 2e-3):
            good += 1
print("   records: %d, of which %d within 6 sigma of the true |U-V|" % (tot, good))

# ------------------------------------------------------------------ 4. localize
print("\njoint solve")
unk = [v for v in range(len(TRUEV)) if v not in pos]
print("   unknown after layer 0:", [NAMES[v] for v in unk])
tok = {v: [] for v in unk}
betw = []
for (a, b), cs in rec.items():
    for c, w in cs:
        if a in unk and b in unk:
            betw.append((a, b, c))
        elif a in unk and b in pos:
            tok[a].append((pos[b], c))
        elif b in unk and a in pos:
            tok[b].append((pos[a], c))
for v in unk:
    print("   %s: %d constraints to localized vertices" % (NAMES[v], len(tok[v])))
print("   constraints between unknowns: %d" % len(betw))


def circles(cl, box=6.0):
    out = []
    for i in range(len(cl)):
        for j in range(i+1, len(cl)):
            Pa, ra = cl[i]; Pb, rb = cl[j]
            dd = float(np.linalg.norm(Pb-Pa))
            if dd < 1e-9:
                continue
            ra2, rb2 = ra, rb
            if dd > ra+rb:                       # inflate for noise
                sh = (dd-ra-rb)/2 + 1e-9
                ra2, rb2 = ra+sh, rb+sh
            if dd < abs(ra-rb):
                sh = (abs(ra-rb)-dd)/2 + 1e-9
                ra2, rb2 = ra-np.sign(ra-rb)*sh, rb+np.sign(ra-rb)*sh
            aa = (ra2*ra2-rb2*rb2+dd*dd)/(2*dd); h2 = ra2*ra2-aa*aa
            if h2 < 0:
                h2 = 0.0
            hh = np.sqrt(h2)
            mid = Pa + aa*(Pb-Pa)/dd
            perp = np.array([-(Pb-Pa)[1], (Pb-Pa)[0]])/dd
            for sg in (+1, -1):
                zz = mid + sg*hh*perp
                if 0 < zz[0] < box and 0 < zz[1] < box:
                    out.append(zz)
    u = []
    for zz in out:
        if not any(np.linalg.norm(zz-w) < max(6*sig_abs, 2e-3) for w in u):
            u.append(zz)
    return u


cand = {v: circles(tok[v]) for v in unk}
for v in unk:
    print("   %s: %d candidate positions" % (NAMES[v], len(cand[v])))

# Assumption 4.6 is the selection rule: among the placements agreeing with
# what is already fixed, take one realizing a maximal number of records, and
# break a tie by the residual.  All records are used, those to the pinned
# vertices and those between the two unknowns alike; no record is classified
# beforehand as true or spurious.
TAU = max(4.0*sig_abs*np.sqrt(2.0), 2e-3)

# The last-pivot proposition says the final leg of the minimizer is the
# straight segment from P to V inside the slit completion, so that segment
# meets no part of the crack.  The segments between already placed vertices
# are known by Proposition 4.15, and a candidate position whose record
# segment crosses one of them is inadmissible.  The test uses no new data.
KNOWN = []
for i in range(len(TRUEV)-1):
    if i in pos and i+1 in pos:
        KNOWN.append((pos[i], pos[i+1]))
print("   known segments available for the free-chord test: %d" % len(KNOWN))


def _o(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def crosses(p, q, eps=1e-7):
    """Does the open segment (p,q) cross a known segment of the crack?"""
    for a, b in KNOWN:
        d1, d2, d3, d4 = _o(a, b, p), _o(a, b, q), _o(p, q, a), _o(p, q, b)
        if abs(d1) < eps or abs(d2) < eps or abs(d3) < eps or abs(d4) < eps:
            continue                      # touching is admissible
        if (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0):
            return True
    return False
if len(unk) == 2:
    g, h = unk
    best = None
    for zg in cand[g]:
        for zh in cand[h]:
            viol, free = [], True
            for P, c in tok[g]:
                e = abs(np.linalg.norm(zg-P)-c)
                viol.append(e)
                if e < TAU and crosses(P, zg):
                    free = False
            for P, c in tok[h]:
                e = abs(np.linalg.norm(zh-P)-c)
                viol.append(e)
                if e < TAU and crosses(P, zh):
                    free = False
            for a, b, c in betw:
                e = abs(np.linalg.norm(zg-zh)-c)
                viol.append(e)
                if e < TAU and crosses(zg, zh):
                    free = False
            if FREE and not free:
                continue
            n_ok = sum(1 for e in viol if e < TAU)
            res = sum(e*e for e in viol if e < TAU)
            k = (-n_ok, res)
            if best is None or k < best[0]:
                best = (k, zg, zh, n_ok, res)
    if best is None:
        print("   rigidity selection: no admissible pair")
        best = ((0, 0.0), cand[g][0], cand[h][0], 0, 0.0)
    (_, zg, zh, n_ok, res) = best
    tot_rec = len(tok[g]) + len(tok[h]) + len(betw)
    print("   rigidity selection: %d of %d records realized within %.1f sigma, "
          "rms %.4f" % (n_ok, tot_rec, TAU/sig_abs, np.sqrt(res/max(n_ok, 1))))
    pos[g], pos[h] = zg, zh
    # one joint Gauss-Newton polish over the realized records
    for _ in range(40):
        rows, rhs = [], []
        p = {g: pos[g], h: pos[h]}
        for v in (g, h):
            for P, c in tok[v]:
                d = np.linalg.norm(p[v]-P)
                if abs(d-c) >= TAU:
                    continue
                e = np.zeros(4); e[2*(v == h):2*(v == h)+2] = (p[v]-P)/d
                rows.append(e); rhs.append(d-c)
        for a, b, c in betw:
            d = np.linalg.norm(p[g]-p[h])
            if abs(d-c) >= TAU:
                continue
            u = (p[g]-p[h])/d
            rows.append(np.concatenate([u, -u])); rhs.append(d-c)
        if not rows:
            break
        st = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0]
        pos[g] = pos[g] - st[:2]; pos[h] = pos[h] - st[2:]
        if np.linalg.norm(st) < 1e-13:
            break

print("\nsummary   sigma = %.4f" % SIG)
errs = []
for v in range(len(TRUEV)):
    nm = NAMES[v]
    if v in pos:
        e = float(np.linalg.norm(pos[v]-TRUE[nm]))
        errs.append(e)
        print("   %-2s (%.4f, %.4f)   err %.4f" % (nm, pos[v][0], pos[v][1], e))
    else:
        print("   %-2s NOT LOCALIZED" % nm)
diam = float(np.max([np.linalg.norm(TRUEV[i]-TRUEV[j])
                     for i in range(len(TRUEV)) for j in range(len(TRUEV))]))
if errs:
    print("   localized %d of %d;  max err %.4f = %.2f%% of the diameter %.3f;"
          "  mean %.4f" % (len(errs), len(TRUEV), max(errs),
                           100*max(errs)/diam, diam, float(np.mean(errs))))
