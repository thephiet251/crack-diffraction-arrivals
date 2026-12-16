"""Separating the branches with the help of a few receivers.

The difficulty with one receiver is local and structural.  Two branches meet
where their arrival times agree, and there the data does not say which is
which: only the continuation decides, and when the noise is of the order of
the step between samples the continuation is not decisive either.

A second receiver removes it with no new principle.  With the source at x and
the receiver held at y, the arrival from V^s is d_A(x,V^s) + d_A(y,V^s), so
the branches are the same functions of x shifted by a constant depending on
the branch and on y.  Two branches that meet at x for one receiver meet, for
another, where their difference equals the difference of the two constants,
which is somewhere else; a pair ambiguous in one record is apart in the
others.

Deciding a meeting then needs no estimate of anything.  Let the pair be apart
in record j throughout a window around the meeting, so that the two slots
there hold the two branches without exchanging, and let g be the difference of
those two slot values.  Then g = phi + Delta up to a sign, phi being the
difference of the two branches and Delta the constant; and phi vanishes at the
meeting, so g(i) = Delta.  The branches cross exactly when phi changes sign,
that is when g - g(i) does, that is when g has no local extremum at i.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from branches import separate


def track_one(D, LAB, **kw):
    trk, V, L, ev, sw = separate(D, LAB, **kw)
    M, K = D.shape
    val = np.take_along_axis(V, trk, axis=1)
    return trk, V, L, ev, sw, val


def match_to_reference(val0, valj):
    """Match the tracks of one record to the reference by the constancy of
    their difference, which is exact when both tracks are right and robust to
    a wrong decision on a short stretch because a median is used."""
    K = val0.shape[1]
    C = np.empty((K, K))
    for b in range(K):
        d = valj-val0[:, [b]]
        med = np.median(d, axis=0)
        C[b] = np.median(np.abs(d-med), axis=0)
    r, c = linear_sum_assignment(C)
    perm = np.empty(K, int)
    perm[r] = c
    return perm


def denoise(Ds, LAB, **kw):
    """Average the records into one cleaner copy of the branches.

    Each record is tracked on its own; the tracks of one record differ from
    those of the reference by a constant per branch, so matching them is a
    question of which difference is constant, which a median decides robustly.
    Once matched, the records are independent noisy copies of the same
    functions and a median over them divides the noise by roughly the square
    root of their number.  Their meetings are at different places, so a track
    that is wrong in one record is outvoted by the others there.
    """
    recs = [track_one(D, LAB, **kw) for D in Ds]
    val0 = recs[0][5]
    M, K = val0.shape
    stack = [val0]
    labs = [recs[0][2] if False else None]
    L0 = np.take_along_axis(recs[0][2], recs[0][0], axis=1)
    labstack = [L0]
    for j in range(1, len(recs)):
        p = match_to_reference(val0, recs[j][5])
        vj = recs[j][5][:, p]
        cj = np.median(vj-val0, axis=0)
        stack.append(vj-cj[None, :])
        labstack.append(np.take_along_axis(recs[j][2], recs[j][0],
                                           axis=1)[:, p])
    F = np.median(np.stack(stack, axis=0), axis=0)
    Lm = np.median(np.stack(labstack, axis=0), axis=0).round().astype(int)
    # back to the unordered form the tracker expects
    o = np.argsort(F, axis=1)
    return np.take_along_axis(F, o, axis=1), np.take_along_axis(Lm, o, axis=1)


def separate_denoised(Ds, LAB, **kw):
    """Separate the reference record with the help of the others."""
    Dc, Lc = denoise(Ds, LAB, **kw)
    return separate(Dc, Lc, **kw) + (Dc, Lc)


def separate_multi(Ds, LAB, W=25, **kw):
    """Separate using several records; the first of them is the reference."""
    recs = [track_one(D, LAB, **kw) for D in Ds]
    trk0, V0, L0, ev0, sw0, val0 = recs[0]
    M, K = Ds[0].shape
    perms = [np.arange(K)] + [match_to_reference(val0, recs[j][5])
                              for j in range(1, len(recs))]

    # the meetings are between SLOTS; the branches sitting in them just
    # before the meeting are what the other records have to be asked about
    inv0 = np.empty((M, K), int)
    for i in range(M):
        inv0[i, trk0[i]] = np.arange(K)

    newsw = dict(sw0)
    decided = 0
    for (b, i) in ev0:
        lo, hi = max(0, i-W), min(M, i+W+1)
        # the branches must be read immediately before the meeting: the
        # meetings cluster, and a window away from it may already hold
        # a different pair
        ref = max(0, i-1)
        beta1, beta2 = inv0[ref, b], inv0[ref, b+1]
        best = None
        for j in range(1, len(recs)):
            Vj, trkj = recs[j][1], recs[j][0]
            c1, c2 = perms[j][beta1], perms[j][beta2]
            s1, s2 = trkj[lo:hi, c1], trkj[lo:hi, c2]
            a1, a2 = int(trkj[ref, c1]), int(trkj[ref, c2])
            if a1 == a2:
                continue
            if np.any(s1 != a1) or np.any(s2 != a2):
                continue                      # they exchange here too
            gap = float(np.min(np.abs(Vj[lo:hi, a1]-Vj[lo:hi, a2])))
            if best is None or gap > best[0]:
                best = (gap, j, a1, a2)
        if best is None:
            continue
        gap, j, a1, a2 = best
        Vj = recs[j][1]
        g = Vj[:, a1]-Vj[:, a2]
        w = max(4, W//2)
        left = float(np.median(g[max(0, i-W):max(1, i-w)]))-g[i]
        right = float(np.median(g[min(M-1, i+w):min(M, i+W)]))-g[i]
        # a difference that stays constant across the window carries no
        # information: that is the record relation, and it means the pair is
        # apart by a fixed amount rather than meeting
        span = float(np.max(g[lo:hi])-np.min(g[lo:hi]))
        if span < 1e-9 or max(abs(left), abs(right)) < 0.25*span:
            continue
        newsw[(b, i)] = bool(left*right < 0)
        decided += 1

    order = np.argsort(Ds[0], axis=1)
    V = np.take_along_axis(Ds[0], order, axis=1)
    L = np.take_along_axis(LAB, order, axis=1)
    trk = np.zeros((M, K), int)
    cur = np.arange(K)
    inv = np.arange(K)
    ptr = 0
    evs = sorted(ev0, key=lambda e: e[1])
    for i in range(M):
        while ptr < len(evs) and evs[ptr][1] == i:
            bb, _ = evs[ptr]
            if newsw[(bb, i)]:
                x, y = inv[bb], inv[bb+1]
                inv[bb], inv[bb+1] = y, x
                cur[x], cur[y] = bb+1, bb
            ptr += 1
        trk[i] = cur
    return trk, V, L, ev0, newsw, decided
