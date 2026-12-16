"""Separation of the arrival branches from the unordered graded data.

At each boundary sample the data is a finite set of pairs (time, order), and
nothing says which point of C-hat produced which pair.  Sorting the times at
each sample is free and gives a family of continuous slot functions, the
b-th smallest arrival; the slots follow the branches everywhere except where
two branches meet, and there the question is whether they cross or touch and
separate again.  Assumption 2.10 is exactly what settles it: two branches
agreeing at a point of a regular arc are distinct analytic functions there,
so their continuations from one side decide which is which on the other, and
the assumption also forbids a meeting at a point where a branch stops being
analytic, where no continuation would be available.

The implementation follows that.  Meetings are detected as local minima of
the gap between consecutive slots.  At a meeting the orders decide when they
differ, since they are integers and are read exactly.  Otherwise each slot is
extrapolated from a window on the left and the two possible continuations are
compared on a window on the right.  No model of the branches is used beyond
their smoothness away from the meeting.
"""
import numpy as np


def _fit_predict(y, tfit, tpred, deg):
    deg = min(deg, max(0, len(tfit)-2))
    return np.polyval(np.polyfit(tfit, y, deg), tpred)


def separate(D, LAB, tau=None, W=30, gap=3, deg=2, MARGIN=1.0, SM=5,
             noise=0.0, step=0.03):
    """Return trk with trk[i, b] = the slot held by branch b at sample i."""
    M, K = D.shape
    order = np.argsort(D, axis=1)
    V = np.take_along_axis(D, order, axis=1)          # slot values, sorted
    L = np.take_along_axis(LAB, order, axis=1)        # slot orders
    if tau is None:
        tau = 0.3*float(np.median(np.diff(V, axis=1)))

    # Meetings are the local minima of the gap between consecutive slots.  The
    # threshold is generous and only excludes slots that stay far apart; a
    # meeting at which the branches do not in fact cross is decided as such by
    # the test below, so nothing is lost by admitting too many.
    events = []
    for b in range(K-1):
        g = V[:, b+1]-V[:, b]
        gs = g
        last = -10**6
        for i in range(2, M-2):
            if gs[i] >= tau:
                continue
            if gs[i] <= gs[i-1] and gs[i] <= gs[i+1] and \
               gs[i] <= gs[i-2] and gs[i] <= gs[i+2]:
                if i-last < gap:
                    continue
                events.append((b, i)); last = i
    events.sort(key=lambda e: e[1])

    # The fits use slot values smoothed over a few samples: the noise is
    # divided by the square root of the width while the branch, being smooth
    # away from a meeting, is hardly moved.
    ker = np.ones(SM)/SM
    VS = np.array([np.convolve(np.r_[V[-SM:, b], V[:, b], V[:SM, b]], ker,
                               mode="same")[SM:SM+M] for b in range(K)]).T

    # The boundary is a closed curve, so the windows wrap; without this a
    # meeting near the start or the end of the sampling has a window too short
    # to continue through and is decided wrongly.
    def win(c0, c1):
        return np.arange(c0, c1) % M

    swap_at, conf = {}, {}
    for b, i in events:
        iA = win(i-W, i-gap)
        iB = win(i+gap, i+W)
        # the orders decide when they are constant and different on both sides
        lA = (L[iA, b], L[iA, b+1])
        lB = (L[iB, b], L[iB, b+1])
        if (np.ptp(lA[0]) == 0 and np.ptp(lA[1]) == 0 and lA[0][0] != lA[1][0]
                and np.ptp(lB[0]) == 0 and np.ptp(lB[1]) == 0
                and lB[0][0] != lB[1][0]):
            swap_at[(b, i)] = bool(lB[0][0] != lA[0][0])
            conf[(b, i)] = np.inf          # the orders are exact
            continue
        # Each hypothesis joins a left piece to a right piece; the one that
        # continues analytically is the one whose two joined sequences are
        # better fitted by a single polynomial.  Fitting across the meeting is
        # an interpolation and is far better conditioned than extrapolating
        # from one side, which is what makes the test usable under noise.
        # A meeting at which the branches really cross drives the gap to zero
        # between two samples, so its smallest raw gap is at most the distance
        # the arrivals move in one step plus the noise.  A meeting whose gap
        # stays above that never crossed, and is kept without a test; this is
        # what keeps the spurious meetings that noise creates from being
        # decided by a comparison that is nearly tied.
        gmin = np.min(V[win(i-2, i+3), b+1]-V[win(i-2, i+3), b])
        if gmin > step + 3*noise:
            swap_at[(b, i)] = False
            conf[(b, i)] = np.inf
            continue

        tA = np.arange(i-W, i-gap, dtype=float)
        tB = np.arange(i+gap, i+W, dtype=float)
        t = np.concatenate([tA, tB])

        pb = _fit_predict(VS[iA, b], tA, tB, deg)
        pb1 = _fit_predict(VS[iA, b+1], tA, tB, deg)
        keep = np.sum((VS[iB, b]-pb)**2) + np.sum((VS[iB, b+1]-pb1)**2)
        swp = np.sum((VS[iB, b]-pb1)**2) + np.sum((VS[iB, b+1]-pb)**2)
        swap_at[(b, i)] = bool(swp < MARGIN*keep)
        conf[(b, i)] = abs(np.log((swp+1e-30)/(keep+1e-30)))

    # The boundary is closed, so composing the swaps once around must give the
    # identity.  When it does not, at least one meeting was decided wrongly,
    # and the least confident decisions are the candidates: the smallest set
    # of them whose reversal restores the identity is taken.  A decision made
    # by the orders is never reversed, those being exact.
    def total(sw):
        p = np.arange(K)
        for b, i in events:
            if sw[(b, i)]:
                p[[b, b+1]] = p[[b+1, b]]
        return p

    if not np.array_equal(total(swap_at), np.arange(K)):
        cand = sorted((e for e in events if np.isfinite(conf[e])),
                      key=lambda e: conf[e])[:12]
        found = None
        from itertools import combinations
        for r in (1, 2, 3):
            for sub in combinations(cand, r):
                trial = dict(swap_at)
                for e in sub:
                    trial[e] = not trial[e]
                if np.array_equal(total(trial), np.arange(K)):
                    sc = sum(conf[e] for e in sub)
                    if found is None or sc < found[0]:
                        found = (sc, trial)
            if found:
                break
        if found:
            swap_at = found[1]

    # a branch keeps its slot until a meeting it takes part in says otherwise
    trk = np.zeros((M, K), int)
    cur = np.arange(K)                 # cur[b] = slot of branch b
    inv = np.arange(K)                 # inv[s] = branch in slot s
    ptr = 0
    for i in range(M):
        while ptr < len(events) and events[ptr][1] == i:
            b, _ = events[ptr]
            if swap_at[(b, i)]:
                x, y = inv[b], inv[b+1]
                inv[b], inv[b+1] = y, x
                cur[x], cur[y] = b+1, b
            ptr += 1
        trk[i] = cur
    return trk, V, L, events, swap_at
