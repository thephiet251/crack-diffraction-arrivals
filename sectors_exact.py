"""Arrivals indexed by points of the slit completion, done properly.

sectors_fast.py assigned a grazing arrival to BOTH sectors adjacent to the
crack segment it arrives along.  That is wrong, and it was manufacturing the
coincidences that appeared to refute the separation assumption: a trajectory
running along the crack lies on ONE lip, and which lip it is on is inherited
from where it came from, not decided by the direction of its last leg.

Here the Dijkstra state is a point of C-hat, a pair (vertex, sector).  A leg
that runs along an incident segment e carries the side across e: the sectors
adjacent to e at its two endpoints correspond to the two sides of the line of
e, and the correspondence reverses, the direction of e being opposite at the
two ends.
"""
import heapq
import numpy as np
from math import atan2, pi
from diffraction import build, blocked, sectors, TOL

TWO = 2*pi


def prep(cr):
    V, S, nbrs = build(cr)
    secs = [sectors(V[i], nbrs[i]) for i in range(len(V))]
    nbr = {i: set() for i in range(len(V))}
    for a, b in cr["segs"]:
        nbr[a].add(b); nbr[b].add(a)
    return V, S, secs, nbr


def _pos(a):
    return a % TWO


def locate(secs_v, ang, tol=1e-9):
    """(interior sector index, or None) and the list of boundary-adjacent ones."""
    if len(secs_v) == 1:                      # a tip: one sector, the full circle
        return 0, []
    inter, bnd = None, []
    for i, (lo, w) in enumerate(secs_v):
        t = _pos(ang - lo)
        if t >= TWO - tol:          # ang just below lo: this is the boundary
            t = 0.0
        if t <= tol or abs(t - w) <= tol:
            bnd.append(i)
        elif t < w:
            inter = i
    return inter, sorted(set(bnd))


def start_sector(secs_v, ang, tol=1e-9):
    """The sector whose lo equals ang, i.e. the one counterclockwise from it."""
    for i, (lo, w) in enumerate(secs_v):
        t = _pos(ang - lo)
        if t <= tol or t >= TWO - tol:
            return i
    return None


def end_sector(secs_v, ang, tol=1e-9):
    """The sector whose lo+width equals ang, i.e. the one clockwise from it."""
    for i, (lo, w) in enumerate(secs_v):
        if abs(_pos(ang - lo) - w) <= tol:
            return i
    return None



def slide_targets(secs, u, v, V, s_at_u):
    """Sliding from u to v along the segment uv: which sectors at v may the
    path occupy on arrival?

    Away from a tip the answer is one sector, the one on the same side of the
    segment as the sector occupied at u; the direction of the segment is
    opposite at its two ends, so a start-sector becomes an end-sector and
    conversely.

    If u is a TIP the two lips of the segment join around it, so a path that
    reaches u may slide back along either side and both sectors adjacent to
    the segment at v are reached at the same cost.  This is the one mechanism
    by which two arrivals of the same vertex genuinely coincide."""
    a_uv = atan2(V[v][1]-V[u][1], V[v][0]-V[u][0])     # direction of e at u
    a_vu = _pos(a_uv + pi)                             # direction of e at v
    both = {start_sector(secs[v], a_vu), end_sector(secs[v], a_vu)} - {None}
    if len(secs[u]) == 1:                              # u is a tip
        return both
    if start_sector(secs[u], a_uv) == s_at_u:
        t = end_sector(secs[v], a_vu)
    elif end_sector(secs[u], a_uv) == s_at_u:
        t = start_sector(secs[v], a_vu)
    else:
        return set()
    return {t} - {None}


def leaves_into(secs_v, s, ang, tol=1e-9):
    """May a path occupying sector s at this vertex leave along ang?"""
    lo, w = secs_v[s]
    t = _pos(ang - lo)
    if t >= TWO - tol:
        t = 0.0
    return t <= w + tol


def arrivals(src, cr, pr=None):
    """{(v, s): (distance, pivots)} over the points of C-hat reachable."""
    dist, piv, adj = solve(src, cr, pr)
    return {k: (dist[k], piv[k]-1) for k in dist if piv.get(k, 10**6) < 10**6}


def chains(src, cr, pr=None):
    """For each reachable point of C-hat, the lexicographically minimal chain
    of pivots, as a list of (vertex, sector) ending at the point itself."""
    dist, piv, adj = solve(src, cr, pr)
    pred = {}
    for st0, outs in adj.items():
        if st0 not in dist:
            continue
        for st1, w in outs:
            if st1 in dist and abs(dist[st0]+w-dist[st1]) <= 1e-9:
                pred.setdefault(st1, []).append(st0)
    out = {}
    for st in dist:
        if piv.get(st, 10**6) >= 10**6:
            continue
        ch, cur = [st], st
        while piv[cur] > 1:
            nxt = None
            for st0 in pred.get(cur, []):
                if piv.get(st0, 10**6) == piv[cur]-1:
                    nxt = st0; break
            if nxt is None:
                break
            ch.insert(0, nxt); cur = nxt
        out[st] = ch
    return out, {k: (dist[k], piv[k]-1) for k in dist if piv.get(k, 10**6) < 10**6}


def solve(src, cr, pr=None):
    """dist, piv and the state adjacency."""
    V, S, secs, nbr = pr if pr is not None else prep(cr)
    n = len(V)
    src = np.asarray(src, float)
    states = [(v, s) for v in range(n) for s in range(len(secs[v]))]

    def leg(p, v, s, from_v=None):
        """Can a leg from the point p reach (v, s)?  from_v is the vertex p is,
        when p is a vertex, so that a sliding leg can be recognized."""
        if blocked(p, V[v], S):
            return False
        ang = atan2(p[1]-V[v][1], p[0]-V[v][0])
        inter, bnd = locate(secs[v], ang)
        if inter is not None:
            return inter == s
        return False                      # grazing: handled by slide_target

    dist, piv, pq, tick = {}, {}, [], 0
    for (v, s) in states:
        if leg(src, v, s):
            d = float(np.linalg.norm(V[v]-src))
            dist[(v, s)] = d; piv[(v, s)] = 1
            heapq.heappush(pq, (d, tick, (v, s))); tick += 1

    adj = {}
    for (u, t) in states:
        out = []
        for (v, s) in states:
            if v == u:
                continue
            if blocked(V[u], V[v], S):
                continue
            a_out = atan2(V[v][1]-V[u][1], V[v][0]-V[u][0])
            if not leaves_into(secs[u], t, a_out):
                continue
            ang = _pos(a_out + pi)
            inter, bnd = locate(secs[v], ang)
            if inter is not None:
                ok = (inter == s)
            elif v in nbr[u]:
                ok = (s in slide_targets(secs, u, v, V, t))
            else:
                ok = False                 # grazing without sliding: degenerate
            if ok:
                out.append(((v, s), float(np.linalg.norm(V[v]-V[u]))))
        adj[(u, t)] = out

    seen = set()
    while pq:
        d, _, st = heapq.heappop(pq)
        if st in seen:
            continue
        seen.add(st)
        for st2, w in adj[st]:
            nd = d + w
            if nd < dist.get(st2, np.inf) - TOL:
                dist[st2] = nd
                heapq.heappush(pq, (nd, tick, st2)); tick += 1

    for st in sorted(dist, key=lambda k: dist[k]):
        if st in piv:
            continue
        best = 10**6
        for st0 in dist:
            for st1, w in adj.get(st0, []):
                if st1 == st and abs(dist[st0] + w - dist[st]) <= 1e-9:
                    best = min(best, piv.get(st0, 10**6) + 1)
        piv[st] = best
    return dist, piv, adj
