"""Edge-state Dijkstra on the visibility graph.

The enumeration in diffraction.best_paths is factorial in the number
of crack vertices and stops being usable past seven or eight of them.  The
state here is a DIRECTED edge (u -> v) of the visibility graph, which is what
the sector condition at v needs in order to be checked, so the search is an
ordinary Dijkstra over at most (N+1)N states.

Lengths are resolved first and pivot counts second, in two phases: a Dijkstra
on length alone, then a sweep in increasing distance that minimizes the pivot
count over tight predecessors.  This avoids comparing lexicographic keys with
floating-point ties inside the priority queue.

CRACK_D below is a two-turn spiral whose vertices G and H cannot be seen in a
straight line from any boundary point, so that the layer-peeling induction is
actually exercised.
"""
import heapq
import numpy as np
from diffraction import build, blocked, sectors, pass_ok, TOL

#  outer ring, open on the left between A and E, then a second turn inwards
A = (0.6, 0.6); B = (5.4, 0.6); C = (5.4, 5.4); D = (0.6, 5.4)
E = (0.6, 1.5); F = (4.3, 1.5); G = (4.3, 4.3); H = (1.5, 4.3)
CRACK_D = dict(verts=[A, B, C, D, E, F, G, H],
               segs=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7)])
NAMES_D = ["A", "B", "C", "D", "E", "F", "G", "H"]


def _prep(cr):
    V, S, nbrs = build(cr)
    secs = [sectors(V[i], nbrs[i]) for i in range(len(V))]
    return V, S, secs


def dijkstra(src, cr, prep=None):
    """Returns dist[state], piv[state] for states ('S', v) and (u, v),
    v being a crack vertex index and the path ending at V[v]."""
    V, S, secs = prep if prep is not None else _prep(cr)
    n = len(V)
    src = np.array(src, float)

    # the state space is (N+1)N at most, so build it in full once
    states = [('S', v) for v in range(n)] + \
             [(u, v) for u in range(n) for v in range(n) if u != v]
    succ = {st: [] for st in states}
    pred = {st: [] for st in states}
    for st in states:
        u, v = st
        pu = src if u == 'S' else V[u]
        if u == 'S':
            if blocked(src, V[v], S):
                continue
        elif blocked(V[u], V[v], S):
            continue
        for w in range(n):
            if w == v or w == u:
                continue
            if blocked(V[v], V[w], S):
                continue
            if not pass_ok(secs[v], V[v]-pu, V[w]-V[v]):
                continue
            wt = float(np.linalg.norm(V[w]-V[v]))
            succ[st].append(((v, w), wt))
            pred[(v, w)].append((st, wt))

    def out_edges(state):
        return succ[state]

    dist, pq, tick = {}, [], 0
    for v in range(n):
        if not blocked(src, V[v], S):
            st = ('S', v)
            dist[st] = float(np.linalg.norm(V[v]-src))
            heapq.heappush(pq, (dist[st], tick, st)); tick += 1
    seen = set()
    while pq:
        d, _, st = heapq.heappop(pq)
        if st in seen:
            continue
        seen.add(st)
        for st2, w in out_edges(st):
            nd = d + w
            if nd < dist.get(st2, np.inf) - TOL:
                dist[st2] = nd
                heapq.heappush(pq, (nd, tick, st2)); tick += 1

    piv = {}
    for st in sorted(dist, key=lambda s: dist[s]):
        if st[0] == 'S':
            piv[st] = 1
            continue
        best = 10**6
        for st0, wt in pred[st]:
            if st0 in dist and abs(dist[st0] + wt - dist[st]) <= 1e-9:
                best = min(best, piv.get(st0, 10**6) + 1)
        piv[st] = best
    return dist, piv, (V, S, secs)


def vertex_data(src, cr, prep=None):
    """d[v] = d_A(src, V[v]) and m[v] = pivot count of the lexicographic best
    minimizing path, counting interior vertices only."""
    dist, piv, (V, S, secs) = dijkstra(src, cr, prep)
    n = len(V)
    d = np.full(n, np.inf); m = np.full(n, 10**6, dtype=int)
    for st, L in dist.items():
        v = st[1]
        p = piv[st] - 1
        if L < d[v] - TOL or (abs(L - d[v]) <= TOL and p < m[v]):
            d[v] = L; m[v] = p
    return d, m


def point_data(src, cr, tgt, prep=None):
    """(length, pivots) of the lexicographic best path src -> tgt."""
    V, S, secs = prep if prep is not None else _prep(cr)
    dist, piv, _ = dijkstra(src, cr, (V, S, secs))
    src = np.array(src, float); tgt = np.array(tgt, float)
    best = (np.inf, 10**6)
    if not blocked(src, tgt, S):
        best = (float(np.linalg.norm(tgt-src)), 0)
    for st, L in dist.items():
        u, v = st
        pu = src if u == 'S' else V[u]
        if blocked(V[v], tgt, S):
            continue
        if not pass_ok(secs[v], V[v]-pu, tgt-V[v]):
            continue
        c = (L + float(np.linalg.norm(tgt-V[v])), piv[st])
        if c[0] < best[0]-TOL or (abs(c[0]-best[0]) <= TOL and c[1] < best[1]):
            best = c
    return best
