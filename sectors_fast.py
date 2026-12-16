"""Sector-resolved arrivals.

solver_dijkstra.dijkstra already carries the arrival direction, its state
being a directed edge, but vertex_data then minimizes over all predecessors
and so collapses the sectors at a junction.  That collapse is exactly what the
manuscript's remark on the restriction lemma forbids: the label condition
m(x,V) = m(x,P) + 1 characterizing the last pivot is a statement about points
of the slit completion, not about vertices of the plane, and with the sectors
collapsed it is simply false.

Here the states are grouped by the point of C-hat they reach, that is by the
pair (vertex, arrival sector).  A direction lying exactly along a crack
segment is grazing and counts for both adjacent sectors, the same convention
the admissibility test already uses.
"""
import numpy as np
from math import atan2
from diffraction import sec_ids, TOL
from solver_dijkstra import dijkstra, _prep


def arrival_sectors(secs_v, V_v, prev):
    """Indices of the sectors at V_v occupied by a path arriving from prev."""
    d = np.asarray(prev, float) - np.asarray(V_v, float)
    return sec_ids(secs_v, atan2(d[1], d[0]))


def hat_points(cr, prep=None):
    """The index set C-hat: pairs (vertex index, sector index)."""
    V, S, secs = prep if prep is not None else _prep(cr)
    return [(v, s) for v in range(len(V)) for s in range(len(secs[v]))]


def sector_data(src, cr, prep=None):
    """{(v, s): (d_A(src, V^s), m(src, V^s))} over the reachable part."""
    V, S, secs = prep if prep is not None else _prep(cr)
    dist, piv, _ = dijkstra(src, cr, (V, S, secs))
    src = np.asarray(src, float)
    out = {}
    for st, L in dist.items():
        u, v = st
        prev = src if u == 'S' else V[u]
        p = piv[st] - 1
        for s in arrival_sectors(secs[v], V[v], prev):
            key = (v, s)
            cur = out.get(key)
            if cur is None or L < cur[0]-TOL or (abs(L-cur[0]) <= TOL and p < cur[1]):
                out[key] = (L, p)
    return out


def boundary(M, side=6.0):
    """Generic samples on the boundary of the square (0, side)^2."""
    out = []
    per = 4*side
    for t in np.linspace(0.0, per, M, endpoint=False) + 0.0137:
        if t < side:        out.append((t, 0.0))
        elif t < 2*side:    out.append((side, t-side))
        elif t < 3*side:    out.append((3*side-t, side))
        else:               out.append((0.0, 4*side-t))
    return [np.array(p, float) for p in out]
