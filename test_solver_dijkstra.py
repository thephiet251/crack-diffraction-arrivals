"""Check the edge-state Dijkstra against the factorial enumeration, then
report the visibility depths of the deep spiral CRACK_D."""
import time
import numpy as np
from diffraction import CRACK_A, CRACK_B, best_paths, boundary_points
from solver_dijkstra import CRACK_D, NAMES_D, vertex_data, point_data, _prep

pts = boundary_points(8)

print("--- agreement with the enumeration, on CRACK_A and CRACK_B ---")
for nm, cr in (("A", CRACK_A), ("B", CRACK_B)):
    prep = _prep(cr)
    dmax = mbad = 0
    for x in pts:
        states, _, _ = best_paths(x, cr)
        ref_d, ref_m = {}, {}
        for (vi, _), (L, k) in states.items():
            if vi not in ref_d or L < ref_d[vi]-1e-9 or \
               (abs(L-ref_d[vi]) <= 1e-9 and k-1 < ref_m[vi]):
                ref_d[vi], ref_m[vi] = L, k-1
        d, m = vertex_data(x, cr, prep)
        for vi in ref_d:
            dmax = max(dmax, abs(d[vi]-ref_d[vi]))
            mbad += int(m[vi] != ref_m[vi])
    print(f"  crack {nm}: max |d_fast - d_enum| = {dmax:.3e},"
          f"  pivot mismatches = {mbad}")

# point-to-point agreement
dmax = mbad = 0
prep = _prep(CRACK_B)
for i in range(len(pts)):
    for j in range(i+1, len(pts)):
        _, ref, _ = best_paths(pts[i], CRACK_B, tgt=pts[j])
        got = point_data(pts[i], CRACK_B, pts[j], prep)
        dmax = max(dmax, abs(ref[0]-got[0])); mbad += int(ref[1] != got[1])
print(f"  boundary pairs on CRACK_B: max |dL| = {dmax:.3e}, mismatches = {mbad}")

t0 = time.time()
prep = _prep(CRACK_B)
for x in pts:
    vertex_data(x, CRACK_B, prep)
t1 = time.time()
for x in pts[:4]:
    best_paths(x, CRACK_B)
t2 = time.time()
print(f"  speed: dijkstra {1000*(t1-t0)/len(pts):.1f} ms/point,"
      f"  enumeration {1000*(t2-t1)/4:.1f} ms/point")

print("\n--- the deep spiral CRACK_D ---")


def boundary(M):
    out = []
    for s in np.linspace(0.0, 24.0, M, endpoint=False) + 0.0137:
        if s < 6:      out.append((s, 0.0))
        elif s < 12:   out.append((6.0, s-6))
        elif s < 18:   out.append((18.0-s, 6.0))
        else:          out.append((0.0, 24.0-s))
    return [np.array(p, float) for p in out]


xs = boundary(480)
prep = _prep(CRACK_D)
D = np.array([vertex_data(x, CRACK_D, prep)[0] for x in xs])
Mv = np.array([vertex_data(x, CRACK_D, prep)[1] for x in xs])
print("  vertex :  depth  (min pivots over the boundary)   reachable from")
for k, nm in enumerate(NAMES_D):
    fin = np.isfinite(D[:, k])
    dep = int(Mv[fin, k].min()) if fin.any() else -1
    frac0 = float(np.mean(Mv[:, k] == 0))
    print(f"    {nm}    :   {dep}      "
          f"   directly visible from {100*frac0:5.1f}% of the boundary")
np.save("data/deep_data.npy", np.stack([D, Mv.astype(float)]))
print("  saved deep_data.npy", D.shape)
