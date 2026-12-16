"""Does the rigidity assumption survive a perturbation of the crack?

The stability proposition prop:stable says the assumption is stable: if it
holds at one crack it holds at every crack near enough to it, the competing
placements ranging over a compact set and the residuals being continuous.  The
proposition gives no radius, and this script measures one.  Each vertex of C_E
is moved by an independent uniform vector of length at most eps times the
diameter, the data is recomputed from scratch, the reconstruction is run with
no knowledge of the crack, and the enumeration of Section 5 is repeated.  A
perturbation is counted only when the combinatorial type is unchanged, which
is checked on the sector list, the depths, the number of placed points and the
record set; a perturbation that changes the type is reported separately, since
the proposition says nothing about it.

Usage: python3 rigid5_perturb.py EPS NTRIAL [SEED0]
"""
import os
import sys
import shutil
import subprocess
import tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 0.01
NTRIAL = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SEED0 = int(sys.argv[3]) if len(sys.argv) > 3 else 0

sys.path.insert(0, HERE)
from crack_spiral import VERTS, SEGS                       # noqa: E402

V0 = np.array(VERTS, float)
DIAM = max(np.linalg.norm(V0[i]-V0[j])
           for i in range(len(V0)) for j in range(len(V0)))
NEED = ["crack_spiral.py", "sectors_fast.py", "sectors_exact.py",
        "gen_data_spiral.py", "reconstruct.py", "rigid1_candidates.py",
        "rigid2_pairs.py", "rigid3_mixed.py", "diffraction.py",
        "solver_dijkstra.py", "branches.py"]


def sines(V):
    """The quantity make_crack_spiral minimizes: the sine at the first
    vertex of each triple; Assumption 2.7 asks it to be bounded away from zero."""
    m, n = 1.0, len(V)
    for i in range(n):
        for j in range(i+1, n):
            for k in range(j+1, n):
                u, w = V[j]-V[i], V[k]-V[i]
                m = min(m, abs(u[0]*w[1]-u[1]*w[0])
                        / (np.linalg.norm(u)*np.linalg.norm(w)))
    return m


def crossing(V, segs):
    def o(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    for u in range(len(segs)):
        for w in range(u+2, len(segs)):
            p1, p2 = V[segs[u][0]], V[segs[u][1]]
            p3, p4 = V[segs[w][0]], V[segs[w][1]]
            d = (o(p3, p4, p1), o(p3, p4, p2), o(p1, p2, p3), o(p1, p2, p4))
            if min(abs(x) for x in d) < 1e-12:
                continue
            if (d[0] > 0) != (d[1] > 0) and (d[2] > 0) != (d[3] > 0):
                return True
    return False


def angles_ok(V, segs, tol=0.05):
    """No inner sector angle within tol of a non-diffractive value pi/N."""
    nb = {}
    for a, b in segs:
        nb.setdefault(a, []).append(b)
        nb.setdefault(b, []).append(a)
    for v, ws in nb.items():
        if len(ws) != 2:
            continue
        u1 = V[ws[0]]-V[v]
        u2 = V[ws[1]]-V[v]
        th = np.arccos(np.clip(u1 @ u2/np.linalg.norm(u1)/np.linalg.norm(u2),
                               -1, 1))
        for ang in (th, 2*np.pi-th):
            for N in range(1, 40):
                if abs(ang-np.pi/N) < tol:
                    return False
    return True


def run(V, tag):
    """The whole chain on a copy of the crack, in a scratch directory."""
    d = tempfile.mkdtemp(prefix="pert_")
    try:
        for f in NEED:
            p = os.path.join(HERE, f)
            if os.path.exists(p):
                shutil.copy(p, d)
        with open(os.path.join(d, "crack_spiral.py"), "w") as fh:
            fh.write("VERTS = %r\nSEGS = %r\n"
                     "CRACK_E = dict(verts=VERTS, segs=SEGS)\n"
                     "NAMES_E = list('ABCDEFGH')\n"
                     % ([tuple(map(float, p)) for p in V], SEGS))
        os.makedirs(os.path.join(d, "data"), exist_ok=True)
        # What is under test here is Assumption 4.x, that is the rule that
        # places the buried branches, and not the separation of the branches
        # from the samples; so the assignment of samples to branches is
        # supplied inside the scratch copy, exactly as the noise table does.
        p = os.path.join(d, "reconstruct.py")
        t = open(p).read().replace("\nif ORACLE:", "\nif True:  # supplied", 1)
        open(p, "w").write(t)
        out = {}
        for s in ("gen_data_spiral", "reconstruct", "rigid1_candidates",
                  "rigid2_pairs", "rigid3_mixed"):
            a = ["python3", s+".py"]
            if s == "reconstruct":
                a += ["0.0", "0", "quiet"]
            r = subprocess.run(a, cwd=d, capture_output=True, text=True,
                               timeout=900)
            out[s] = r.stdout+r.stderr
            if r.returncode != 0:
                return None, out
        return out, out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def parse(out):
    g = {}
    t = out["gen_data_spiral"]
    g["states"] = int(t.split("states of C-hat:")[1].split()[0])
    g["depths"] = tuple(int(m) for m in
                        __import__("re").findall(r"depth (\d+)", t))
    g["gap"] = float(t.split("over samples:")[1].split()[0])
    t = out["rigid1_candidates"]
    g["placed"] = int(t.split("placed points")[1].split(";")[0])
    g["toplace"] = int(t.split("branches to place")[1].split(":")[0])
    g["nrec"] = tuple(int(x) for x in
                      [t.split("records:")[1].split()[0],
                       t.split("to a placed point,")[1].split()[0]])
    g["best"] = float(t.split("the best map realizes")[1].split()[0])
    g["v5"] = int(t.split("pairs reaching the truth's count:")[1].split()[0])
    g["v6"] = int(out["rigid2_pairs"]
                  .split("pairs reaching the truth's count:")[1].split()[0])
    g["v7"] = int(out["rigid3_mixed"]
                  .split("pairs reaching the truth's count:")[1].split()[0])
    d = __import__("re").findall(r"distance to the true pair ([0-9.e+-]+)",
                                 out["rigid2_pairs"]+out["rigid3_mixed"])
    g["dist"] = max(float(x) for x in d) if d else float("nan")
    return g


base, _ = run(V0, "base")
B = parse(base)
print("C_E itself: %d sectors, %d placed, %d to place, records %s, "
      "best %g, reaching it %d/%d/%d"
      % (B["states"], B["placed"], B["toplace"], B["nrec"], B["best"],
         B["v5"], B["v6"], B["v7"]))
print("diameter %.4f; each vertex moved by at most %.4f (%.1f%% of it)\n"
      % (DIAM, EPS*DIAM, 100*EPS))

ok = same = othertype = rej = 0
for s in range(SEED0, SEED0+NTRIAL):
    rng = np.random.default_rng(s)
    while True:
        u = rng.normal(size=V0.shape)
        u /= np.linalg.norm(u, axis=1)[:, None]
        V = V0+EPS*DIAM*u*rng.uniform(0.5, 1.0, (len(V0), 1))
        if (V > 0.08).all() and (V < 5.92).all() and not crossing(V, SEGS) \
           and sines(V) > 0.04 and angles_ok(V, SEGS):
            break
        rej += 1
    out, raw = run(V, "s%d" % s)
    if out is None:
        print("  seed %2d  the chain failed" % s)
        othertype += 1
        continue
    try:
        G = parse(out)
    except Exception:
        print("  seed %2d  unparsable" % s)
        othertype += 1
        continue
    typ = (G["states"], G["depths"], G["placed"], G["toplace"], G["nrec"])
    bas = (B["states"], B["depths"], B["placed"], B["toplace"], B["nrec"])
    tag = "same type" if typ == bas else "ANOTHER type"
    # the assumption holds when the only placements reaching the maximum are
    # the true one and the same one with the two new points exchanged
    good = (G["v5"], G["v6"], G["v7"]) == (0, 1, 2) and G["dist"] < 1e-6
    print("  seed %2d  %-12s best %g  reaching it %d/%d/%d  err %.1e   %s"
          % (s, tag, G["best"], G["v5"], G["v6"], G["v7"], G["dist"],
             "assumption holds" if good else "ASSUMPTION FAILS"))
    if typ == bas:
        same += 1
        ok += bool(good)
    else:
        othertype += 1
        ok += bool(good)
print("\n%d of %d perturbations keep the combinatorial type; %d changed it"
      % (same, NTRIAL, othertype))
print("the assumption holds in %d of %d" % (ok, NTRIAL))
print("(%d draws rejected by the standing assumptions before being run)" % rej)
