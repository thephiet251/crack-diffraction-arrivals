"""Figure for the generic pair, computed with the validated sector solver."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from sectors_exact import prep, solve, blocked, locate
from math import atan2

HERE = os.path.dirname(os.path.abspath(__file__))
P = np.load(os.path.join(HERE, "data/blind_cfg.npy"))
CA = dict(verts=[tuple(p) for p in P[:4]], segs=[(0,1),(1,2),(2,3)])
CB = dict(verts=[tuple(p) for p in P], segs=[(0,1),(1,2),(2,3),(3,4),(4,5)])
XSTAR = np.array([0.4, 0.4])
# the two index panels, computed here from the same configuration the figure
# draws and cached, so that no file can go stale against the crack shown
def _panel(cr, name, n=320):
    p = os.path.join(HERE, "data", name)
    if os.path.exists(p):
        return np.load(p)
    from diffraction import mfield
    g = np.linspace(0.01, 5.99, n)
    XX, YY = np.meshgrid(g, g)
    _, M = mfield(tuple(XSTAR), cr, XX, YY)
    np.save(p, M)
    return M


MA = _panel(CA, "mfield_C_A.npy")
MB = _panel(CB, "mfield_C_B.npy")
g = np.linspace(0.01, 5.99, MA.shape[0])
HULL = np.vstack([P[:4], P[:1]])
TOL = 1e-9

cols = ["#f2f4f7", "#9ec9e8", "#e4a23c", "#c2443d"]
cmap = ListedColormap(cols)
norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.3))

for k, (cr, Mf, nm) in enumerate([(CA, MA, "crack $\\mathcal{C}_A$"),
                                  (CB, MB, "crack $\\mathcal{C}_B$")]):
    a = ax[k]
    a.imshow(Mf, origin="lower", extent=[g[0], g[-1], g[0], g[-1]],
             cmap=cmap, norm=norm, interpolation="nearest")
    V = np.array(cr["verts"])
    for i, j in cr["segs"]:
        a.plot([V[i,0], V[j,0]], [V[i,1], V[j,1]], "k-", lw=3.2,
               solid_capstyle="round")
    a.plot(V[:,0], V[:,1], "ko", ms=5)
    a.plot(HULL[:,0], HULL[:,1], "k--", lw=1.0, alpha=0.55)
    a.plot(*XSTAR, marker="*", color="#1b3b6f", ms=18, mec="w", mew=1.2)
    a.annotate("$x^*$", XSTAR, textcoords="offset points", xytext=(10,-14),
               fontsize=13, color="#1b3b6f")
    a.set_title("$m(\\cdot)$ for %s" % nm, fontsize=13)
    a.set_xticks([]); a.set_yticks([])
for lab, c in zip(["$m=0$", "$m=1$", "$m=2$"], cols):
    ax[0].plot([], [], "s", color=c, ms=11, mec="#555", label=lab)
ax[0].legend(loc="upper left", fontsize=10, framealpha=0.95)


def bpts(n=8):
    out = []
    for t in np.linspace(0.11, 5.89, n):
        out += [(t,0.0),(t,6.0),(0.0,t),(6.0,t)]
    return [np.array(p, float) for p in out]


pts = bpts()
I, J = 2, 3


def spec_pair(cr):
    pr = prep(cr)
    dx, px, _ = solve(pts[I], cr, pr)
    dy, py, _ = solve(pts[J], cr, pr)
    return sorted((dx[k]+dy[k], px[k]+py[k]-1) for k in set(dx) & set(dy))


def first(cr):
    pr = prep(cr)
    V, S, secs, nbr = pr
    dist, piv, _ = solve(pts[I], cr, pr)
    y = pts[J]
    best = np.inf
    if not blocked(pts[I], y, S):
        best = float(np.linalg.norm(y-pts[I]))
    for (v, s), d in dist.items():
        if blocked(y, V[v], S):
            continue
        if locate(secs[v], atan2(y[1]-V[v][1], y[0]-V[v][0]))[0] != s:
            continue
        best = min(best, d+float(np.linalg.norm(V[v]-y)))
    return best


Lf = first(CA)
a = ax[2]
sp = {"A": spec_pair(CA), "B": spec_pair(CB)}
tmin = min(t for v in sp.values() for t, _ in v)
tmax = max(t for v in sp.values() for t, _ in v)
for y, key, nm, c in [(1.0, "A", "$\\mathcal{C}_A$", "#1b3b6f"),
                      (0.0, "B", "$\\mathcal{C}_B$", "#c2443d")]:
    a.hlines(y, tmin-0.3, tmax+0.5, color="#bbb", lw=1)
    lastt, lane = -1e9, 0
    for t, m in sp[key]:
        hgt = 0.62*2.0**(-m/2)/2.0**(-0.5)
        a.vlines(t, y, y+hgt, color=c, lw=2.6)
        lane = lane+1 if t-lastt < 1.3 else 0
        lastt = t
        a.annotate("$k^{-%d/2}$" % m, (t, y+hgt+0.05+0.19*lane),
                   ha="center", fontsize=8.5, color=c)
    a.annotate(nm, (tmin-0.45, y), ha="right", va="bottom", fontsize=13, color=c)
a.vlines(Lf, -0.1, 1.92, color="k", ls=":", lw=1.4)
a.annotate("first arrival (identical)", (Lf+0.25, 1.94), ha="left", fontsize=9)
a.set_xlim(tmin-1.4, tmax+0.8); a.set_ylim(-0.25, 2.25)
a.set_yticks([]); a.set_xlabel("arrival time $t$", fontsize=11)
a.set_title("diffraction arrival spectrum, one receiver pair", fontsize=13)
for s in ["top", "right", "left"]:
    a.spines[s].set_visible(False)
fig.suptitle("Same relative convex hull (dashed), same boundary first-arrival "
             "data: different interior diffraction index and different arrival "
             "spectrum", fontsize=12.5, y=0.99)
fig.tight_layout(rect=[0,0,1,0.94])
fig.savefig(os.path.join(HERE, "../fig/hull_blindness.png"), dpi=150)
print("wrote hull_blindness.png")
print("C_A arrivals:", len(sp["A"]), " C_B arrivals:", len(sp["B"]),
      " first arrival %.4f" % Lf)
