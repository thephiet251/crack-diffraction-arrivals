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

plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7})
cols = ["#f2f4f7", "#9ec9e8", "#e4a23c", "#c2443d"]
cmap = ListedColormap(cols)
norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
# drawn at the width of the text block, so that the sizes above are those in print
fig, ax = plt.subplots(1, 3, figsize=(5.4, 1.95), gridspec_kw={"width_ratios": [1, 1, 1.3]})
# where the value of m is written, per crack
TAGS = [[(0.55, 4.9, 0), (3.6, 5.1, 1), (3.0, 2.9, 0), (4.55, 1.75, 1), (5.45, 0.75, 0)],
        [(0.55, 4.9, 0), (3.6, 5.1, 1), (3.5, 2.95, 2), (3.35, 1.3, 1), (5.45, 0.75, 0)]]

for k, (cr, Mf, nm) in enumerate([(CA, MA, "$\\mathcal{C}_A$"),
                                  (CB, MB, "$\\mathcal{C}_B$")]):
    a = ax[k]
    a.imshow(Mf, origin="lower", extent=[g[0], g[-1], g[0], g[-1]],
             cmap=cmap, norm=norm, interpolation="nearest")
    V = np.array(cr["verts"])
    for i, j in cr["segs"]:
        a.plot([V[i,0], V[j,0]], [V[i,1], V[j,1]], "k-", lw=1.4,
               solid_capstyle="round")
    a.plot(V[:,0], V[:,1], "ko", ms=2.6)
    a.plot(HULL[:,0], HULL[:,1], "k--", lw=0.7, alpha=0.7)
    a.plot(*XSTAR, marker="*", color="#1b3b6f", ms=7, mec="w", mew=0.5)
    a.annotate("$x^*$", XSTAR, textcoords="offset points", xytext=(5, -3),
               fontsize=8, color="#1b3b6f")
    for x0, y0, m in TAGS[k]:
        assert Mf[np.argmin(abs(g-y0)), np.argmin(abs(g-x0))] == m
        a.text(x0, y0, "%d" % m, ha="center", va="center", fontsize=8)
    a.set_title("index $m$ for %s" % nm)
    a.set_xticks([]); a.set_yticks([])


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
    a.hlines(y, tmin-0.3, tmax+0.5, color="#bbb", lw=0.7)
    groups = []                                    # arrivals too close to label apart
    for t, m in sp[key]:
        hgt = 0.62*2.0**(-m/2)/2.0**(-0.5)
        a.vlines(t, y, y+hgt, color=c, lw=1.4)
        if groups and t-groups[-1][-1][0] < 0.5:
            groups[-1].append((t, m, hgt))
        else:
            groups.append([(t, m, hgt)])
    for q in groups:
        a.text(np.mean([t for t, _, _ in q]) + (0.55 if q is groups[0] else 0),
               y+max(h for _, _, h in q)+0.03, ",".join("%d" % m for _, m, _ in q),
               ha="center", fontsize=7, color=c)
    a.text(tmin-0.6, y, nm, ha="right", va="bottom", fontsize=8, color=c)
a.vlines(Lf, -0.1, 1.88, color="k", ls=":", lw=1.0)
a.text(Lf+0.25, 1.83, "first arrival", ha="left", fontsize=7)
a.set_xlim(tmin-2.6, tmax+0.8); a.set_ylim(-0.12, 2.0)
a.set_yticks([]); a.set_xticks([6, 10, 14, 18]); a.set_xlabel("arrival time $t$", labelpad=1)
a.set_title("$\\mathcal{S}(x,y)$, labelled by $n$")
for s_ in ["top", "right", "left"]:
    a.spines[s_].set_visible(False)
fig.tight_layout(pad=0.3, w_pad=0.8)
os.makedirs(os.path.join(HERE, "fig"), exist_ok=True)
fig.savefig(os.path.join(HERE, "fig/hull_blindness.png"), dpi=400)
print("wrote hull_blindness.png")
print("C_A arrivals:", len(sp["A"]), " C_B arrivals:", len(sp["B"]),
      " first arrival %.4f" % Lf)
