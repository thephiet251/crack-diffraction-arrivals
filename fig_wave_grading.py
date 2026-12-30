"""Figure: the grazing arrival on a hard crack and its absence on a soft one."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import read_arrivals as ar
from fit_orders import fit

os.chdir(os.path.dirname(os.path.abspath(__file__)))
A = np.array([-1.0, 0.0])
B = np.array([1.0, 0.0])
SRC = np.array([-0.2, -1.0])
REC = np.array([0.5, 0.9])
d = lambda p, q: float(np.linalg.norm(p-q))
L = d(A, B)
G = [("tip $B$", 1, d(SRC, B)+d(B, REC), [B]),
     ("tip $A$", 1, d(SRC, A)+d(A, REC), [A]),
     ("$A$ then $B$", 2, d(SRC, A)+L+d(B, REC), [A, B]),
     ("$B$ then $A$", 2, d(SRC, B)+L+d(A, REC), [B, A])]

hard = np.load("data/wave_hard.npz")
soft = np.load("data/wave_slit2.npz")
ks = hard["ks"]
sel = (ks >= 40) & (ks <= 200)
COL = {1: "#1b3b6f", 2: "#c2443d"}

plt.rcParams.update({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm",
                     "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
# drawn at the width of the text block, so that the sizes above are those in print
fig, ax = plt.subplots(1, 3, figsize=(5.4, 2.0), gridspec_kw={"width_ratios": [1, 1.5, 1.5]})

a = ax[0]
a.plot([A[0], B[0]], [A[1], B[1]], "k-", lw=2.4, solid_capstyle="butt")
a.annotate("$A$", A, textcoords="offset points", xytext=(-9, -3))
a.annotate("$B$", B, textcoords="offset points", xytext=(3, -3))
for nmm, m, t, via in G[:3]:
    P = np.array([SRC]+via+[REC])
    a.plot(P[:, 0], P[:, 1], "-" if m == 1 else "--", color=COL[m], lw=1.0)
a.plot(*SRC, "o", color="k", ms=3)
a.plot(*REC, "s", color="k", ms=3)
a.annotate("source", SRC, textcoords="offset points", xytext=(0, -9), fontsize=7, ha="center")
a.annotate("receiver", REC, textcoords="offset points", xytext=(0, 4), fontsize=7, ha="center")
a.set_xlim(-1.45, 1.45); a.set_ylim(-1.45, 1.35); a.set_aspect("equal"); a.axis("off")

taus = np.linspace(2.2, 6.0, 3801)
a = ax[1]
for lab, z, st, c in (("sound-hard", hard, "-", "#1f78b4"), ("sound-soft", soft, "--", "#d95f02")):
    U = ar.trace(ks[sel], z["u"][sel], taus)
    a.semilogy(taus, np.abs(U)/np.abs(U).max(), ls=st, lw=0.8, color=c, label=lab)
for nmm, m, t, via in G:
    a.vlines(t, 2e-6, 2.5, color="0.5", lw=0.6, ls=":", zorder=0)
for t, m in ((0.5*(G[0][2]+G[1][2]), 1), (0.5*(G[2][2]+G[3][2]), 2)):
    a.text(t, 3.2, "$n=%d$" % m, ha="center", va="bottom", fontsize=7)
a.set_ylim(1e-8, 2.5); a.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1]); a.set_xticks([3, 4, 5, 6])
a.set_xlabel(r"time $\tau$", labelpad=1)
a.legend(loc="lower left", frameon=False, handlelength=1.8, borderaxespad=0.2)

a = ax[2]
ts = np.array([g[2] for g in G])
r = fit(ks[sel], hard["u"][sel], ts, p0=[(1.0+g[1])/2.0 for g in G],
        refine_t=False)
kk = np.linspace(40, 200, 40)
SHORT = ("$B$", "$A$", "$A,B$", "$B,A$")
for i, (nmm, m, t, via) in enumerate(G):
    y = abs(r["c"][i])*kk**(-r["p"][i])
    a.loglog(kk, y, "-", color=COL[m], lw=1.1)
    a.loglog(kk, abs(r["c"][i])*kk**(-(1.0+m)/2.0), ":", color="k", lw=0.9)
    a.text(210, y[-1], "%s: %.3f" % (SHORT[i], r["p"][i]), fontsize=7, color=COL[m],
           va="bottom" if i in (0, 2) else "top")
a.set_xlim(37, 640); a.set_ylim(1.5e-6, 3e-3); a.set_xticks([50, 100, 200]); a.set_xticklabels(["50", "100", "200"])
a.xaxis.set_minor_formatter(plt.NullFormatter())
a.set_xlabel("wavenumber $k$", labelpad=1)
for a in ax[1:]:
    a.spines[["top", "right"]].set_visible(False)
ax[1].set_title("field, transformed", pad=11); ax[2].set_title("amplitude and fitted order", pad=11)
fig.tight_layout(pad=0.3, w_pad=0.6)
os.makedirs("fig", exist_ok=True)
fig.savefig("fig/wave_grading.png", dpi=400)
print("wrote wave_grading.png   residual %.2e" % r["rel"])
for i, (nmm, m, t, via) in enumerate(G):
    print("   %-14s n=%d  order %7.3f (+/- %.3f)  predicted %.2f"
          % (nmm, m, r["p"][i], r["err"][i], (1.0+m)/2.0))
