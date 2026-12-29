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

fig, ax = plt.subplots(1, 3, figsize=(16.0, 4.5))

a = ax[0]
a.plot([A[0], B[0]], [A[1], B[1]], "k-", lw=4.0, solid_capstyle="butt")
a.plot([A[0], B[0]], [A[1], B[1]], "ko", ms=6)
a.annotate("$A$", A, textcoords="offset points", xytext=(-16, -4), fontsize=13)
a.annotate("$B$", B, textcoords="offset points", xytext=(8, -4), fontsize=13)
for nmm, m, t, via in G[:3]:
    P = np.array([SRC]+via+[REC])
    a.plot(P[:, 0], P[:, 1], "-", color=COL[m], lw=1.4, alpha=0.9)
a.plot(*SRC, marker="*", color="#1b3b6f", ms=18, mec="w", mew=1.2)
a.plot(*REC, marker="v", color="#c2443d", ms=11, mec="w", mew=1.0)
a.annotate("source", SRC, textcoords="offset points", xytext=(10, -12),
           fontsize=11)
a.annotate("receiver", REC, textcoords="offset points", xytext=(8, 4),
           fontsize=11)
a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
a.set_title("a slit, and three trajectories", fontsize=12.5)

taus = np.linspace(2.2, 6.0, 3801)
a = ax[1]
for lab, z, st in (("sound-hard", hard, "-"), ("sound-soft", soft, "--")):
    U = ar.trace(ks[sel], z["u"][sel], taus)
    a.semilogy(taus, np.abs(U)/np.abs(U).max(), st, lw=1.1, label=lab)
for nmm, m, t, via in G:
    a.axvline(t, color=COL[m], lw=0.9, ls=":", alpha=0.8)
    a.annotate("$n=%d$" % m, (t, 0.25), rotation=90, ha="right", va="top",
               fontsize=8, color=COL[m])
a.set_ylim(1e-8, 4.0)
a.set_xlabel(r"$\tau$", fontsize=12)
a.set_ylabel("amplitude, normalized", fontsize=11)
a.legend(fontsize=10, loc="lower right")
a.set_title("the field transformed, $k\\in[40,200]$", fontsize=12.5)

a = ax[2]
ts = np.array([g[2] for g in G])
r = fit(ks[sel], hard["u"][sel], ts, p0=[(1.0+g[1])/2.0 for g in G],
        refine_t=False)
kk = np.linspace(40, 200, 40)
for i, (nmm, m, t, via) in enumerate(G):
    if r["p"][i] > 5:
        continue
    y = abs(r["c"][i])*kk**(-r["p"][i])
    a.loglog(kk, y, "-", color=COL[m], lw=1.7)
    a.loglog(kk, abs(r["c"][i])*kk**(-(1.0+m)/2.0), ":", color=COL[m], lw=1.0)
    a.annotate("%s, $n=%d$: $%.3f$" % (nmm, m, r["p"][i]), (kk[-1], y[-1]),
               textcoords="offset points", xytext=(6, -3), fontsize=9,
               color=COL[m])
a.set_xlim(38, 500)
a.set_xlabel("$k$", fontsize=12)
a.set_ylabel("$|A_j(k)|$", fontsize=11)
a.set_title("orders on the hard crack, dotted: $(1+n)/2$", fontsize=12.5)
fig.tight_layout()
os.makedirs("fig", exist_ok=True)
fig.savefig("fig/wave_grading.png", dpi=150)
print("wrote wave_grading.png   residual %.2e" % r["rel"])
for i, (nmm, m, t, via) in enumerate(G):
    print("   %-14s n=%d  order %7.3f (+/- %.3f)  predicted %.2f"
          % (nmm, m, r["p"][i], r["err"][i], (1.0+m)/2.0))
