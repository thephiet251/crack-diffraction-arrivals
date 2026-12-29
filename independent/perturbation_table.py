"""Table 1 of arXiv v1: random perturbations of C_E, 24 per level (about 25 minutes on two cores)."""
from rigidity import *
base = analyse(SP, "b", run=False)["typ"]
for eps in (.01, .02, .05, .10):
    rng = np.random.default_rng(int(eps*1000)); k = 0; c = Counter()
    while k < 24:
        a = rng.uniform(0, TAU, 8); r = rng.uniform(.5, 1, 8)*eps*7.3522
        P = [(p[0]+q*np.cos(t), p[1]+q*np.sin(t)) for p, q, t in zip(SP, r, a)]
        if not simple(P):
            continue
        k += 1; o = analyse(P, "p")
        c["stratum"] += o["typ"] == base
        if o["nu"] != 2:
            c["not enumerated"] += 1
        else:
            c["maximal"] += bool(o["truth"] and o["best"] <= o["req"])
            c["rigid"] += bool(o["truth"] and not o["rivals"])
    print(eps, dict(c), flush=True)
