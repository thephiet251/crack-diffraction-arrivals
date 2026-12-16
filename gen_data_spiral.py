import numpy as np
from crack_spiral import CRACK_E, NAMES_E
from sectors_exact import prep, chains
from sectors_fast import boundary

M = 960
pr = prep(CRACK_E)
xs = boundary(M)
CH, DT = [], []
for x in xs:
    ch, d = chains(x, CRACK_E, pr)
    CH.append(ch); DT.append(d)
keys = sorted(set.intersection(*[set(d) for d in DT]))
D = np.array([[DT[i][k][0] for k in keys] for i in range(M)])
L = np.array([[DT[i][k][1] for k in keys] for i in range(M)])
np.savez("data/data_E.npz", xs=np.array(xs), D=D, Mlab=L,
         keys=np.array(keys), verts=np.array(CRACK_E["verts"]))
tag = lambda k: "%s^%d" % (NAMES_E[k[0]], k[1])
print("states of C-hat: %d   samples: %d" % (len(keys), M))
print("visibility depths:")
for i, k in enumerate(keys):
    print("   %-5s depth %d   (label range %d..%d)"
          % (tag(k), L[:, i].min(), L[:, i].min(), L[:, i].max()))
g = np.array([np.diff(np.sort(D[i])).min() for i in range(M)])
print("smallest gap between two arrivals, over samples: %.6f" % g.min())
import pickle
pickle.dump(CH, open("data/chains_E.pkl", "wb"))
