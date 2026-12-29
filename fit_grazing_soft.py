"""Order of the grazing arrivals on the sound-soft slit (Section 6.4).

The two leading arrivals carry five terms of their expansion in 1/k, the two
grazing ones two terms with a common leading order p, and the residual,
weighted by k, is scanned over p.  Expected: minimum 1.4e-8 at p = 5/2.
Needs data/wave_slit2.npz, written by exp_wave_slit_soft.py."""
import numpy as np
z = np.load("data/wave_slit2.npz")
A, B, s, r = map(np.array, ([-1., 0], [1., 0], [-.2, -1.], [.5, .9]))
d = lambda p, q: float(np.linalg.norm(p-q))
ts = [d(s, B)+d(B, r), d(s, A)+d(A, r), d(s, A)+2+d(B, r), d(s, B)+2+d(A, r)]
m = (z["ks"] >= 40) & (z["ks"] <= 200)
k, u = z["ks"][m], z["u"][m]
for p in np.arange(1.0, 4.01, 0.25):
    cols = [k**(-1.-j)*np.exp(1j*k*t) for t in ts[:2] for j in range(5)]
    cols += [k**(-p-j)*np.exp(1j*k*t) for t in ts[2:] for j in range(2)]
    X = np.array(cols).T*k[:, None]
    c = np.linalg.lstsq(X, u*k, rcond=None)[0]
    print("p = %.2f   relative residual %.2e"
          % (p, np.linalg.norm(X@c-u*k)/np.linalg.norm(u*k)))
