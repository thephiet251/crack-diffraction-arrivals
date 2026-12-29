"""The sound-hard Keller coefficient at D for the two cracks of Section 6.1,
first arrival from (0,1) to (3,6).  Expected ratio 1.12."""
import numpy as np
C, D, E = map(np.array, ([5.5205, 4.0113], [1.2545, 3.9372], [2.0062, 1.8305]))
x, y = np.array([0., 1.]), np.array([3., 6.])
ang = lambda v: np.arctan2(v[1], v[0]) % (2*np.pi)


def coef(opening):
    n = opening/np.pi
    t0, t = (ang(x-D)-ang(C-D)) % (2*np.pi), (ang(y-D)-ang(C-D)) % (2*np.pi)
    f = lambda b: 1/(np.cos(np.pi/n)-np.cos(b/n))
    return np.sin(np.pi/n)/n*(f(t-t0)+f(t+t0))


th = (ang(E-D)-ang(C-D)) % (2*np.pi)
a, b = coef(2*np.pi), coef(th)
print("opening %.4f pi;  coefficients %.4f (tip) and %.4f (junction), ratio %.4f"
      % (th/np.pi, a, b, b/a))
