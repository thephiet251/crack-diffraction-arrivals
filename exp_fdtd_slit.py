"""Rigid against soft: does the grazing arrival exist?

A straight slit, a point source on one side and a receiver on the other.  The
geodesics are: round one tip, round the other, and reach the far tip by
travelling along the slit and diffract there.  The last is the kind of
arrival the reconstruction lives on, and the integral-equation computation
with a sound-soft crack shows it is absent.  Here the same configuration is
run in the time domain with a rigid crack, where the field on the crack does
not vanish, and with a soft one for comparison; the soft run also checks the
scheme against the spectrally accurate solver.
"""
import numpy as np
from wave_fdtd import Grid, ricker

H = 0.00625
DT = 0.45*H
NT = int(round(7.0/DT))
F0 = 4.0                                   # ricker, central wavenumber ~2 pi f0
A = np.array([-1.0, 0.0])
B = np.array([1.0, 0.0])
SRC = np.array([-0.2, -1.0])
REC = np.array([0.5, 0.9])
d = lambda p, q: float(np.linalg.norm(p-q))
L = d(A, B)
T = {"tip B (m=1)": d(SRC, B)+d(B, REC),
     "tip A (m=1)": d(SRC, A)+d(A, REC),
     "B via A, grazing (m=2)": d(SRC, A)+L+d(B, REC),
     "A via B, grazing (m=2)": d(SRC, B)+L+d(A, REC)}
print("geodesics")
for nm, t in sorted(T.items(), key=lambda kv: kv[1]):
    print("   %-24s t=%.4f" % (nm, t))

t = np.arange(NT)*DT
pulse = ricker(t, 0.9/F0, F0)
print("\ngrid %d x %d, dt %.5f, %d steps, ricker f0=%g (k ~ %.1f)"
      % (int(6.4/H), int(6.4/H), DT, NT, F0, 2*np.pi*F0))

for mode in ("rigid", "soft"):
    g = Grid(-3.2, 3.2, -3.2, 3.2, H)
    xa, xb, yl = g.add_crack(A[0], B[0], 0.0)
    if mode == "soft":
        # a zero-thickness soft screen: hold the pressure antisymmetric across
        # the faces the crack covers, which is p = 0 on the crack
        jj = int(round((0.0-g.y0)/H))
        soft = np.where(g.rigid[:, jj])[0]
        g.rigid[:] = False
    sc = g.cell(*SRC)
    rc = [g.cell(*REC)]
    if mode == "soft":
        p, vx, vy = g.p, g.vx, g.vy
        dmp = np.exp(-g.damp*DT)
        out = np.zeros(NT)
        for n in range(NT):
            vx[1:-1, :] -= (DT/H)*(p[1:, :]-p[:-1, :])
            vy[:, 1:-1] -= (DT/H)*(p[:, 1:]-p[:, :-1])
            p -= (DT/H)*((vx[1:, :]-vx[:-1, :])+(vy[:, 1:]-vy[:, :-1]))
            p[soft, jj] = 0.0
            p[soft, jj-1] = 0.0
            p[sc] += pulse[n]
            p *= dmp
            out[n] = p[rc[0]]
        trace = out[:, None]
    else:
        trace = g.run(NT, DT, sc, pulse, rc)
    np.savez("fdtd_%s.npz" % mode, t=t, trace=trace[:, 0])
    s = trace[:, 0]
    env = np.abs(s)
    print("\n%s crack: amplitude of the trace at the geodesic times" % mode)
    ref = None
    for nm, tt in sorted(T.items(), key=lambda kv: kv[1]):
        i0 = int(tt/DT)
        w = slice(max(0, i0-int(0.25/DT)), i0+int(0.25/DT))
        pk = float(env[w].max())
        if ref is None:
            ref = pk
        print("   %-24s t=%.4f   peak %.3e   relative %.3e"
              % (nm, tt, pk, pk/ref))
