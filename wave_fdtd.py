"""A time-domain computation with a rigid crack, to see the grazing arrivals.

The integral-equation computation models the crack as sound-soft, and there
the field vanishes on the crack, so a ray that reaches a cone point by
travelling along the crack carries nothing and the corresponding arrival is
absent.  The arrivals the reconstruction uses are often of exactly that kind:
on a coiled crack the geodesic to a buried vertex reaches it along the
segment that ends there.  What the model needs is therefore a sound-hard
crack, on which the field does not vanish and a grazing ray survives.

A hypersingular integral equation is the clean way to compute that; a
staggered-grid time-domain scheme is the cheap one, and it is enough to
decide whether the arrival is there.  Pressure sits at cell centres and the
two velocity components on the faces between them, so a rigid zero-thickness
crack is imposed exactly by holding the normal velocity at zero on the faces
it covers, with no staircasing as long as the crack lies along a grid line.
The outer boundary carries a damping layer.
"""
import numpy as np


class Grid:
    def __init__(self, x0, x1, y0, y1, h, pad=40):
        self.h = h
        self.nx = int(round((x1-x0)/h))
        self.ny = int(round((y1-y0)/h))
        self.x0, self.y0 = x0, y0
        self.xc = x0+(np.arange(self.nx)+0.5)*h
        self.yc = y0+(np.arange(self.ny)+0.5)*h
        self.p = np.zeros((self.nx, self.ny))
        self.vx = np.zeros((self.nx+1, self.ny))
        self.vy = np.zeros((self.nx, self.ny+1))
        self.rigid = np.zeros((self.nx, self.ny+1), bool)
        d = np.zeros((self.nx, self.ny))
        for i, a in enumerate((self.xc-x0, x1-self.xc)):
            t = np.clip((pad*h-a)/(pad*h), 0, 1)
            d += (t**3)[:, None]
        for a in (self.yc-y0, y1-self.yc):
            t = np.clip((pad*h-a)/(pad*h), 0, 1)
            d += (t**3)[None, :]
        self.damp = 6.0*d

    def cell(self, x, y):
        return (int(round((x-self.x0)/self.h-0.5)),
                int(round((y-self.y0)/self.h-0.5)))

    def add_crack(self, xa, xb, y):
        """A rigid segment along the horizontal grid line nearest to y."""
        j = int(round((y-self.y0)/self.h))
        ia = int(np.searchsorted(self.xc, xa))
        ib = int(np.searchsorted(self.xc, xb))
        self.rigid[ia:ib, j] = True
        return (self.xc[ia], self.xc[ib-1], self.y0+j*self.h)

    def run(self, nt, dt, src_cell, pulse, rec_cells):
        h = self.h
        p, vx, vy = self.p, self.vx, self.vy
        out = np.zeros((nt, len(rec_cells)))
        dmp = np.exp(-self.damp*dt)
        for n in range(nt):
            vx[1:-1, :] -= (dt/h)*(p[1:, :]-p[:-1, :])
            vy[:, 1:-1] -= (dt/h)*(p[:, 1:]-p[:, :-1])
            vy[self.rigid] = 0.0
            p -= (dt/h)*((vx[1:, :]-vx[:-1, :])+(vy[:, 1:]-vy[:, :-1]))
            p[src_cell] += pulse[n]
            p *= dmp
            for r, c in enumerate(rec_cells):
                out[n, r] = p[c]
        return out


def ricker(t, t0, f0):
    a = (np.pi*f0*(t-t0))**2
    return (1.0-2.0*a)*np.exp(-a)
