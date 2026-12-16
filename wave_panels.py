"""Scattering by a sound-soft open polygonal arc in two dimensions.

The crack is modelled as an open arc on which the total field vanishes, which
blocks it exactly as the admissible-path model does and carries the same
diffraction orders.  With the single-layer representation

    u^s(x) = int_Gamma Phi_k(x,y) phi(y) ds(y),      Phi_k = (i/4) H_0^(1)(k|x-y|),

the boundary condition u^s = -u^i on Gamma is a first-kind integral equation
with a logarithmic kernel.  The density blows up like the inverse square root
of the distance to a tip and has a weaker singularity at a corner, so the
panels are graded towards the tips and the corners; the field itself, which is
all we read off, converges well before the density does.

Panels are flat and the density is taken constant on each.  The entry of the
matrix for a panel containing the singularity is computed from

    Phi_k(r) = -(1/2pi) log r + S(r),     S continuous,

the log integrated exactly over the panel and S at the panel's own scale; the
other entries use Gauss-Legendre points.  Since Phi_k depends on k only
through k*r, every distance is computed once and reused for every wavenumber.
"""
import numpy as np
from scipy.special import hankel1
from numpy.polynomial.legendre import leggauss

EULER = 0.5772156649015329


def graded(n, q):
    """n+1 nodes on [0,1], clustered at 0 with exponent q."""
    t = np.linspace(0.0, 1.0, n+1)
    return t**q


def mesh(verts, npanel, q_tip=2.0, q_corner=1.5):
    """Panel endpoints along the arc through verts, graded at both ends of
    every segment: at a tip because the density blows up, at a corner because
    it is singular there too."""
    verts = np.asarray(verts, float)
    nseg = len(verts)-1
    L = np.linalg.norm(np.diff(verts, axis=0), axis=1)
    share = np.maximum(2, np.round(npanel*L/L.sum()).astype(int))
    pts = []
    for s in range(nseg):
        a, b = verts[s], verts[s+1]
        n = share[s]
        half = n//2
        qa = q_tip if s == 0 else q_corner
        qb = q_tip if s == nseg-1 else q_corner
        left = 0.5*graded(half, qa)
        right = 1.0-0.5*graded(n-half, qb)[::-1]
        xi = np.unique(np.concatenate([left, right]))
        for i in range(len(xi)-1):
            pts.append((a+xi[i]*(b-a), a+xi[i+1]*(b-a)))
    P0 = np.array([p[0] for p in pts])
    P1 = np.array([p[1] for p in pts])
    h = np.linalg.norm(P1-P0, axis=1)
    mid = 0.5*(P0+P1)
    return P0, P1, mid, h


class Screen:
    def __init__(self, verts, npanel=400, ngauss=6):
        self.verts = np.asarray(verts, float)
        self.P0, self.P1, self.mid, self.h = mesh(verts, npanel)
        self.N = len(self.h)
        xg, wg = leggauss(ngauss)
        self.xg, self.wg = 0.5*(xg+1.0), 0.5*wg          # on [0,1]
        # quadrature points of every panel, and their distances to every
        # collocation point; these do not depend on the wavenumber
        Q = self.P0[:, None, :] + self.xg[None, :, None]*(
            self.P1-self.P0)[:, None, :]                  # (N, g, 2)
        self.Q = Q
        self.R = np.linalg.norm(self.mid[:, None, None, :]-Q[None, :, :, :],
                                axis=3)                   # (N, N, g)
        self.W = (self.wg[None, :]*self.h[:, None])        # (N, g)
        # the self interaction is computed separately, so put a harmless
        # distance on the diagonal and overwrite the diagonal of the matrix
        d = np.arange(self.N)
        self.R[d, d, :] = 1.0

    # ---------------------------------------------------------------- kernel
    @staticmethod
    def phi(k, r):
        return 0.25j*hankel1(0, k*r)

    def diag(self, k):
        """int over a panel of Phi_k, the collocation point at its midpoint."""
        h = self.h
        # -(1/2pi) * int log r  over the panel, singularity at the centre
        logpart = -(1.0/np.pi)*(0.5*h)*(np.log(0.5*h)-1.0)
        # S(r) = Phi_k(r) + (1/2pi) log r, continuous; take it at r = h/4
        r0 = 0.25*h
        S = self.phi(k, r0)+np.log(r0)/(2.0*np.pi)
        return logpart + h*S

    def matrix(self, k):
        A = np.einsum("mng,ng->mn", self.phi(k, self.R), self.W)
        A[np.diag_indices(self.N)] = self.diag(k)
        return A

    # ------------------------------------------------------------- the field
    def solve(self, k, src):
        src = np.asarray(src, float)
        b = -self.phi(k, np.linalg.norm(self.mid-src, axis=1))
        return np.linalg.solve(self.matrix(k), b)

    def field(self, k, src, rec, dens=None):
        """Total field at the receivers."""
        rec = np.atleast_2d(np.asarray(rec, float))
        if dens is None:
            dens = self.solve(k, src)
        Rr = np.linalg.norm(rec[:, None, None, :]-self.Q[None, :, :, :], axis=3)
        us = np.einsum("rng,ng,n->r", self.phi(k, Rr), self.W, dens)
        ui = self.phi(k, np.linalg.norm(rec-src, axis=1))
        return ui+us


def sweep(scr, ks, src, rec):
    """Total field at the receivers for every wavenumber."""
    out = np.zeros((len(ks), len(np.atleast_2d(rec))), complex)
    for i, k in enumerate(ks):
        out[i] = scr.field(k, src, rec)
    return out
