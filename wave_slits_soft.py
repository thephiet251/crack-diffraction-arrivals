"""Scattering by several disjoint sound-soft straight slits.

Each slit is treated as in the one-slit case: the parametrization
z(t) = M + (L/2) cos t e absorbs the inverse-square-root density at its two
tips, and the self-interaction block is taken by the Martensen-Kussmaul rule
for the two periodic logarithms together with the trapezoidal rule for the
analytic remainder.  Two different slits are disjoint, so the block coupling
them has no singularity at all and the trapezoidal rule alone is spectrally
accurate there.

Two slits are what is needed to test a double diffraction that is not
grazing: on a single slit the path joining the two tips runs along the slit,
the second tip sits on the shadow boundary of the first diffraction, and the
amplitude is not the one the grading predicts.  With two slits apart from
each other the chord between a tip of one and a tip of the other is a free
segment and the double diffraction is the generic one.
"""
import numpy as np
from scipy.special import hankel1, jv, yn

EULER = 0.5772156649015329


def mk_coeff(n):
    m = np.arange(2*n)
    d = m*np.pi/n
    R = np.zeros(2*n)
    for p in range(1, n):
        R += np.cos(p*d)/p
    R += np.cos(n*d)/(2*n)
    return -(2*np.pi/n)*R


class Piece:
    def __init__(self, A, B, n):
        self.A = np.asarray(A, float)
        self.B = np.asarray(B, float)
        self.n = n
        M = 0.5*(self.A+self.B)
        d = self.B-self.A
        self.L = float(np.linalg.norm(d))
        e = d/self.L
        t = np.arange(2*n)*np.pi/n
        self.t = t
        self.z = M[None, :]+(0.5*self.L)*np.cos(t)[:, None]*e[None, :]
        i = np.arange(2*n)
        self.r = np.abs(self.L*np.sin(0.5*(t[:, None]+t[None, :]))
                        * np.sin(0.5*(t[:, None]-t[None, :])))
        Rc = mk_coeff(n)
        self.Rm = Rc[(i[:, None]-i[None, :]) % (2*n)]
        self.Rp = Rc[(i[:, None]+i[None, :]) % (2*n)]

    def self_block(self, k):
        kr = k*self.r
        J0 = jv(0, kr)
        with np.errstate(divide="ignore", invalid="ignore"):
            Yt = np.where(kr > 0,
                          yn(0, np.maximum(kr, 1e-300))
                          - (2/np.pi)*(np.log(np.maximum(kr, 1e-300)/2)
                                       + EULER)*J0, 0.0)
        G = 0.25j*J0-0.25*Yt \
            - (1.0/(2*np.pi))*J0*(np.log(k/2)+EULER+np.log(self.L)
                                  - 2*np.log(2.0))
        return 0.5*(-(1.0/(4*np.pi))*J0*(self.Rm+self.Rp)
                    + (np.pi/self.n)*G)

    def cross_block(self, k, other):
        r = np.linalg.norm(self.z[:, None, :]-other.z[None, :, :], axis=2)
        return 0.5*(np.pi/other.n)*(0.25j*hankel1(0, k*r))

    def fold(self, A):
        """Columns j and 2n-j carry the same unknown; rows beyond n are the
        mirror images of rows below it and are dropped."""
        n = self.n
        B = np.zeros((A.shape[0], n+1), complex)
        B[:, 0] = A[:, 0]
        B[:, n] = A[:, n]
        for j in range(1, n):
            B[:, j] = A[:, j]+A[:, 2*n-j]
        return B

    def weights(self):
        w = np.full(self.n+1, np.pi/self.n)
        w[0] *= 0.5
        w[self.n] *= 0.5
        return w


class Slits:
    def __init__(self, segs, n=96):
        if np.isscalar(n):
            n = [n]*len(segs)
        self.pieces = [Piece(a, b, nn) for (a, b), nn in zip(segs, n)]
        self.off = np.cumsum([0]+[p.n+1 for p in self.pieces])

    def matrix(self, k):
        P = self.pieces
        rows = []
        for i, pi in enumerate(P):
            blocks = []
            for j, pj in enumerate(P):
                A = pi.self_block(k) if i == j else pi.cross_block(k, pj)
                blocks.append(pj.fold(A)[:pi.n+1, :])
            rows.append(np.hstack(blocks))
        return np.vstack(rows)

    def solve(self, k, src):
        src = np.asarray(src, float)
        b = np.concatenate([-0.25j*hankel1(
            0, k*np.linalg.norm(p.z[:p.n+1]-src, axis=1)) for p in self.pieces])
        return np.linalg.solve(self.matrix(k), b)

    def field(self, k, src, rec, psi=None):
        rec = np.atleast_2d(np.asarray(rec, float))
        if psi is None:
            psi = self.solve(k, src)
        us = np.zeros(len(rec), complex)
        for i, p in enumerate(self.pieces):
            pv = psi[self.off[i]:self.off[i+1]]
            rr = np.linalg.norm(rec[:, None, :]-p.z[None, :p.n+1, :], axis=2)
            us += ((0.25j*hankel1(0, k*rr))*p.weights()[None, :]) @ pv
        ui = 0.25j*hankel1(0, k*np.linalg.norm(rec-src, axis=1))
        return ui+us
