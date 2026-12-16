"""Scattering by a sound-hard straight slit.

A rigid crack is what the admissible-path model needs: the field on it does
not vanish, so a ray that reaches a cone point along the crack still carries
something and the grazing arrivals the reconstruction uses survive.  The
boundary condition is on the normal derivative and the natural integral
equation is hypersingular, but for a FLAT screen it reduces to the
single-layer operator already at hand.  With the screen on a line, the double
layer is minus the normal derivative of the single layer, and off the screen
the single-layer potential solves the Helmholtz equation, so

    d(u^s)/dn = (d^2/ds^2 + k^2) S phi ,

s being arclength along the screen.  The Neumann condition therefore reads

    (d^2/ds^2 + k^2) S phi = - d(u^i)/dn     on the screen,

one differential operator applied to the operator of the soft problem.  The
density of a rigid screen is the jump of the field across it, which vanishes
like the square root of the distance to a tip, so in the parametrization
z(t) = M + (L/2) cos t e the unknown psi(t) = phi(z(t)) (L/2) sin t vanishes
at t = 0 and t = pi; dropping those two values makes the collocated system
square.  The nodes (L/2) cos(j pi / n) are Chebyshev points, so d^2/ds^2 is
the Chebyshev second-derivative matrix.
"""
import numpy as np
from scipy.special import hankel1
from wave_slit_soft import Slit


def cheb(n):
    """Differentiation matrix on x_j = cos(j pi / n), j = 0 .. n."""
    x = np.cos(np.pi*np.arange(n+1)/n)
    c = np.hstack([2.0, np.ones(n-1), 2.0])*(-1.0)**np.arange(n+1)
    X = np.tile(x, (n+1, 1)).T
    dX = X-X.T
    D = np.outer(c, 1.0/c)/(dX+np.eye(n+1))
    D -= np.diag(D.sum(axis=1))
    return D, x


class HardSlit:
    def __init__(self, A, B, n=96):
        self.soft = Slit(A, B, n=n)
        self.n = n
        self.L = self.soft.L
        self.z = self.soft.z
        D, x = cheb(n)
        self.D2 = (2.0/self.L)**2 * (D @ D)
        self.s = 0.5*self.L*x                      # arclength along the screen
        self.e = (np.asarray(B, float)-np.asarray(A, float))/self.L
        self.nrm = np.array([-self.e[1], self.e[0]])

    def matrix(self, k):
        S = self.soft.matrix(k)                    # (n+1) x (n+1)
        T = (self.D2 + k*k*np.eye(self.n+1)) @ S
        return T[1:self.n, 1:self.n]               # psi vanishes at both tips

    def rhs(self, k, src):
        src = np.asarray(src, float)
        X = self.z[:self.n+1]
        d = X-src
        R = np.linalg.norm(d, axis=1)
        dn = (d @ self.nrm)/R
        # d/dn of (i/4) H_0^(1)(kR) is -(i/4) k H_1^(1)(kR) * dR/dn
        g = -0.25j*k*hankel1(1, k*R)*dn
        return -g[1:self.n]

    def solve(self, k, src):
        psi = np.zeros(self.n+1, complex)
        psi[1:self.n] = np.linalg.solve(self.matrix(k), self.rhs(k, src))
        return psi

    def field(self, k, src, rec, psi=None):
        rec = np.atleast_2d(np.asarray(rec, float))
        if psi is None:
            psi = self.solve(k, src)
        X = self.z[:self.n+1]
        w = np.full(self.n+1, np.pi/self.n)
        w[0] *= 0.5
        w[self.n] *= 0.5
        d = rec[:, None, :]-X[None, :, :]
        R = np.linalg.norm(d, axis=2)
        dn = (d @ self.nrm)/R
        # u^s = - d/dx2 (S phi) = + (i/4) k H_1^(1)(kR) dR/dn  integrated
        K = 0.25j*k*hankel1(1, k*R)*dn
        us = (K*w[None, :]) @ psi
        ui = 0.25j*hankel1(0, k*np.linalg.norm(rec-src, axis=1))
        return ui+us

    def normal_derivative(self, k, src, rec, psi=None):
        """For checking: d(u)/dn at points off the screen."""
        if psi is None:
            psi = self.solve(k, src)
        h = 1e-5
        rec = np.atleast_2d(np.asarray(rec, float))
        up = self.field(k, src, rec+h*self.nrm, psi)
        um = self.field(k, src, rec-h*self.nrm, psi)
        return (up-um)/(2*h)
