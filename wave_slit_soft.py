"""Scattering by a sound-soft straight slit, by a trigonometric Nystrom method.

The slit is parametrized by z(t) = M + (L/2) cos t e, t in [0, pi].  The
density blows up like the inverse square root of the distance to a tip, and
the substitution absorbs it: the unknown

    psi(t) = (density)(z(t)) (L/2) sin t

is smooth, and the single-layer equation reads

    int_0^pi Phi_k(|z(tau)-z(t)|) psi(t) dt = -u^i(z(tau)).

Since |z(tau)-z(t)| = L |sin((tau+t)/2) sin((tau-t)/2)|, both the kernel and
psi extend to [0, 2pi] unchanged under t -> 2pi - t, so the integral is half
the integral over the full period, where the logarithm of the kernel splits
into the two periodic pieces log(4 sin^2((tau-t)/2)) and
log(4 sin^2((tau+t)/2)), each multiplied by the analytic factor J_0(k r), and
an analytic remainder.  The Martensen-Kussmaul rule integrates the first two
exactly for trigonometric polynomials and the trapezoidal rule takes the
third, so the scheme converges geometrically.  The even symmetry makes the
full system singular, and it is reduced to the n+1 independent values of psi.
"""
import numpy as np
from scipy.special import hankel1, jv, yn

EULER = 0.5772156649015329


def mk_coeff(n):
    """R_m with sum_j R_{i-j} f(t_j) = int log(4 sin^2((t_i-t)/2)) f(t) dt for
    t_j = j pi / n, j = 0 .. 2n-1."""
    m = np.arange(2*n)
    d = m*np.pi/n
    R = np.zeros(2*n)
    for p in range(1, n):
        R += np.cos(p*d)/p
    R += np.cos(n*d)/(2*n)
    return -(2*np.pi/n)*R


class Slit:
    def __init__(self, A, B, n=96):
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

    def _blocks(self, k):
        r = self.r
        kr = k*r
        J0 = jv(0, kr)
        with np.errstate(divide="ignore", invalid="ignore"):
            Yt = np.where(kr > 0,
                          yn(0, np.maximum(kr, 1e-300))
                          - (2/np.pi)*(np.log(np.maximum(kr, 1e-300)/2)
                                       + EULER)*J0,
                          0.0)
        G = 0.25j*J0 - 0.25*Yt \
            - (1.0/(2*np.pi))*J0*(np.log(k/2)+EULER+np.log(self.L)
                                  - 2*np.log(2.0))
        A = 0.5*(-(1.0/(4*np.pi))*J0*(self.Rm+self.Rp)
                 + (np.pi/self.n)*G)
        return A

    def matrix(self, k):
        n = self.n
        A = self._blocks(k)
        # reduce to the even part: columns j and 2n-j carry the same unknown
        B = np.zeros((2*n, n+1), complex)
        B[:, 0] = A[:, 0]
        B[:, n] = A[:, n]
        for j in range(1, n):
            B[:, j] = A[:, j]+A[:, 2*n-j]
        return B[:n+1, :]

    def solve(self, k, src):
        src = np.asarray(src, float)
        b = -0.25j*hankel1(0, k*np.linalg.norm(self.z[:self.n+1]-src, axis=1))
        return np.linalg.solve(self.matrix(k), b)

    def field(self, k, src, rec, psi=None):
        rec = np.atleast_2d(np.asarray(rec, float))
        if psi is None:
            psi = self.solve(k, src)
        n = self.n
        rr = np.linalg.norm(rec[:, None, :]-self.z[None, :n+1, :], axis=2)
        P = 0.25j*hankel1(0, k*rr)
        w = np.full(n+1, np.pi/n)
        w[0] *= 0.5
        w[n] *= 0.5
        us = (P*w[None, :]) @ psi
        ui = 0.25j*hankel1(0, k*np.linalg.norm(rec-src, axis=1))
        return ui+us
