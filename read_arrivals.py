"""Reading arrivals and their orders out of a computed field.

The field at a receiver, as a function of the wavenumber, is a sum of terms
A_j(k) e^{i k t_j}, one for each admissible geodesic from the source, with t_j
its length.  Transforming to the conjugate variable separates them, and a
Gaussian window centred at a wavenumber k_c isolates one term and returns
A_j(k_c): for a window of width sigma,

    int W(k) A(k) e^{i k t_j} e^{-i k t_j} dk  =  A(k_c) sigma sqrt(2 pi)

to leading order, so the height of the peak divided by that factor is the
amplitude at k_c.  The slope of log |A_j| against log k is then the order of
the arrival, which geometrical optics predicts to be -(1+m)/2 in the plane:
one half from the point source and one half from each diffraction.
"""
import numpy as np


def trace(ks, u, taus, window="hann"):
    """Transform the field to the conjugate variable."""
    if window == "hann":
        w = 0.5*(1.0-np.cos(2*np.pi*(np.arange(len(ks))+0.5)/len(ks)))
    else:
        w = np.ones(len(ks))
    dk = ks[1]-ks[0]
    return (w*u) @ np.exp(-1j*np.outer(ks, taus)) * dk


def peaks(taus, U, tmin=0.0, rel=0.05):
    a = np.abs(U)
    out = []
    for i in range(1, len(a)-1):
        if taus[i] < tmin:
            continue
        if a[i] >= a[i-1] and a[i] > a[i+1] and a[i] > rel*a.max():
            # parabolic refinement
            d = 0.5*(a[i-1]-a[i+1])/(a[i-1]-2*a[i]+a[i+1]+1e-300)
            out.append((taus[i]+d*(taus[1]-taus[0]), a[i]))
    return out


def amplitude(ks, u, t0, kc, sigma):
    """|A(kc)| for the arrival at t0, by a Gaussian window at kc."""
    w = np.exp(-0.5*((ks-kc)/sigma)**2)
    dk = ks[1]-ks[0]
    val = np.sum(w*u*np.exp(-1j*ks*t0))*dk
    return abs(val)/(sigma*np.sqrt(2*np.pi))


def refine_time(ks, u, t0, kc, sigma, half=0.08, n=241):
    """The time maximizing the windowed amplitude near t0."""
    tt = np.linspace(t0-half, t0+half, n)
    w = np.exp(-0.5*((ks-kc)/sigma)**2)
    dk = ks[1]-ks[0]
    v = np.abs((w*u) @ np.exp(-1j*np.outer(ks, tt)))*dk
    return float(tt[int(np.argmax(v))])


def fit_order(ks, u, t0, kcs, sigma, track=True):
    """Fit log|A| against log k; returns the slope, its error and the data."""
    a, kk = [], []
    t = t0
    for kc in kcs:
        if track:
            t = refine_time(ks, u, t, kc, sigma)
        a.append(amplitude(ks, u, t, kc, sigma))
        kk.append(kc)
    a = np.array(a); kk = np.array(kk)
    good = a > 0
    x = np.log(kk[good]); y = np.log(a[good])
    A = np.vstack([x, np.ones_like(x)]).T
    sol, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    yhat = A @ sol
    dof = max(1, len(x)-2)
    s2 = float(np.sum((y-yhat)**2)/dof)
    cov = s2*np.linalg.inv(A.T @ A)
    return float(sol[0]), float(np.sqrt(cov[0, 0])), kk, a
