"""Reading the orders by fitting the whole band at once.

Windowing in the conjugate variable cannot separate two arrivals closer than
the inverse width of the window, and widening the window makes the amplitude
vary across it.  Both troubles disappear if the model is fitted directly:

    u(k)  =  sum_j  c_j k^{-p_j} e^{i k t_j},

with the times t_j known from the geometry, the complex coefficients c_j and
the orders p_j free.  The arrivals are separated by their phases, which are
exactly known, so arrivals of very different size are handled as easily as
comparable ones, and each p_j is read off a single fit over the whole band.
Geometrical optics predicts p_j = (1+m_j)/2 in the plane.
"""
import numpy as np
from scipy.optimize import least_squares


def model(ks, ts, c, p, b=None):
    """The leading term of each arrival, optionally with the first correction
    in the inverse wavenumber, which an expansion in k always carries and
    which otherwise biases the fitted order at moderate k."""
    K = ks[:, None]
    amp = c[None, :]*K**(-p[None, :])
    if b is not None:
        amp = amp*(1.0+b[None, :]/K)
    return (amp*np.exp(1j*K*ts[None, :])).sum(axis=1)


def fit(ks, u, ts, p0=None, fix=None, refine_t=True, corr=False):
    """Least squares for the coefficients, the orders and, if asked, the times."""
    J = len(ts)
    ts = np.asarray(ts, float)
    if p0 is None:
        p0 = np.full(J, 1.0)
    p0 = np.asarray(p0, float)
    scale = np.abs(u).max()

    def unpack(v):
        c = v[:J]+1j*v[J:2*J]
        i = 2*J
        if fix is None:
            p = v[i:i+J]
            i += J
        else:
            p = np.asarray(fix, float)
        if corr:
            b = v[i:i+2*J][:J]+1j*v[i:i+2*J][J:]
            i += 2*J
        else:
            b = None
        t = ts+v[i:i+J] if refine_t else ts
        return c, p, t, b

    def res(v):
        c, p, t, b = unpack(v)
        r = (model(ks, t, c, p, b)-u)/scale
        return np.concatenate([r.real, r.imag])

    n = 2*J + (0 if fix is not None else J) + (2*J if corr else 0) \
        + (J if refine_t else 0)
    v0 = np.zeros(n)
    v0[:J] = np.abs(u).mean()*ks.mean()**p0[0]
    if fix is None:
        v0[2*J:3*J] = p0
    lo = np.full(n, -np.inf)
    hi = np.full(n, np.inf)
    if fix is None:
        lo[2*J:3*J] = 0.0
        hi[2*J:3*J] = 9.0
    if refine_t:
        s = 2*J + (0 if fix is not None else J) + (2*J if corr else 0)
        lo[s:s+J] = -0.05
        hi[s:s+J] = 0.05
    out = least_squares(res, v0, bounds=(lo, hi), xtol=1e-14, ftol=1e-14,
                        max_nfev=40000)
    c, p, t, b = unpack(out.x)
    r = model(ks, t, c, p, b)-u
    rel = float(np.linalg.norm(r)/np.linalg.norm(u))
    # one standard error for each order, from the linearized problem
    err = np.full(J, np.nan)
    try:
        Jm = out.jac
        dof = max(1, len(out.fun)-len(out.x))
        s2 = float(np.sum(out.fun**2)/dof)
        cov = s2*np.linalg.pinv(Jm.T @ Jm)
        if fix is None:
            err = np.sqrt(np.abs(np.diag(cov)[2*J:3*J]))
    except Exception:
        pass
    return dict(c=c, p=p, t=t, rel=rel, err=err, out=out)
