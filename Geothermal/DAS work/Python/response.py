"""Response of straight and helical fibres to seismic waves, gauge-length
choice and borehole-seismic products. Python version of MATLAB/DASResponse.m
(Hartog 2017, Section 9.1)."""
import numpy as np
from das_tools import ricker


def gauge_filter(k, L):
    """sinc(k L) = sin(pi k L)/(pi k L): response of an average over L
    (gauge length or pulse length) to wavenumber k (cycles/m), Eq. 9.5."""
    return np.sinc(np.asarray(k, float) * L)


def first_notch(V, LG, theta=0.0):
    """First gauge-length notch frequency for speed V at angle theta to the fibre."""
    return np.asarray(V, float) / (np.asarray(LG, float) * np.cos(theta))


def _main_lobe_width(x, y):
    i0 = int(np.argmax(np.abs(y)))
    s = np.sign(y[i0])
    left = np.flatnonzero(s * y[:i0 + 1] <= 0)
    right = np.flatnonzero(s * y[i0:] <= 0)
    i1 = left[-1] if left.size else 0
    i2 = i0 + right[0] if right.size else y.size - 1
    return x[i2] - x[i1]


def gauge_tradeoff(r, n_grid=4000):
    """Relative signal (peak differential phase) and wavelet width vs
    r = LG / dominant wavelength for a Ricker strain wavelet (Figs 9.7-9.8)."""
    x = np.linspace(-3, 3, n_grid)
    dx = x[1] - x[0]
    ric = (1 - 2 * np.pi ** 2 * x ** 2) * np.exp(-np.pi ** 2 * x ** 2)
    cr = np.concatenate([[0], np.cumsum(ric) * dx])
    w0 = _main_lobe_width(x, ric)
    amp, width = [], []
    for ri in np.atleast_1d(r):
        n = max(1, int(round(ri / dx)))
        g = cr[n:] - cr[:-n]
        xg = x[:g.size] + n * dx / 2
        amp.append(np.abs(g).max())
        width.append(_main_lobe_width(xg, g) / w0)
    amp = np.array(amp)
    return dict(r=np.atleast_1d(r), amp=amp / amp.max(), width=np.array(width))


def optimum_gauge(V, f0, r_opt, LG_min, step):
    """Gauge length per channel: r_opt x V/f0, at least LG_min, multiples of step."""
    return np.maximum(LG_min, step * np.round(r_opt * np.asarray(V, float) / f0 / step)).astype(int)


def helical_response(theta, alpha, n_phi=360):
    """Mean axial strain over one helix turn (wrap angle alpha) for unit P and
    SV waves at angle theta to the cable axis. At alpha = 54.7 deg the fibre
    senses tr(strain)/3 only (Section 9.1.6)."""
    phi = np.arange(n_phi) * 2 * np.pi / n_phi
    tv = np.column_stack([np.sin(alpha) * np.cos(phi), np.sin(alpha) * np.sin(phi), np.cos(alpha) * np.ones(n_phi)])
    theta = np.atleast_1d(theta)
    p, s = np.zeros(theta.size), np.zeros(theta.size)
    for i, th in enumerate(theta):
        n = np.array([np.sin(th), 0, np.cos(th)])
        q = np.array([np.cos(th), 0, -np.sin(th)])
        p[i] = np.mean((tv @ n) ** 2)
        s[i] = np.mean((tv @ n) * (tv @ q))
    return p, s


def layered_vsp(z, t, top, V, rho, f0, t_shift, wav=None):
    """Zero-offset VSP primaries in a layered medium (plane waves): down-going
    wave with transmission losses and up-going primaries from every interface
    below each receiver. Displacement coefficients in a fixed z axis:
    R = (Z1 - Z2)/(Z1 + Z2), T = 2 Z1/(Z1 + Z2). Returns dict with uDn, uUp,
    T (one-way times), zi, R, TWT."""
    if wav is None:
        wav = lambda tt: ricker(tt, f0)
    z = np.asarray(z, float)
    t = np.asarray(t, float)
    top = np.asarray(top, float)
    V = np.asarray(V, float)
    Z = np.asarray(rho, float) * V
    nl = V.size
    R = (Z[:-1] - Z[1:]) / (Z[:-1] + Z[1:])
    Td = 2 * Z[:-1] / (Z[:-1] + Z[1:])
    Tu = 2 * Z[1:] / (Z[:-1] + Z[1:])
    bnd = np.r_[top, np.inf]
    lay = (z[:, None] >= top[None, :]).sum(axis=1)
    lay[z < top[0]] = 1

    def oneway(zz):
        zz = np.atleast_1d(zz)
        return np.array([np.sum(np.maximum(0, np.minimum(q, bnd[1:]) - bnd[:-1]) / V) for q in zz])

    T = oneway(z) + np.minimum(z, 0) / V[0]
    TWT = 2 * oneway(top[1:])
    ampD = np.ones(z.size)
    for l in range(2, nl + 1):
        ampD[lay >= l] *= Td[l - 2]
    uDn = ampD[:, None] * wav(t[None, :] - t_shift - T[:, None])
    uUp = np.zeros((z.size, t.size))
    for i in range(1, nl):                     # interface i between layers i and i+1
        above = lay <= i
        if not above.any():
            continue
        a = np.prod(Td[:i - 1]) * R[i - 1] * np.ones(above.sum())
        la = lay[above]
        for l in range(i, 1, -1):
            a[la < l] *= Tu[l - 2]
        uUp[above] += a[:, None] * wav(t[None, :] - t_shift - (TWT[i - 1] - T[above][:, None]))
    return dict(uDn=uDn, uUp=uUp, T=T, zi=top[1:], R=R, TWT=TWT)


def corridor_stack(up, dn, t, t_one, t_shift, win, t_max):
    """Corridor stack (Section 9.1.2.1): up-going traces divided by the
    down-going peak within +-5 ms of the direct arrival, shifted by the
    one-way time, muted outside [2 t_one, 2 t_one + win] and stacked."""
    dt = t[1] - t[0]
    tw = np.arange(0, t_max + dt / 2, dt)
    cs = np.zeros(tw.size)
    n_used = np.zeros(tw.size)
    for j in range(up.shape[0]):
        if not np.isfinite(t_one[j]):
            continue
        near = np.flatnonzero(np.abs(t - t_shift - t_one[j]) <= 0.005)
        if near.size == 0:
            continue
        a = dn[j, near[np.argmax(np.abs(dn[j, near]))]]
        if a == 0:
            continue
        x = np.interp(tw, t - t_shift + t_one[j], up[j] / a, left=0, right=0)
        m = (tw >= 2 * t_one[j]) & (tw <= 2 * t_one[j] + win)
        cs[m] += x[m]
        n_used[m] += 1
    return cs / np.maximum(n_used, 1), tw, n_used
