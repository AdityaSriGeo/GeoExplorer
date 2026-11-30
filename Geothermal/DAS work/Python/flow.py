"""Flow monitoring in wells with DAS. Python version of MATLAB/DASFlow.m
(Hartog 2017, Section 9.5.1)."""
import numpy as np
from das_tools import freq_axis, nextpow2


def _peak_lag(r, lags):
    k = int(np.argmax(r))
    if k == 0 or k == r.size - 1:
        return lags[k]
    den = r[k - 1] - 2 * r[k] + r[k + 1]
    return lags[k] + 0.5 * (r[k - 1] - r[k + 1]) / den * (lags[1] - lags[0])


def _xcorr8(C, mL):
    """Correlation at lags -mL..mL samples, 8x interpolated by zero-padding."""
    n = C.size
    r = np.real(np.fft.ifft(np.r_[C[:n // 2], np.zeros(7 * n), C[n // 2:]]))
    return np.r_[r[-8 * mL:], r[:8 * mL + 1]]


def tube_wave_speeds(X, dt, z, zc, half_win, min_sep, max_lag):
    """Down- and up-going tube-wave speeds per depth window (centres zc).
    Waves are separated by the sign of f*k in each window (plus 40 m) and
    4096-sample Hann segments; the centre channel is correlated with channels
    min_sep..half_win below it; speeds from the slope of lag vs distance.
    Data must not be spatially aliased (f_max < c/(2 dz))."""
    nseg = 4096
    ns = X.shape[1] // nseg
    mL = int(round(max_lag / dt))
    lags = np.arange(-8 * mL, 8 * mL + 1) / 8
    hw = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(nseg) / (nseg - 1))
    fA = freq_axis(nseg, dt)
    dzc = z[1] - z[0]
    c_dn, c_up = np.full(len(zc), np.nan), np.full(len(zc), np.nan)
    for w, zcw in enumerate(zc):
        ic = int(np.argmin(np.abs(z - zcw)))
        chs = np.flatnonzero(np.abs(z - z[ic]) <= half_win + 40)
        js = np.flatnonzero((z - z[ic] <= half_win) & (z - z[ic] >= min_sep))
        if js.size < 3:
            continue
        nk = nextpow2(4 * chs.size)
        sgn = np.sign(freq_axis(nk, dzc)[:, None] * fA[None, :])
        icl = int(np.flatnonzero(chs == ic)[0])
        jl = np.searchsorted(chs, js)
        CD = np.zeros((js.size, nseg), complex)
        CU = np.zeros((js.size, nseg), complex)
        for b in range(ns):
            Fk = np.fft.fft(np.fft.fft(X[chs, b * nseg:(b + 1) * nseg] * hw, nk, axis=0), axis=1)
            Dn = np.fft.ifft(Fk * (sgn < 0), axis=0)
            Up = np.fft.ifft(Fk * (sgn > 0), axis=0)
            CD += Dn[jl] * np.conj(Dn[icl])
            CU += Up[jl] * np.conj(Up[icl])
        lagD = np.array([_peak_lag(_xcorr8(CD[q], mL), lags) * dt for q in range(js.size)])
        lagU = np.array([_peak_lag(_xcorr8(CU[q], mL), lags) * dt for q in range(js.size)])
        d = z[js] - z[ic]
        c_dn[w] = 1 / (d @ lagD / (d @ d))
        c_up[w] = 1 / (d @ (-lagU) / (d @ d))
    return c_dn, c_up


def doppler(c_dn, c_up):
    """Flow speed (up positive) and sound speed: waves move at c + v with the
    flow, c - v against it."""
    return (c_up - c_dn) / 2, (c_up + c_dn) / 2


def tube_wave_speed(alpha, F):
    """White (1983) tube wave 1/cT^2 = rho (1/K + 1/mu), Wood (1930) mixture."""
    alpha = np.asarray(alpha, float)
    K = 1 / (alpha / F["Kg"] + (1 - alpha) / F["Kl"])
    rho = alpha * F["rhog"] + (1 - alpha) * F["rhol"]
    return 1 / np.sqrt(rho * (1 / K + 1 / F["mu"]))


def gas_fraction(cT, F):
    """Gas fraction on the low-gas branch (0-10%) by bisection."""
    out = np.full(np.shape(cT), np.nan)
    for i, c in enumerate(np.ravel(cT)):
        if not np.isfinite(c):
            continue
        f = lambda a: tube_wave_speed(a, F) - c
        if f(0) < 0:
            out.flat[i] = 0
            continue
        if f(0.1) > 0:
            continue
        lo, hi = 0.0, 0.1
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        out.flat[i] = 0.5 * (lo + hi)
    return out


def band_energy(X, dt, bands):
    """rms per channel in each frequency band (rows of bands, Hz)."""
    nt = X.shape[1]
    f = np.arange(nt) / (nt * dt)
    P = np.abs(np.fft.fft(X, axis=1)) ** 2 / nt ** 2 * 2
    return np.column_stack([np.sqrt(P[:, (f >= b[0]) & (f < b[1])].sum(axis=1)) for b in bands])


def low_frequency(X, dt, fc, decim, ref=None):
    """LF-DAS: common mode (median over reference channels ref) removed,
    low-pass/decimate, integrate strain rate to strain. Use quiet reference
    channels: a median over all channels is shifted by about (signal channels
    / all channels) x noise std, and integration turns that into a bias."""
    from das_tools import mov_centered
    if ref is None:
        ref = np.ones(X.shape[0], bool)
    X = X - np.median(X[ref], axis=0, keepdims=True)
    Xs = mov_centered(X, decim, "mean")
    Y = np.cumsum(Xs[:, ::decim], axis=1) * dt * decim
    tY = np.arange(Y.shape[1]) * dt * decim
    if fc < 0.5 / (dt * decim):
        Y = mov_centered(Y, max(1, int(round(1 / (fc * dt * decim)))), "mean")
    return Y, tY


def thermal_strain_coeff(P):
    """Strain giving the same optical phase as 1 K: (dn/dT + n alpha)/(n xi)."""
    return (1e-5 + P["n"] * 0.55e-6) / (P["n"] * P["xi"])


def front_velocity(Y, tY, z, thr, sep):
    """Speed of a thermal front: threshold-crossing arrival per channel, then
    speed from channels sep metres apart (upward flow)."""
    n = Y.shape[0]
    tA = np.full(n, np.nan)
    for j in range(n):
        y = Y[j] - Y[j, 0]
        yf = np.median(y[-11:])
        if abs(yf) < np.finfo(float).eps:
            continue
        y = y / yf
        k = np.flatnonzero(y >= thr)
        if k.size == 0 or k[0] == 0:
            continue
        k = k[0]
        tA[j] = tY[k - 1] + (thr - y[k - 1]) / (y[k] - y[k - 1]) * (tY[k] - tY[k - 1])
    g = int(round(sep / (z[1] - z[0])))
    v = np.full(n, np.nan)
    v[g // 2:n - g // 2] = -sep / (tA[g:] - tA[:n - g])
    return v, tA
