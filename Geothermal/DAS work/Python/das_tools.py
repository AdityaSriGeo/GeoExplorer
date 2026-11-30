"""Processing methods for DAS (distributed acoustic sensing) data.

Python (numpy) version of MATLAB/DASTools.m; the functions and their
behaviour match the MATLAB code one to one.

All data arrays are channels x time samples (nch, nt) of axial strain rate
along the fibre. z is the channel depth (m), dt the sample interval (s).

Pre-processing
    fix_bad_channels   dead / noisy channels replaced by interpolation
    common_mode        noise common to all channels removed (median)
    bandpass           zero-phase band-pass (frequency domain)
    fk_filter          f-k fan filter, removes slow waves (tube waves)
Conversion
    strain_rate_to_strain    time integration
    strain_rate_to_velocity  spatial integration along the fibre
Event detection
    sta_lta, coincidence     STA/LTA + network coincidence trigger
    semblance_scan           semblance along hyperbolic moveouts (Porras et al. 2024)
    template_match           multichannel normalised cross-correlation
Picking, location, magnitude
    aic_pick, pick_phase     AIC onset (Maeda 1985) + envelope-peak refinement
    locate_grid              grid search (distance, depth), L1 misfit, posterior
    log_amplitude            geometry-corrected amplitude for relative magnitude
VSP
    first_breaks, interval_velocity, xcorr_delays, up_down_separation
"""
import numpy as np


# ---------------------------------------------------------------- helpers
def freq_axis(n, d):
    """Signed FFT frequency (or wavenumber) axis, same convention as MATLAB."""
    f = np.arange(n) / (n * d)
    f[f >= 1 / (2 * d)] -= 1 / d
    return f


def ramp(x, a, b):
    """0 for x <= a, 1 for x >= b, sin^2 transition in between."""
    return np.sin(0.5 * np.pi * np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)) ** 2


def ricker(t, f):
    a = (np.pi * f * t) ** 2
    return (1 - 2 * a) * np.exp(-a)


def mov_window(x, before, after, func="sum"):
    """Moving sum or mean along the last axis over [i-before, i+after],
    shrinking the window at the edges (like MATLAB movsum / movmean)."""
    x = np.asarray(x, float)
    n = x.shape[-1]
    c = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, axis=-1)], axis=-1)
    i = np.arange(n)
    lo = np.clip(i - before, 0, n)
    hi = np.clip(i + after + 1, 0, n)
    s = c[..., hi] - c[..., lo]
    return s / (hi - lo) if func == "mean" else s


def mov_centered(x, nw, func="sum"):
    """Centred moving window of length nw (MATLAB convention for even nw)."""
    return mov_window(x, nw // 2, nw - 1 - nw // 2, func)


def envelope(x):
    """|analytic signal| of the rows of x (Hilbert transform by FFT)."""
    x = np.atleast_2d(x)
    n = x.shape[-1]
    h = np.zeros(n)
    if n % 2 == 0:
        h[[0, n // 2]] = 1
        h[1:n // 2] = 2
    else:
        h[0] = 1
        h[1:(n + 1) // 2] = 2
    return np.abs(np.fft.ifft(np.fft.fft(x, axis=-1) * h, axis=-1))


def quantiles(x, p, probs):
    c = np.cumsum(p) / np.sum(p)
    return [x[np.argmax(c >= q)] for q in probs]


def nextpow2(n):
    return int(2 ** np.ceil(np.log2(n)))


def _parabolic(y, m):
    """Sub-sample offset of the maximum at index m of y."""
    if 0 < m < len(y) - 1:
        den = y[m - 1] - 2 * y[m] + y[m + 1]
        if den != 0:
            return 0.5 * (y[m - 1] - y[m + 1]) / den
    return 0.0


# ---------------------------------------------------------------- pre-processing
def fix_bad_channels(X, zthr=6.0):
    """Channels whose robust log-RMS is an outlier are replaced by linear
    interpolation between the nearest good channels."""
    X = X.copy()
    r = np.log(np.sqrt(np.mean(X ** 2, axis=1)) + np.finfo(float).tiny)
    med = np.median(r)
    mad = 1.4826 * np.median(np.abs(r - med))
    bad = np.abs(r - med) > max(zthr * mad, np.log(2))
    good = np.flatnonzero(~bad)
    for b in np.flatnonzero(bad):
        left = good[good < b]
        right = good[good > b]
        if len(left) and len(right):
            i0, i1 = left[-1], right[0]
        elif len(left) >= 2:
            i0, i1 = left[-2], left[-1]
        else:
            i0, i1 = right[0], right[1]
        w = (b - i0) / (i1 - i0)
        X[b] = (1 - w) * X[i0] + w * X[i1]
    return X, bad


def common_mode(X):
    return X - np.median(X, axis=0, keepdims=True)


def bandpass(X, dt, f1, f2):
    nt = X.shape[1]
    nf = nextpow2(2 * nt)
    af = np.abs(freq_axis(nf, dt))
    w = ramp(af, 0.6 * f1, f1) * (1 - ramp(af, f2, 1.3 * f2))
    return np.real(np.fft.ifft(np.fft.fft(X, nf, axis=1) * w, axis=1))[:, :nt]


def fk_filter(X, dt, dz, cmin):
    """Keep waves with apparent velocity |f/k| above cmin (taper cmin/1.3 - cmin)."""
    nch, nt = X.shape
    nk, nf = nextpow2(2 * nch), nextpow2(2 * nt)
    k = freq_axis(nk, dz)[:, None]
    f = freq_axis(nf, dt)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.abs(f / k)
    c[np.isnan(c)] = np.inf
    W = ramp(c, cmin / 1.3, cmin)
    return np.real(np.fft.ifft2(np.fft.fft2(X, (nk, nf)) * W))[:nch, :nt]


# ---------------------------------------------------------------- conversion
def strain_rate_to_strain(X, dt, fmin):
    nt = X.shape[1]
    nf = nextpow2(2 * nt)
    f = freq_axis(nf, dt)
    with np.errstate(divide="ignore", invalid="ignore"):
        H = ramp(np.abs(f), 0.5 * fmin, fmin) / (1j * 2 * np.pi * f)
    H[f == 0] = 0
    return np.real(np.fft.ifft(np.fft.fft(X, nf, axis=1) * H, axis=1))[:, :nt]


def strain_rate_to_velocity(X, dz):
    """d(v_z)/dz = strain rate; cumulative sum along the fibre gives v averaged
    over one gauge length, relative to its mean over channels."""
    V = np.cumsum(X, axis=0) * dz
    return V - V.mean(axis=0, keepdims=True)


# ---------------------------------------------------------------- detection
def sta_lta(X, dt, sta, lta):
    E = X ** 2
    S = mov_window(E, int(round(sta / dt)) - 1, 0, "mean")
    L = mov_window(E, int(round(lta / dt)) - 1, 0, "mean")
    return S / (L + np.finfo(float).eps)


def coincidence(R, t, thr, frac, min_sep, hold):
    """Fraction of channels with STA/LTA > thr (held 'on' for hold seconds)
    exceeds its noise background (median over the record) by more than frac;
    triggers closer than min_sep are merged."""
    dt = t[1] - t[0]
    on_ch = (R > thr).astype(float)
    held = on_ch.copy()
    for s in range(1, int(round(hold / dt)) + 1):
        held[:, s:] = np.maximum(held[:, s:], on_ch[:, :-s])
    f = held.mean(axis=0)
    on = f - np.median(f) > frac
    rise = np.flatnonzero(on & ~np.concatenate([[False], on[:-1]]))
    trig = []
    for i in rise:
        if not trig or t[i] - trig[-1] > min_sep:
            trig.append(t[i])
    return np.array(trig)


def _shift_rows(X, sh):
    """A[j, i] = X[j, i + sh[j]] (zero beyond the end)."""
    n, nt = X.shape
    idx = np.arange(nt)[None, :] + sh[:, None]
    ok = idx < nt
    A = np.take_along_axis(X, np.minimum(idx, nt - 1), axis=1)
    A[~ok] = 0
    return A


def semblance_scan(X, t, z, V, zv_grid, r_grid, win):
    n, nt = X.shape
    dt = t[1] - t[0]
    nw = max(1, int(round(win / dt)))
    out = {"S": np.zeros(nt), "zv": np.zeros(nt), "r": np.zeros(nt)}
    for zv in zv_grid:
        for r in r_grid:
            sh = np.round((np.sqrt(r ** 2 + (z - zv) ** 2) - r) / V / dt).astype(int)
            A = _shift_rows(X, sh)
            num = mov_centered(A.sum(axis=0) ** 2, nw)
            den = n * mov_centered((A ** 2).sum(axis=0), nw)
            S = num / (den + np.finfo(float).eps)
            better = S > out["S"]
            out["S"][better] = S[better]
            out["zv"][better] = zv
            out["r"][better] = r
    return out


def stack_along(X, t, z, V, zv, r):
    dt = t[1] - t[0]
    sh = np.round((np.sqrt(r ** 2 + (z - zv) ** 2) - r) / V / dt).astype(int)
    return _shift_rows(X, sh).mean(axis=0)


def template_match(X, Tm):
    """Normalised cross-correlation of template Tm (n x m) with X (n x nt) on
    every channel, averaged over channels; cc[l] is for the window starting at l."""
    m = Tm.shape[1]
    nt = X.shape[1]
    nfft = nextpow2(nt + m)
    Tm = Tm - Tm.mean(axis=1, keepdims=True)
    Tm = Tm / (np.sqrt((Tm ** 2).sum(axis=1, keepdims=True)) + np.finfo(float).eps)
    num = np.real(np.fft.ifft(np.fft.fft(X, nfft, axis=1) * np.conj(np.fft.fft(Tm, nfft, axis=1)), axis=1))
    num = num[:, :nt - m + 1]
    e = mov_window(X ** 2, 0, m - 1)[:, :nt - m + 1]
    s = mov_window(X, 0, m - 1)[:, :nt - m + 1]
    den = np.sqrt(np.maximum(e - s ** 2 / m, np.finfo(float).eps))
    cc_all = num / den
    return cc_all.mean(axis=0), cc_all


def peak_times(y, t, thr, min_sep):
    """Greedy peak picking: largest first, then mask +-min_sep."""
    y = np.array(y, float)
    tp, vp = [], []
    while True:
        i = int(np.argmax(y))
        if y[i] < thr:
            break
        tp.append(t[i])
        vp.append(y[i])
        y[np.abs(t - t[i]) < min_sep] = -np.inf
    o = np.argsort(tp)
    return np.array(tp)[o], np.array(vp)[o]


# ---------------------------------------------------------------- picking, location
def aic_pick(x):
    """AIC onset picker (Maeda 1985) on the rows of x; returns 0-based indices."""
    x = np.atleast_2d(x)
    N = x.shape[1]
    kk = np.arange(2, N - 1)                       # MATLAB k = 2..N-2 (1-based)
    c1 = np.cumsum(x, axis=1)
    c2 = np.cumsum(x ** 2, axis=1)
    a, b = c1[:, kk - 1], c2[:, kk - 1]
    v1 = (b - a ** 2 / kk) / kk
    v2 = ((c2[:, -1:] - b) - (c1[:, -1:] - a) ** 2 / (N - kk)) / (N - kk)
    eps = np.finfo(float).eps
    aic = kk * np.log(np.maximum(v1, eps)) + (N - kk - 1) * np.log(np.maximum(v2, eps))
    return kk[np.argmin(aic, axis=1)] - 1


def _rms(v):
    return np.sqrt(np.mean(v ** 2))


def pick_phase(X, t, t_pred, half_win, q_win):
    """AIC onset in t_pred +- half_win, refined to the envelope maximum in
    [onset - q_win/2, onset + 2 q_win]; snr = RMS after / RMS before the onset."""
    n, nt = X.shape
    dt = t[1] - t[0]
    nh, nq = int(round(half_win / dt)), int(round(q_win / dt))
    tp = np.full(n, np.nan)
    snr = np.zeros(n)
    for j in range(n):
        i0 = int(round((t_pred[j] - t[0]) / dt))
        a, b = i0 - nh, i0 + nh
        if a - nq < 0 or b + 2 * nq >= nt:
            continue
        k = int(aic_pick(X[j, a:b + 1])[0]) + a
        snr[j] = _rms(X[j, k:k + nq + 1]) / (_rms(X[j, k - nq:k]) + np.finfo(float).eps)
        s0, s1 = k - nq // 2, k + 2 * nq
        lo, hi = max(0, s0 - 50), min(nt, s1 + 51)
        env = envelope(X[j, lo:hi])[0][s0 - lo:s1 - lo + 1]
        m = int(np.argmax(env))
        tp[j] = t[s0 + m] + _parabolic(env, m) * dt
    return tp, snr


def locate_grid(zP, tP, zS, tS, Vp, Vs, r_grid, z_grid):
    """Grid search for distance r and depth zs; origin time = median residual,
    L1 misfit, Laplace posterior with scale b = median |residual| at the best node."""
    RR, ZZ = np.meshgrid(r_grid, z_grid, indexing="ij")
    g = np.column_stack([RR.ravel(), ZZ.ravel()])
    TP = np.sqrt(g[:, :1] ** 2 + (g[:, 1:] - zP[None, :]) ** 2) / Vp
    TS = np.sqrt(g[:, :1] ** 2 + (g[:, 1:] - zS[None, :]) ** 2) / Vs
    res = np.hstack([tP[None, :] - TP, tS[None, :] - TS])
    t0 = np.median(res, axis=1)
    mis = np.abs(res - t0[:, None]).sum(axis=1)
    ib = int(np.argmin(mis))
    b = max(np.median(np.abs(res[ib] - t0[ib])), 1e-5)
    post = np.exp(-(mis - mis[ib]) / b)
    post = (post / post.sum()).reshape(RR.shape)
    return {"r": g[ib, 0], "z": g[ib, 1], "t0": t0[ib], "b": b, "post": post,
            "rCI": quantiles(r_grid, post.sum(axis=1), [0.05, 0.95]),
            "zCI": quantiles(z_grid, post.sum(axis=0), [0.05, 0.95])}


def log_amplitude(X, t, z, tp, ok, r, zs, win):
    """median log10(peak * R / cos^2 theta) of P strain-rate peaks around tp."""
    dt = t[1] - t[0]
    nwin = int(round(win / dt))
    R = np.sqrt(r ** 2 + (z - zs) ** 2)
    c2 = ((z - zs) / R) ** 2
    use = np.flatnonzero(ok & ~np.isnan(tp) & (c2 > 0.5))
    if len(use) == 0:
        return np.nan
    a = np.array([np.max(np.abs(X[j, max(0, int(round((tp[j] - t[0]) / dt)) - nwin):
                                    int(round((tp[j] - t[0]) / dt)) + nwin + 1])) for j in use])
    return np.median(np.log10(a * R[use] / c2[use]))


# ---------------------------------------------------------------- VSP
def first_breaks(X, t, q_win):
    n, nt = X.shape
    dt = t[1] - t[0]
    nq = int(round(q_win / dt))
    E = envelope(X)
    tt = np.full(n, np.nan)
    for j in range(n):
        imax = int(np.argmax(E[j]))
        b = min(nt, imax + nq + 1)
        if b < 10:
            continue
        k = int(aic_pick(X[j, :b])[0])
        seg = np.arange(max(0, k - nq), min(nt, k + 2 * nq + 1))
        m = int(np.argmax(E[j, seg]))
        tt[j] = t[seg[m]] + _parabolic(E[j, seg], m) * dt
    return tt


def interval_velocity(z, tt, win_len):
    """Sliding robust linear regression of t on z: V = 1/slope."""
    dz = z[1] - z[0]
    h = int(round(win_len / dz / 2))
    V = np.full(len(z), np.nan)
    for i in range(h, len(z) - h):
        zz, y = z[i - h:i + h + 1], tt[i - h:i + h + 1]
        ok = ~np.isnan(y)
        if ok.sum() < h:
            continue
        for p_ in range(2):
            A = np.column_stack([zz[ok] - zz[ok].mean(), np.ones(ok.sum())])
            p = np.linalg.lstsq(A, y[ok], rcond=None)[0]
            if p_ == 0:
                r = y - (np.column_stack([zz - zz[ok].mean(), np.ones(len(zz))]) @ p)
                s = 1.4826 * np.median(np.abs(r[ok]))
                ok = ok & (np.abs(r) <= max(3 * s, 1e-3))
        V[i] = 1 / p[0]
    return V


def xcorr_delays(X, dt, max_lag):
    """Delay of channel j+1 relative to j from the cross-correlation peak,
    with parabolic sub-sample refinement."""
    n, nt = X.shape
    nfft = nextpow2(2 * nt)
    ml = int(round(max_lag / dt))
    F = np.fft.fft(X, nfft, axis=1)
    C = np.real(np.fft.ifft(F[1:] * np.conj(F[:-1]), axis=1))
    C = np.hstack([C[:, -ml:], C[:, :ml + 1]])        # lags -ml..ml
    lags = np.arange(-ml, ml + 1)
    d = np.zeros(n - 1)
    for j in range(n - 1):
        k = int(np.argmax(C[j]))
        d[j] = (lags[k] + _parabolic(C[j], k)) * dt
    return d


def up_down_separation(X, dt, dz):
    """f-k separation: down-going (time increasing with depth) has f*k < 0
    with numpy's FFT sign convention, up-going f*k > 0."""
    nch, nt = X.shape
    nk, nf = nextpow2(2 * nch), nextpow2(2 * nt)
    s = np.sign(freq_axis(nk, dz)[:, None] * freq_axis(nf, dt)[None, :])
    F = np.fft.fft2(X, (nk, nf))
    down = np.real(np.fft.ifft2(F * 0.5 * (1 - s)))[:nch, :nt]
    up = np.real(np.fft.ifft2(F * 0.5 * (1 + s)))[:nch, :nt]
    return down, up
