"""Phase-measuring DAS interrogator model and demodulation.

Python version of MATLAB/DASInterrogator.m (Hartog 2017, "An Introduction to
Distributed Optical Fibre Sensors", Ch. 3.1.4, 6, 9.1.3).

A gauge-length differential phase is dphi = k (u(z+LG/2) - u(z-LG/2)) with
k = 4 pi n xi / lambda (Eq. 9.1); strain = dphi / (k LG).
"""
import numpy as np


def defaults():
    """Standard single-mode fibre at 1550 nm; xi = 0.79 combines elongation and
    the strain-optic effect (Hartog 2017, Eq. 9.2)."""
    return dict(lam=1550e-9, n=1.468, xi=0.79, c=299792458.0)


def phase_per_metre(P):
    """Optical phase (rad) per metre of fibre elongation."""
    return 4 * np.pi * P["n"] * P["xi"] / P["lam"]


def scatterers(L, ds, rng):
    """One scatterer per cell of length ds at a random position in the cell,
    circular complex Gaussian amplitude (Eqs. 6.1-6.2)."""
    m = np.arange(int(np.floor(L / ds)))
    z = (m + rng.random(m.size)) * ds
    a = (rng.standard_normal(m.size) + 1j * rng.standard_normal(m.size)) / np.sqrt(2)
    return dict(z=z, a=a, ds=ds)


def backscatter(F, u, z_out, Lp, dnu, P, sig, rng):
    """Complex backscatter after coherent detection (Eq. 6.5).

    u: (n_scat, n_shot) displacement of each scatterer (m); z_out: output
    positions; Lp: fibre length under the pulse; dnu: probe frequency offset
    (Hz); sig: receiver noise std relative to rms backscatter.
    Returns (len(z_out), n_shot), unit mean power."""
    k = phase_per_metre(P)
    nw = int(round(Lp / F["ds"]))
    S = (F["a"] * np.exp(1j * 4 * np.pi * P["n"] * dnu * F["z"] / P["c"]))[:, None] * np.exp(1j * k * u)
    C = np.vstack([np.zeros((1, S.shape[1]), complex), np.cumsum(S, axis=0)])
    i0 = np.round(np.asarray(z_out) / F["ds"]).astype(int) - nw // 2
    if i0.min() < 0 or (i0 + nw).max() > F["z"].size:
        raise ValueError("z_out too close to the fibre ends for this pulse")
    E = (C[i0 + nw] - C[i0]) / np.sqrt(nw)
    return E + sig * (rng.standard_normal(E.shape) + 1j * rng.standard_normal(E.shape)) / np.sqrt(2)


def gauge_product(E, G):
    """D(j) = E(j + G/2) conj(E(j - G/2)), G even (output samples)."""
    return E[G:] * np.conj(E[:-G])


def demod_strain(D, kLG, dt):
    """Itoh unwrapping in slow time; returns dynamic gauge strain (mean removed)
    and strain rate."""
    dphi = np.angle(D[:, 1:] * np.conj(D[:, :-1]))
    rate = np.hstack([np.zeros((D.shape[0], 1)), dphi]) / (kLG * dt)
    phi = np.hstack([np.zeros((D.shape[0], 1)), np.cumsum(dphi, axis=1)])
    return (phi - phi.mean(axis=1, keepdims=True)) / kLG, rate


def aggregate(Dk, method):
    """Combine gauge phasors of several probe frequencies (Section 6.5.1).

    'strongest': per channel the frequency with the largest mean |D|;
    'weighted' : each frequency rotated onto the strongest and summed
                 (amplitude weighting); 'median': median of the separately
                 unwrapped phases. Phases are combined, not increments:
                 combining increments makes noise accumulate as a random walk."""
    A = np.stack([np.abs(d).mean(axis=1) for d in Dk], axis=1)
    pick = A.argmax(axis=1)
    Dref = np.choose(pick[:, None], Dk) if len(Dk) > 1 else Dk[0]
    if method == "strongest":
        return Dref
    if method == "weighted":
        D = np.zeros_like(Dk[0])
        for d in Dk:
            alpha = np.angle(np.sum(d * np.conj(Dref), axis=1))
            D = D + d * np.exp(-1j * alpha)[:, None]
        return D
    if method == "median":
        ph = []
        for d in Dk:
            inc = np.angle(d[:, 1:] * np.conj(d[:, :-1]))
            p = np.hstack([np.zeros((d.shape[0], 1)), np.cumsum(inc, axis=1)])
            ph.append(p - p.mean(axis=1, keepdims=True))
        return np.exp(1j * np.median(np.stack(ph), axis=0))
    raise ValueError(method)


def _coupler_wrapped(S, cal):
    s = (S - cal["O"]) / cal["G"]
    A = np.column_stack([np.cos(cal["theta"]), np.sin(cal["theta"])])
    x = np.linalg.lstsq(A, s.T, rcond=None)[0].T
    return np.arctan2(x[:, 0], x[:, 1])


def coupler3x3_phase(S, cal):
    """Phase from the three outputs of a 3x3 coupler (Section 6.3.4).
    cal: output angles (offsets/gains from mean/std) or a dict from
    coupler3x3_calibrate."""
    if not isinstance(cal, dict):
        cal = dict(O=S.mean(axis=0), G=S.std(axis=0, ddof=1) * np.sqrt(2), theta=np.asarray(cal, float))
    return np.unwrap(_coupler_wrapped(S, cal))


def coupler3x3_calibrate(S, n_iter=30):
    """Offsets, gains and angles of a non-ideal coupler by alternating least
    squares (phase from the calibration, then S_q = O + a sin + b cos)."""
    cal = dict(O=S.mean(axis=0), G=S.std(axis=0, ddof=1) * np.sqrt(2),
               theta=np.array([0, -2 * np.pi / 3, 2 * np.pi / 3]))
    for _ in range(n_iter):
        ph = _coupler_wrapped(S, cal)
        X = np.column_stack([np.ones_like(ph), np.sin(ph), np.cos(ph)])
        c = np.linalg.lstsq(X, S, rcond=None)[0]
        th = np.arctan2(c[2], c[1])
        cal = dict(O=c[0], G=np.hypot(c[1], c[2]), theta=np.angle(np.exp(1j * (th - th[0]))))
    return cal


def limits(Lfib, LG, fR, P):
    """Design limits: max pulse rate, Nyquist, max unwrappable strain rate,
    strain per radian (Sections 6.1.2, 6.3.2, 6.5.4)."""
    k = phase_per_metre(P)
    return dict(fRmax=P["c"] / (2 * P["n"] * Lfib), fNyq=fR / 2, rateMax=np.pi * fR / (k * LG),
                epsPerRad=1 / (k * LG))
