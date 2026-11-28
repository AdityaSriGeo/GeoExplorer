"""Synthetic DAS data sets with a known answer (Python version of
MATLAB/MakeSyntheticMicroseismicDAS.m and MATLAB/MakeSyntheticVSPDAS.m).

The physics and parameters are identical to the MATLAB versions; the random
noise differs because the random number generators differ.
"""
import numpy as np
from das_tools import ricker


def make_microseismic(seed=1):
    """Downhole DAS record of microseismic events near an EGS well in granite.

    Vertical fibre 0-998 m, channel spacing 2 m, gauge length 10 m, 2000
    samples/s, 4 s. Homogeneous granite Vp 5800, Vs 3400 m/s. Far-field P and
    SV, 1/R spreading, particle-velocity pulse Ricker 120 Hz; DAS measures the
    gauge strain rate [v_z(z + L/2) - v_z(z - L/2)]/L. Amplitude ~ 10^(1.5 M).
    Noise: white, common-mode with 60 Hz hum, tube wave (1450 m/s) and its
    bottom reflection, 3 dead and 3 noisy channels. Event 4 repeats event 1.
    """
    rng = np.random.default_rng(seed)
    dz, L, fs = 2.0, 10.0, 2000.0
    z = np.arange(0, 999, dz)
    dt = 1 / fs
    t = np.arange(int(round(4 * fs))) * dt
    nt = len(t)
    Vp, Vs, f0, aS = 5800.0, 3400.0, 120.0, 3.0
    #             origin  r     zs     M
    E = np.array([[0.30, 350, 800, -0.5],
                  [0.90, 250, 450, -1.0],
                  [1.60, 500, 1150, -0.2],
                  [2.20, 350, 800, -1.8],      # repeater of event 1
                  [2.90, 150, 650, -1.2],
                  [3.40, 600, 300, -0.8]])
    zf = np.arange(z[0] - L / 2, z[-1] + L / 2 + 0.5, 1.0)
    off = int(L / 2)
    iC = np.round(z - zf[0]).astype(int)
    v_true = np.zeros((len(zf), nt))
    X = np.zeros((len(z), nt))
    peak = np.zeros(len(E))
    for e, (t0, r, zs, M) in enumerate(E):
        A = 10 ** (1.5 * M)
        R = np.sqrt(r ** 2 + (zf - zs) ** 2)[:, None]
        cosT = (zf[:, None] - zs) / R
        v = (A * cosT / R * ricker(t[None, :] - t0 - R / Vp, f0)
             - aS * A * (r / R) / R * ricker(t[None, :] - t0 - R / Vs, f0))
        Xe = (v[iC + off] - v[iC - off]) / L
        peak[e] = np.abs(Xe).max()
        v_true += v
        X += Xe
    clean = X.copy()
    sigma = peak[0] / 40

    Vt, ft = 1450.0, 40.0
    vT = ricker(t[None, :] - 1.2 - zf[:, None] / Vt, ft) - 0.6 * ricker(t[None, :] - 1.2 - (2000 - zf[:, None]) / Vt, ft)
    tube = (vT[iC + off] - vT[iC - off]) / L
    tube *= 30 * sigma / np.abs(tube).max()

    cm = np.convolve(rng.standard_normal(nt), np.ones(40) / 40, mode="same")
    cm = 4 * sigma * cm / cm.std() + 2 * sigma * np.sin(2 * np.pi * 60 * t + 0.3)
    X = clean + tube + cm[None, :] + sigma * rng.standard_normal(X.shape)

    bad = np.zeros(len(z), bool)
    dead = np.array([57, 58, 301]) - 1                    # same channels as MATLAB
    noisy = np.array([140, 222, 433]) - 1
    X[dead] = 0.01 * sigma * rng.standard_normal((len(dead), nt))
    X[noisy] += 12 * sigma * rng.standard_normal((len(noisy), nt))
    bad[np.r_[dead, noisy]] = True

    v_gauge = sum(v_true[iC + j] for j in range(-off, off + 1)) / (2 * off + 1)
    events = {"t0": E[:, 0], "r": E[:, 1], "zs": E[:, 2], "M": E[:, 3]}
    return dict(X=X, clean=clean, tube=tube, t=t, z=z, dt=dt, dz=dz, L=L, Vp=Vp, Vs=Vs,
                f0=f0, sigma=sigma, bad_true=bad, events=events, v_gauge=v_gauge)


def make_vsp(seed=2):
    """Zero-offset VSP on a vertical fibre; alluvium over granite.

    Layers: 0-250 m 2000 m/s 2.10 g/cc; 250-600 m 3000 m/s 2.35; below 600 m
    5500 m/s 2.65. Plane waves, Ricker 60 Hz, down-going direct wave with
    transmission losses + primary reflection from the granite top.
    """
    rng = np.random.default_rng(seed)
    dz, L, fs = 2.0, 10.0, 2000.0
    z = np.arange(0, 999, dz)
    dt = 1 / fs
    t = np.arange(int(round(0.8 * fs))) * dt
    top = np.array([0, 250, 600.0])
    Vl = np.array([2000, 3000, 5500.0])
    rho = np.array([2.10, 2.35, 2.65])
    f0, t_shift = 60.0, 0.03
    Zi = rho * Vl
    R23 = (Zi[1] - Zi[2]) / (Zi[1] + Zi[2])
    T12 = 2 * Zi[0] / (Zi[0] + Zi[1])
    T23 = 2 * Zi[1] / (Zi[1] + Zi[2])
    T21 = 2 * Zi[1] / (Zi[0] + Zi[1])

    zf = np.arange(z[0] - L / 2, z[-1] + L / 2 + 0.5, 1.0)
    lay = (zf[:, None] >= top[None, :]).sum(axis=1)
    lay[zf < 0] = 1
    bounds = np.r_[top[1:], np.inf]
    tt = np.array([sum(max(0.0, min(zz, bounds[l]) - top[l]) / Vl[l] for l in range(3)) + min(zz, 0) / Vl[0]
                   for zz in zf])
    t600 = 250 / Vl[0] + 350 / Vl[1]
    ampD = np.ones(len(zf))
    ampD[lay == 2] = T12
    ampD[lay == 3] = T12 * T23
    ampU = np.zeros(len(zf))
    ampU[lay == 2] = T12 * R23
    ampU[lay == 1] = T12 * R23 * T21
    v = (ampD[:, None] * ricker(t[None, :] - t_shift - tt[:, None], f0)
         + ampU[:, None] * ricker(t[None, :] - t_shift - (2 * t600 - tt[:, None]), f0))
    iC = np.round(z - zf[0]).astype(int)
    off = int(L / 2)
    clean = (v[iC + off] - v[iC - off]) / L
    sigma = np.abs(clean).max() / 50
    cm = np.convolve(rng.standard_normal(len(t)), np.ones(30) / 30, mode="same")
    cm = 3 * sigma * cm / cm.std()
    X = clean + cm[None, :] + sigma * rng.standard_normal(clean.shape)
    return dict(X=X, clean=clean, t=t, z=z, dt=dt, dz=dz, L=L, sigma=sigma, top=top, Vl=Vl, rho=rho,
                R23=R23, tt_true=np.interp(z, zf, tt) + t_shift)
