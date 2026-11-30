"""Distributed temperature (and strain) sensing for geothermal wells. Python
version of MATLAB/FibreDTS.m (Hartog 2017, Ch. 4, 5.1.4, 7.8)."""
import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize


def raman_theta(shift_cm):
    """h c dnu / k_B for a Raman shift in cm^-1 (c2 = 1.4388 cm K)."""
    return 1.4388 * shift_cm


def raman_traces(T, ds, d_alpha, theta):
    """Anti-Stokes ~ n, Stokes ~ n + 1 (Bose-Einstein), so Ias/Is = exp(-theta/T);
    the differential attenuation (1/m) is applied to the anti-Stokes trace."""
    n = 1 / (np.exp(theta / np.asarray(T, float)) - 1)
    return n * np.exp(-np.cumsum(d_alpha) * ds), n + 1


def single_ended(R, ds, Tref, iref, d_alpha_assumed, theta):
    """Single-ended temperature, calibrated on iref, with an assumed differential loss."""
    a = np.broadcast_to(np.asarray(d_alpha_assumed, float), R.shape)
    Lc = np.cumsum(a) * ds
    lnC = np.mean(np.log(R[iref]) + theta / Tref + Lc[iref])
    return theta / (lnC - np.log(R) - Lc)


def double_ended(Rf, Rb, Tref, iref, theta):
    """Double-ended: ln(Rf Rb) has the constant loss of the whole loop, so
    T = 2 theta / (K - ln(Rf Rb)), K from a reference section."""
    P = np.log(Rf * Rb)
    K = np.mean(P[iref] + 2 * theta / Tref)
    return 2 * theta / (K - P)


def production_profile(z, Tg, zf, q, Afac):
    """Flowing temperature: mixing at feed zones (inflow at Tg) and Ramey-type
    exchange dT/dz = (T - Tg)/A, A = Afac x mass rate, between them."""
    dz = z[1] - z[0]
    T = np.full(z.size, np.nan)
    w, Tf = 0.0, 0.0
    for j in range(z.size - 1, -1, -1):
        for i in np.flatnonzero(np.abs(np.asarray(zf) - z[j]) < dz / 2):
            Tf = (w * Tf + q[i] * Tg[j]) / (w + q[i])
            w += q[i]
        if w > 0:
            T[j] = Tf
            if j > 0:
                Tf = Tf - dz * (Tf - Tg[j]) / (Afac * w)
    return T


def invert_inflow(z, Tobs, Tg, zf, q_tot, Afac, use):
    """Feed-zone rates fitting the observed profile (least squares on use),
    rates = q_tot x softmax(p)."""
    nz = len(zf)
    sm = lambda p: q_tot * np.exp(np.r_[0, p]) / np.exp(np.r_[0, p]).sum()
    J = lambda p: np.nansum((production_profile(z, Tg, zf, sm(p), Afac) - Tobs) ** 2 * use)
    p = minimize(J, np.zeros(nz - 1), method="Nelder-Mead",
                 options=dict(xatol=1e-8, fatol=1e-10, maxfev=4000)).x
    return sm(p)


def warm_back_table(rc, ti, t_obs, kappa, rw, R=60.0):
    """theta = (Tg - T)/(Tg - Tinj) at the well after shut-in for cooled radii rc
    (rows) and times t_obs (columns): implicit radial conduction; injection with
    the wall at Tinj and rock inside rc*sqrt(t/ti) at Tinj; shut-in with no heat
    flow into the well."""
    nr = 240
    re = rw * (R / rw) ** (np.arange(nr + 1) / nr)
    rcn = np.sqrt(re[:-1] * re[1:])
    vol = (re[1:] ** 2 - re[:-1] ** 2) / 2
    gI = re[1:-1] / np.diff(rcn)
    g0 = re[0] / (rcn[0] - rw)
    gR = re[-1] / (R - rcn[-1])
    diag_k = np.zeros(nr)
    diag_k[:-1] -= gI
    diag_k[1:] -= gI
    diag_k[-1] -= gR

    def step(th, dt, wall):
        ab = np.zeros((3, nr))
        ab[0, 1:] = -dt * kappa * gI
        ab[2, :-1] = -dt * kappa * gI
        ab[1] = vol - dt * kappa * diag_k
        b = vol * th
        if wall:
            ab[1, 0] += dt * kappa * g0
            b[0] += dt * kappa * g0
        return solve_banded((1, 1), ab, b)

    Th = np.zeros((len(rc), len(t_obs)))
    t_inj = np.r_[0, np.logspace(1, np.log10(ti), 200)]
    for i, r in enumerate(rc):
        th = np.zeros(nr)
        for s in range(1, t_inj.size):
            th = step(th, t_inj[s] - t_inj[s - 1], True)
            th[rcn < r * np.sqrt(t_inj[s] / ti)] = 1
        t_prev = 0.0
        for k, to in enumerate(t_obs):
            tt = np.linspace(t_prev, to, 31)
            for s in range(1, tt.size):
                th = step(th, tt[s] - tt[s - 1], False)
            Th[i, k] = th[0]
            t_prev = to
    return Th


def warm_back_invert(Tobs, Tg, Tinj, rc_grid, Th):
    """Cooled radius per depth: best-fitting table curve (shape-preserving
    interpolation along rc on a fine grid)."""
    from scipy.interpolate import PchipInterpolator
    th = (Tg[:, None] - Tobs) / (Tg[:, None] - Tinj)
    rf = np.linspace(rc_grid[0], rc_grid[-1], 2000)
    Tf = PchipInterpolator(rc_grid, Th, axis=0)(rf)
    return np.array([rf[np.argmin(((Tf - th[j]) ** 2).sum(axis=1))] for j in range(th.shape[0])])


def slug_velocity(T, t, z, sep):
    """Hot-slug tracking: peak arrival per channel (parabolic refinement), speed
    from channels sep metres apart (downward flow)."""
    A = T - T[:, :1]
    n = T.shape[0]
    tA = np.full(n, np.nan)
    dtt = t[1] - t[0]
    for j in range(n):
        k = int(np.argmax(A[j]))
        m = A[j, k]
        if m <= 0 or k == 0 or k == t.size - 1:
            continue
        den = A[j, k - 1] - 2 * m + A[j, k + 1]
        tA[j] = t[k] + 0.5 * (A[j, k - 1] - A[j, k + 1]) / den * dtt
    g = int(round(sep / (z[1] - z[0])))
    v = np.full(n, np.nan)
    v[g // 2:n - g // 2] = sep / (tA[g:] - tA[:n - g])
    return v, tA


def brillouin_separate(dnu, dI, M, sig):
    """[dnu; dI] = M [strain; T] inverted; covariance for noise std sig."""
    x = np.linalg.solve(M, np.vstack([dnu, dI]))
    Mi = np.linalg.inv(M)
    return x[0], x[1], Mi @ np.diag(np.asarray(sig) ** 2) @ Mi.T
