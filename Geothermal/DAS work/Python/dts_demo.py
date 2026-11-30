"""Distributed temperature sensing in geothermal wells.

Python version of MATLAB/DTS_Geothermal_Demo.m (Hartog 2017, Ch. 4, 5.1.4,
7.8). Checks: Raman DTS single- vs double-ended with fibre darkening; feed-zone
rates from the flowing profile (with model errors); warm-back injectivity
(with a wrong diffusivity); hot-slug injection profile; Brillouin separation.

Run:  python dts_demo.py
"""
import numpy as np
from scipy.interpolate import PchipInterpolator
import dts


def main():
    rng = np.random.default_rng(9)
    K0 = 273.15
    z = np.arange(0, 1501, 1.0)
    Tg = 15 + 0.09 * z
    zf, q = [1400, 1100, 800], np.array([2.0, 3.0, 2.5])
    Afac = 4200 * 3 / (2 * np.pi * 3)
    Tw = dts.production_profile(z, Tg, zf, q, Afac)
    Tw = np.where(np.isnan(Tw), Tg, Tw)

    # 1. Raman
    theta = dts.raman_theta(440)
    dB = 1 / (10 * np.log10(np.e) * 1000)
    Lc = 50
    T_loop = np.r_[np.full(Lc, 20.0), Tw, Tw[::-1], np.full(Lc, 20.0)] + K0
    z_loop = np.r_[np.full(Lc, np.nan), z, z[::-1], np.full(Lc, np.nan)]
    dA = np.full(T_loop.size, 0.1 * dB)
    dA[z_loop > 1000] += 1.5 * dB
    noise = 0.002
    Ias, Is = dts.raman_traces(T_loop, 1.0, dA, theta)
    Rf = Ias / Is * (1 + noise * rng.standard_normal(Ias.size))
    Ias2, Is2 = dts.raman_traces(T_loop[::-1], 1.0, dA[::-1], theta)
    Rb = (Ias2 / Is2 * (1 + noise * rng.standard_normal(Ias2.size)))[::-1]
    iref = np.arange(Lc)
    Tse = dts.single_ended(Rf, 1.0, 20 + K0, iref, 0.1 * dB, theta) - K0
    Tde = dts.double_ended(Rf, Rb, 20 + K0, iref, theta) - K0
    down = Lc + np.arange(z.size)
    upl = Lc + z.size + np.arange(z.size)[::-1]
    T_se, T_de = Tse[down], (Tde[down] + Tde[upl]) / 2
    print(f"1. Raman DTS (440 cm^-1, theta = {theta:.1f} K), ratio noise {100 * noise:.1f}%, darkening +1.5 dB/km below 1000 m")
    print(f"   single-ended (factory loss assumed): error at 500 m {T_se[500] - Tw[500]:+.2f} C, at 1000 m "
          f"{T_se[1000] - Tw[1000]:+.2f} C, at 1500 m {T_se[-1] - Tw[-1]:+.2f} C")
    print(f"   double-ended: bias {np.mean(T_de - Tw):+.3f} C, rms error {np.sqrt(np.mean((T_de - Tw) ** 2)):.2f} C (noise only); "
          f"single-ended rms error {np.sqrt(np.mean((T_se - Tw) ** 2)):.2f} C")

    # 2. feed zones
    use = (z < 1390) & (z > 20)
    qE = dts.invert_inflow(z, T_de, Tg, zf, q.sum(), Afac, use)
    qC = dts.invert_inflow(z, Tw, Tg, zf, q.sum(), Afac, use)
    print(f"\n2. Feed-zone mass rates from the flowing temperature (total {q.sum():.1f} kg/s from surface)")
    print(f"   {'zone':8s} {'true':>8s} {'from DTS':>14s} {'noise-free':>14s}")
    for i in range(3):
        print(f"   {zf[i]:<6d} m {q[i]:8.2f} {qE[i]:14.2f} {qC[i]:14.2f}")
    print("   (data and inversion use the same model; with model errors:)")
    for fa in [0.7, 1.3]:
        qA = dts.invert_inflow(z, T_de, Tg, zf, q.sum(), fa * Afac, use)
        print(f"   heat-exchange factor A assumed {100 * fa:3.0f}% of true : rates " + " ".join(f"{x:.2f}" for x in qA) + " kg/s")
    qG = dts.invert_inflow(z, T_de, 15 + 0.095 * z, zf, q.sum(), Afac, use)
    print("   geotherm gradient assumed 95 instead of 90 C/km: rates " + " ".join(f"{x:.2f}" for x in qG) + " kg/s")

    # 3. warm-back
    print("\n3. Warm-back: 12 h injection of 3 kg/s at 40 C, recovery observed for 7 days")
    zi, fi, hz = np.array([1200, 1300, 1420]), np.array([0.6, 0.3, 0.1]), 10
    Tinj, ti = 40.0, 12 * 3600
    Vtot = 3 / 1000 * ti
    rhoCw, rhoCr, kappa, rw = 3.9e6, 2.4e6, 1.2e-6, 0.1
    rc_true = np.zeros(z.size)
    for i in range(3):
        rc_true[np.abs(z - zi[i]) < hz / 2] = np.sqrt(fi[i] * Vtot / hz * rhoCw / (np.pi * rhoCr))
    t_obs = np.array([2, 6, 12, 24, 48, 96, 168]) * 3600.0
    rc_grid = np.arange(0, 4.001, 0.05)
    Th = dts.warm_back_table(rc_grid, ti, t_obs, kappa, rw)
    th_true = PchipInterpolator(rc_grid, Th, axis=0)(rc_true)
    Tobs = Tg[:, None] - th_true * (Tg[:, None] - Tinj) + 0.05 * rng.standard_normal((z.size, t_obs.size))
    deep = z > 1000
    zd = z[deep]
    rc_est = dts.warm_back_invert(Tobs[deep], Tg[deep], Tinj, rc_grid, Th)

    def shares(r):
        s = np.array([np.sum(r[np.abs(zd - zi[i]) < hz / 2 + 2] ** 2) for i in range(3)])
        return s / s.sum()

    sh = shares(rc_est)
    print("   true cooled radii " + " ".join(f"{x:.2f}" for x in np.unique(rc_true[rc_true > 0])) + " m")
    print(f"   {'zone':8s} {'share':>10s} {'rc true':>12s} {'rc est':>12s} {'share est':>12s}")
    for i in range(3):
        m = np.abs(zd - zi[i]) < hz / 2 - 1
        print(f"   {zi[i]:<6d} m {100 * fi[i]:9.0f}% {np.median(rc_true[deep][m]):10.2f} m {np.median(rc_est[m]):10.2f} m {100 * sh[i]:11.1f}%")
    print("   (same model for data and inversion; with the rock diffusivity wrong:)")
    for kf in [0.8, 1.25]:
        ThK = dts.warm_back_table(rc_grid, ti, t_obs, kf * kappa, rw)
        rK = dts.warm_back_invert(Tobs[deep], Tg[deep], Tinj, rc_grid, ThK)
        print(f"   diffusivity assumed {100 * kf:3.0f}% of true: shares " + " ".join(f"{100 * x:.1f}%" for x in shares(rK))
              + ", cooled radii " + " ".join(f"{np.median(rK[np.abs(zd - zi[i]) < hz / 2 - 1]):.2f}" for i in range(3)) + " m")
    nz = (np.abs(zd - 1250) < 20) | (zd < 1150)
    rec60 = 1 - PchipInterpolator(rc_grid, Th[:, 4])(rc_true[z == zi[0]][0])
    print(f"   outside the zones: median rc {np.median(rc_est[nz]):.2f} m (true 0); after 48 h the rock there has recovered "
          f"{100 * (1 - Th[0, 4]):.0f}%, the 60% zone {100 * rec60:.0f}%")

    # 4. hot slug
    print("\n4. Hot slug: injection 0.02 m^3/s, warm slug (+15 C) tracked by DTS every 30 s")
    A, Qinj = np.pi * 0.1 ** 2, 0.02
    Qz = np.full(z.size, Qinj)
    for i in range(3):
        Qz -= fi[i] * Qinj * np.clip((z - (zi[i] - hz / 2)) / hz, 0, 1)
    v = Qz / A
    tau = np.r_[0, np.cumsum(1.0 / np.maximum(v[:-1], 1e-9))]
    tD = np.arange(0, 5401, 30.0)
    Ts = Tg[:, None] - 60 + 15 * np.exp(-0.5 * ((tD[None, :] - 300 - tau[:, None]) / 60) ** 2)
    Ts += 0.1 * rng.standard_normal(Ts.shape)
    vS, _ = dts.slug_velocity(Ts, tD, z, 20)
    QS = vS * A
    ivs = [(0, 1195), (1205, 1295), (1305, 1415)]
    Qi = []
    print(f"   {'interval':14s} {'Q true':>10s} {'Q est':>10s}")
    for a, b in ivs:
        m = (z > a + 10) & (z < b - 10) & np.isfinite(QS)
        Qi.append(np.median(QS[m]))
        print(f"   {a:4d}-{b:4d} m {np.median(Qz[m]):10.4f} {Qi[-1]:10.4f}")
    Qi = np.array(Qi)
    shS = -np.diff(np.r_[Qi, 0]) / Qi[0]
    print("   injection share per zone: " + " ".join(f"{100 * x:.1f}%" for x in shS) + " (true 60% 30% 10%)")

    # 5. Brillouin
    print("\n5. Brillouin separation (Hartog 2017 Section 5.1.4.1 coefficients)")
    M = np.array([[0.046, 1.07], [-8e-4, 0.36]])
    sig = np.array([1, 0.36])
    eT = 400 * np.exp(-0.5 * ((z - 900) / 5) ** 2)
    dT = Tw - Tg
    obs = M @ np.vstack([eT, dT]) + sig[:, None] * rng.standard_normal((2, z.size))
    eE, TE, C = dts.brillouin_separate(obs[0], obs[1], M, sig)
    print(f"   predicted std: strain {np.sqrt(C[0, 0]):.1f} microstrain, temperature {np.sqrt(C[1, 1]):.2f} K; measured "
          f"{np.std(eE - eT, ddof=1):.1f} and {np.std(TE - dT, ddof=1):.2f}")
    sm = np.convolve(eE, np.ones(9) / 9, mode="same")
    print(f"   deformation found at {z[np.argmax(sm)]:.0f} m (true 900 m), peak {sm.max():.0f} microstrain after 9-sample smoothing "
          f"(smoothed truth {np.convolve(eT, np.ones(9) / 9, mode='same').max():.0f})")
    print(f"   frequency alone (no intensity, temperature ignored) would read {M[0, 1] / M[0, 0]:.0f} microstrain per K of warming as strain")


if __name__ == "__main__":
    main()
