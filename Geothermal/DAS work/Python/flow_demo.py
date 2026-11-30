"""DAS flow monitoring in a geothermal production well.

Python version of MATLAB/DAS_Flow_Demo.m (Hartog 2017, Section 9.5.1).
Synthetic vertical production well (fibre 0-1000 m, 2 m channels, 2 kHz),
brine entering at three feed zones, flashing (0.3% gas) above 300 m.
Checks: tube-wave Doppler flow and sound speed, gas fraction, band energy,
low-frequency DAS thermal front, flow allocation.

Run:  python flow_demo.py
"""
import numpy as np
import flow as fl
import interrogator as di
from scipy.special import erf  # noqa: E402  (only used for the synthetic front)


def main():
    rng = np.random.default_rng(8)
    dz = 2.0
    z = np.arange(0, 1001, dz)
    fs = 2000.0
    dt = 1 / fs
    nt = 40000
    A = np.pi * 0.1 ** 2
    zf = np.array([850, 700, 450.0])
    Qf = np.array([0.020, 0.030, 0.025])
    Q = sum(Qf[i] * (z < zf[i]) for i in range(3))
    v_true = Q / A
    F = dict(rhol=900, Kl=1.8e9, rhog=10, Kg=2.6e6, mu=25e9)
    a_true = 0.003 * (z < 300)
    c_true = fl.tube_wave_speed(a_true, F)
    print(f"Well: feed zones at {zf.astype(int)} m, inflow {Qf} m^3/s; flow speed {np.unique(np.round(v_true, 2))} m/s; "
          f"tube waves {c_true[-1]:.0f} m/s ({c_true[0]:.0f} m/s above 300 m)")

    f = np.arange(nt) / (nt * dt)
    f[f > fs / 2] -= fs
    band = lambda f1, f2: ((np.abs(f) >= f1) & (np.abs(f) <= f2)).astype(float)
    Sdn = np.fft.fft(rng.standard_normal(nt)) * band(10, 150)
    Sup = np.fft.fft(rng.standard_normal(nt)) * band(10, 150)
    tau_dn = np.r_[0, np.cumsum(dz / (c_true[:-1] - v_true[:-1]))]
    tau_up = np.r_[np.cumsum((dz / (c_true[1:] + v_true[1:]))[::-1])[::-1], 0]
    X = np.real(np.fft.ifft(Sdn[None, :] * np.exp(-2j * np.pi * f[None, :] * tau_dn[:, None])
                            + Sup[None, :] * np.exp(-2j * np.pi * f[None, :] * tau_up[:, None]), axis=1))
    X /= X.std()
    kQ = 0.4 / 0.03
    for i in range(3):
        wgt = np.exp(-0.5 * ((z - zf[i]) / 6) ** 2)
        near = np.flatnonzero(wgt > 1e-6)
        N = np.real(np.fft.ifft(np.fft.fft(rng.standard_normal((near.size, nt)), axis=1) * band(400, 900)[None, :], axis=1))
        X[near] += kQ * Qf[i] * wgt[near, None] * N / N.std()
    X += 0.3 * rng.standard_normal(X.shape)

    # 1. Doppler
    zc = np.arange(60, 941, 20.0)
    c_dn, c_up = fl.tube_wave_speeds(X, dt, z, zc, 60, 16, 0.12)
    v_est, c_est = fl.doppler(c_dn, c_up)
    vT, cT = np.interp(zc, z, v_true), np.interp(zc, z, c_true)
    iv = [0, 300, 450, 700, 850, 1000]
    print("\n1. Tube-wave Doppler (windows +-60 m, 20 s of data); intervals away from changes (+-60 m)")
    print(f"   {'interval':12s} {'v true':>8s} {'v est':>8s} {'c true':>10s} {'c est':>10s}")
    for k in range(5):
        m = (zc > iv[k] + 60) & (zc < iv[k + 1] - 60)
        if not m.any():
            continue
        print(f"   {iv[k]:4d}-{iv[k + 1]:4d} m {np.median(vT[m]):8.2f} {np.median(v_est[m]):8.2f} {np.median(cT[m]):10.0f} "
              f"{np.median(c_est[m]):10.0f}   ({m.sum()} window(s); spread over windows {np.std(v_est[m], ddof=1) if m.sum() > 1 else 0:.2f} m/s)")

    # 2. gas fraction
    a_est = fl.gas_fraction(c_est, F)
    print("\n2. Gas volume fraction from the tube-wave speed")
    print(f"   above 300 m: estimated {100 * np.nanmedian(a_est[zc < 230]):.2f}% (true 0.30%); below 370 m: "
          f"{100 * np.nanmedian(a_est[zc > 370]):.3f}% (true 0)")

    # 3. band energy
    E = fl.band_energy(X, dt, [(10, 150), (400, 900)])
    bg = np.median(E[:, 1])
    excess = np.sqrt(np.maximum(E[:, 1] ** 2 - bg ** 2, 0))
    print("\n3. Band energy 400-900 Hz: feed zones and relative inflow (rms proportional to flow assumed)")
    sh = np.array([excess[np.abs(z - zf[i]) <= 20].sum() for i in range(3)])
    sh /= sh.sum()
    print(f"   {'zone':8s} {'peak at':>10s} {'true':>8s} {'share est':>12s} {'share true':>12s}")
    for i in range(3):
        m = np.abs(z - zf[i]) <= 20
        print(f"   {i + 1:<8d} {z[m][np.argmax(excess[m])]:8.0f} m {zf[i]:6.0f} m {100 * sh[i]:11.1f}% {100 * Qf[i] / Qf.sum():11.1f}%")

    # 4. LF-DAS
    P = di.defaults()
    aT = fl.thermal_strain_coeff(P)
    dtL = 1 / 20
    tL = np.arange(24000) * dtL
    t0 = 50.0
    t_arr = np.full(z.size, np.inf)
    up = np.flatnonzero(z <= 845)
    t_arr[up] = t0 + np.r_[np.cumsum((dz / v_true[up[1:]])[::-1])[::-1], 0]
    Tt = -2 * 0.5 * (1 + erf((tL[None, :] - t_arr[:, None]) / 5))
    XL = aT * np.hstack([np.zeros((z.size, 1)), np.diff(Tt, axis=1)]) / dtL
    XL += 1e-7 * rng.standard_normal(XL.shape) + 3e-7 * rng.standard_normal(tL.size)[None, :]
    Y, tY = fl.low_frequency(XL, dtL, 0.05, 20, z > 870)
    dT = Y / aT
    v_lf, _ = fl.front_velocity(dT, tY, z, 0.5, 40)
    reach = np.isfinite(t_arr) & (t_arr < tY[-1] - 60)
    print(f"\n4. Low-frequency DAS (strain-equivalent {aT * 1e6:.2f} microstrain per K)")
    print(f"   temperature change recovered: median {np.median(dT[reach, -1]):.2f} K over channels reached by the front (true -2.0 K)")
    print(f"   {'interval':12s} {'v true':>8s} {'v est':>8s}")
    for k in range(4):
        m = (z > iv[k] + 30) & (z < iv[k + 1] - 30) & np.isfinite(v_lf)
        print(f"   {iv[k]:4d}-{iv[k + 1]:4d} m {np.median(v_true[m]):8.2f} {np.median(v_lf[m]):8.2f} +- {np.std(v_lf[m], ddof=1):.2f}")

    # 5. allocation
    print("\n5. Inflow per feed zone = A x (speed above - speed below), m^3/s")
    spd = lambda v, zz, a, b: np.nanmedian(v[(zz > a + 40) & (zz < b - 40)])
    vD = [spd(v_est, zc, 300, 450), spd(v_est, zc, 450, 700), spd(v_est, zc, 700, 850), 0]
    vL = [spd(v_lf, z, 300, 450), spd(v_lf, z, 450, 700), spd(v_lf, z, 700, 850), 0]
    print(f"   {'zone':8s} {'true':>8s} {'Doppler':>10s} {'LF front':>10s}")
    for i in range(3):
        print(f"   {zf[i]:6.0f} m {Qf[i]:8.3f} {A * (vD[2 - i] - vD[3 - i]):10.3f} {A * (vL[2 - i] - vL[3 - i]):10.3f}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 4, figsize=(15, 6))
    ax[0].imshow(X[:, :1000], aspect="auto", cmap="gray", extent=[0, 1000 * dt, z[-1], z[0]])
    ax[0].set(xlabel="Time (s)", ylabel="Depth (m)", title="DAS record (first 0.5 s)")
    ax[1].plot(v_true, z, "k", label="true")
    ax[1].plot(v_est, zc, "ro", label="tube-wave Doppler")
    ax[1].plot(v_lf, z, "b.", ms=2, label="LF front")
    ax[1].invert_yaxis()
    ax[1].legend()
    ax[1].set(xlabel="Flow speed (m/s)", title="Flow speed")
    ax[2].plot(c_true, z, "k", c_est, zc, "ro")
    ax[2].invert_yaxis()
    ax[2].set(xlabel="Tube-wave speed (m/s)", title="Sound speed")
    im = ax[3].imshow(dT, aspect="auto", extent=[tY[0], tY[-1], z[-1], z[0]], vmin=-2.5, vmax=0.5)
    plt.colorbar(im, ax=ax[3])
    ax[3].set(xlabel="Time (s)", title="LF-DAS temperature change (K)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
