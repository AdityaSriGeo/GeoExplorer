"""DAS zero-offset VSP: velocity model and wavefield separation.

Python version of MATLAB/DAS_VSP_Demo.m:
  1. pre-processing    common-mode removal, band-pass
  2. first breaks      AIC onset + envelope-peak refinement
  3. velocity          (a) sliding robust regression of first breaks
                       (b) sub-sample cross-correlation delays
  4. separation        f-k up/down; reflection coefficient of the granite top
Each step prints a check against the true model.

Run:  python vsp_demo.py      (needs numpy; matplotlib for the figure)
"""
import numpy as np
import das_tools as dt_
from synthetic import make_vsp


def main():
    D = make_vsp(2)
    X, t, z, dt, dz = D["X"], D["t"], D["z"], D["dt"], D["dz"]
    print(f"Synthetic VSP: {len(z)} channels x {len(t)} samples, layers {D['top']} m, Vp {D['Vl']} m/s")

    X = dt_.bandpass(dt_.common_mode(X), dt, 10, 150)

    tt = dt_.first_breaks(X, t, 0.008)
    err = tt - D["tt_true"]
    print(f"\n2. First breaks: error vs true arrival time, median {1e3 * np.nanmedian(err):.2f} ms, "
          f"RMS {1e3 * np.sqrt(np.nanmean(err ** 2)):.2f} ms")

    win = 40.0
    Va = dt_.interval_velocity(z, tt, win)
    Xm = np.zeros_like(X)
    for j in range(len(z)):
        w = dt_.ramp(t, tt[j] - 0.03, tt[j] - 0.02) * (1 - dt_.ramp(t, tt[j] + 0.025, tt[j] + 0.035))
        Xm[j] = X[j] * w
    d = dt_.xcorr_delays(Xm, dt, 0.005)
    dS = dt_.mov_centered(d, int(round(win / dz)), "mean")
    Vb = np.r_[np.nan, dz / dS]

    print("\n3. Interval velocity per layer (median, away from interfaces), true vs estimated")
    print(f"   {'layer':12s} {'true':>8s} {'(a) regression':>16s} {'(b) xcorr':>16s}")
    edges = np.r_[D["top"], 1000]
    for l in range(3):
        inside = (z > edges[l] + 30) & (z < edges[l + 1] - 30)
        a, b = np.nanmedian(Va[inside]), np.nanmedian(Vb[inside])
        print(f"   {edges[l]:4.0f}-{min(edges[l + 1], 998):4.0f} m  {D['Vl'][l]:8.0f} {a:10.0f} ({100 * (a / D['Vl'][l] - 1):+4.1f}%) "
              f"{b:10.0f} ({100 * (b / D['Vl'][l] - 1):+4.1f}%)")

    dn, up = dt_.up_down_separation(X, dt, dz)
    i600 = int(np.argmin(np.abs(z - 600)))
    t600 = tt[i600]
    hw = int(round(0.012 / dt))
    Rk = []
    for j in np.flatnonzero((z > 300) & (z < 560)):
        idn = int(round((tt[j] - t[0]) / dt)) + np.arange(-hw, hw + 1)
        iup = int(round((2 * t600 - tt[j] - t[0]) / dt)) + np.arange(-hw, hw + 1)
        if iup[-1] >= len(t):
            continue
        # up-going strain rate has the opposite sign of down-going for the same particle velocity
        Rk.append(-np.sum(up[j, iup] * dn[j, idn]) / np.sum(dn[j, idn] ** 2))
    Rk = np.sort(Rk)
    print("\n4. Reflection coefficient of the granite top from the separated wavefields (300-560 m):")
    print(f"   estimated {np.median(Rk):.3f} (P5-P95 over channels {Rk[max(0, round(0.05 * len(Rk)) - 1)]:.3f} to "
          f"{Rk[round(0.95 * len(Rk)) - 1]:.3f}), true {D['R23']:.3f}")
    below = z > 640
    print(f"   leakage: up-going energy below 640 m is {100 * np.sum(up[below] ** 2) / np.sum(dn[below] ** 2):.2f}% "
          f"of the down-going energy there")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 4, figsize=(15, 7))
    ext = [t[0], t[-1], z[-1], z[0]]
    cl = 0.3 * np.abs(X).max()
    ax[0].imshow(X, aspect="auto", cmap="gray", extent=ext, vmin=-cl, vmax=cl)
    ax[0].plot(tt, z, "r", lw=1)
    ax[0].set(title="Strain rate + first breaks", xlabel="Time (s)", ylabel="Depth (m)")
    ax[1].imshow(dn, aspect="auto", cmap="gray", extent=ext, vmin=-cl, vmax=cl)
    ax[1].set(title="Down-going", xlabel="Time (s)")
    ax[2].imshow(up, aspect="auto", cmap="gray", extent=ext, vmin=-cl / 3, vmax=cl / 3)
    ax[2].set(title="Up-going (x3)", xlabel="Time (s)")
    v_true = D["Vl"][(z[:, None] >= D["top"][None, :]).sum(axis=1) - 1]
    ax[3].plot(v_true, z, "k", lw=2, label="true")
    ax[3].plot(Va, z, "r", label="(a) regression")
    ax[3].plot(Vb, z, "b", label="(b) xcorr")
    ax[3].set(ylim=(1000, 0), xlim=(1000, 7000), xlabel="Vp (m/s)", title="Interval velocity")
    ax[3].legend(loc="lower left")
    ax[3].grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
