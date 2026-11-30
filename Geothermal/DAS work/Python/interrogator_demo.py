"""DAS interrogator: from raw coherent Rayleigh backscatter to strain.

Python version of MATLAB/DAS_Interrogator_Demo.m (Hartog 2017, Ch. 3.1.4, 6,
9.1.3). Checks: fading statistics, frequency decorrelation (Eq. 6.13), gauge
demodulation with Itoh unwrapping, the unwrapping limit, frequency diversity,
linearity vs gauge/pulse length, and 3x3-coupler phase recovery.

Run:  python interrogator_demo.py
"""
import numpy as np
import interrogator as di
from das_tools import ricker


def pct(x, p):
    x = np.sort(np.ravel(x))
    return x[max(0, int(round(p / 100 * x.size)) - 1)]


def main():
    rng = np.random.default_rng(3)
    P = di.defaults()
    k = di.phase_per_metre(P)
    Lfib, ds, Lp = 600.0, 0.05, 4.0
    tauP = 2 * P["n"] * Lp / P["c"]
    z_out = np.arange(10, 591, 1.0)
    LG, G = 10.0, 10
    fR = 5000.0
    dt = 1 / fR
    nt = 1000
    t = np.arange(nt) * dt
    sig = 0.02
    dnu = [0.0, 100e6, 200e6]
    F = di.scatterers(Lfib, ds, rng)
    Lim = di.limits(Lfib, LG, fR, P)
    print(f"Fibre {Lfib:.0f} m, pulse {tauP * 1e9:.0f} ns ({Lp:g} m), gauge {LG:g} m, {fR:.0f} shots/s")
    print(f"Design limits: max pulse rate {Lim['fRmax'] / 1e3:.0f} kHz, Nyquist {Lim['fNyq']:g} Hz, "
          f"max strain rate {Lim['rateMax']:.3g} 1/s, {Lim['epsPerRad']:.3g} strain per rad")

    # displacement: P wave (20 nanostrain), two vibrating patches (0.6x and 1.5x the limit)
    V, f0 = 3000.0, 60.0
    zz = np.linspace(0, 600, 6001)
    tt = np.linspace(0, 0.2, 2001)
    epsW = np.diff(ricker(tt[None, :] - 0.03 - zz[:, None] / V, f0), axis=0) / (zz[1] - zz[0])
    Aw = 20e-9 / np.abs(epsW).max()
    wv = 2 * np.pi * 250
    epsA, epsB = 0.6 * Lim["rateMax"] / wv, 1.5 * Lim["rateMax"] / wv

    def patch(zv, z1, L):
        return np.clip(zv - z1, 0, L)

    def u_fun(zv, tv):
        zv = np.asarray(zv, float)[:, None]
        tv = np.asarray(tv, float)[None, :]
        return (Aw * ricker(tv - 0.03 - zv / V, f0)
                + np.sin(wv * tv) * (epsA * patch(zv, 300, 20) + epsB * patch(zv, 450, 20)))

    print(f"Patch A strain amplitude {epsA * 1e9:.1f} nanostrain ({epsA * k * LG:.1f} rad), "
          f"patch B {epsB * 1e9:.1f} nanostrain ({epsB * k * LG:.1f} rad)")

    E = []
    for q in range(3):
        Eq = np.zeros((z_out.size, nt), complex)
        for b in range(0, nt, 250):
            cols = slice(b, min(b + 250, nt))
            Eq[:, cols] = di.backscatter(F, u_fun(F["z"], t[cols]), z_out, Lp, dnu[q], P, sig, rng)
        E.append(Eq)

    # 1. fading
    Pw = np.abs(E[0][:, 0]) ** 2
    Pw /= Pw.mean()
    print(f"\n1. Fading: P/<P> < 0.1 on {100 * np.mean(Pw < 0.1):.1f}% of positions (exponential law: "
          f"{100 * (1 - np.exp(-0.1)):.1f}%), > 3 on {100 * np.mean(Pw > 3):.1f}% (law {100 * np.exp(-3):.1f}%)")

    # 2. decorrelation
    print(f"\n2. Intensity correlation between probe frequencies (pulse {tauP * 1e9:.0f} ns, 30 fibres x 580 m)")
    zq = np.arange(10, 591, 2.0)
    xs = [0.25, 0.5, 1, 4]
    I0, I1 = [], [[] for _ in xs]
    for rep in range(30):
        Fq = di.scatterers(Lfib, ds, np.random.default_rng(100 + rep))
        u0 = np.zeros((Fq["z"].size, 1))
        I0.append(np.abs(di.backscatter(Fq, u0, zq, Lp, 0, P, 0, rng)[:, 0]) ** 2)
        for ix, x in enumerate(xs):
            I1[ix].append(np.abs(di.backscatter(Fq, u0, zq, Lp, x / tauP, P, 0, rng)[:, 0]) ** 2)
    I0 = np.concatenate(I0)
    for ix, x in enumerate(xs):
        cc = np.corrcoef(I0, np.concatenate(I1[ix]))[0, 1]
        print(f"   dnu = {x:.2f}/tau_p = {x / tauP / 1e6:5.1f} MHz: correlation {cc:.2f} "
              f"(sinc^2 law {np.sinc(x) ** 2:.2f})")

    # 3. demodulation
    zc = z_out[G // 2:-G // 2]
    off = (np.arange(16) + 0.5) / 16 * Lp - Lp / 2

    def avgP(zv):
        return np.mean([u_fun(zv + o, t) for o in off], axis=0)

    epsT = (avgP(zc + LG / 2) - avgP(zc - LG / 2)) / LG
    epsT -= epsT.mean(axis=1, keepdims=True)
    D = [di.gauge_product(e, G) for e in E]
    eps1, rate1 = di.demod_strain(D[0], k * LG, dt)
    inA = (zc > 300 + LG / 2 + Lp) & (zc < 320 - LG / 2 - Lp)
    inB = (zc > 450 + LG / 2 + Lp) & (zc < 470 - LG / 2 - Lp)
    quiet = ((zc > 30) & (zc < 280)) | ((zc > 340) & (zc < 430)) | ((zc > 490) & (zc < 580))
    err = np.sqrt(np.mean((eps1 - epsT) ** 2, axis=1))
    wave = quiet & (np.abs(epsT).max(axis=1) > 5e-9)
    print(f"\n3. Single-frequency demodulation (gauge {LG:g} m)")
    print(f"   P wave (peak 20 nanostrain): median rms error {1e9 * np.median(err[wave]):.2f} nanostrain "
          f"({100 * np.median(err[wave]) / 20e-9:.1f}% of peak)")
    dd = np.abs(rate1[:, 1:] - np.diff(eps1, axis=1) / dt).max() / np.abs(rate1).max()
    print(f"   strain rate: d(strain)/dt from unwrapped phase equals the increment output to {dd:.1e}")

    # 4. unwrapping limit
    eA = np.sqrt(np.mean((eps1[inA] - epsT[inA]) ** 2, axis=1)) / epsA
    eB = np.sqrt(np.mean((eps1[inB] - epsT[inB]) ** 2, axis=1)) / epsB
    print(f"\n4. Unwrapping (limit {Lim['rateMax']:.3g} 1/s)")
    print(f"   patch A, 0.6 x limit: rms error {100 * np.median(eA):.1f}% of the amplitude (median over channels)")
    print(f"   patch B, 1.5 x limit: rms error {100 * np.median(eB):.0f}% of the amplitude -> unwrapping fails as predicted")

    # 5. diversity
    print("\n5. Fading and frequency diversity: rms strain error in quiet channels (nanostrain)")
    names = ["frequency 1", "frequency 2", "frequency 3", "strongest", "weighted", "median"]
    errs = [np.sqrt(np.mean((di.demod_strain(d, k * LG, dt)[0] - epsT) ** 2, axis=1)) for d in D]
    for m in ["strongest", "weighted", "median"]:
        errs.append(np.sqrt(np.mean((di.demod_strain(di.aggregate(D, m), k * LG, dt)[0] - epsT) ** 2, axis=1)))
    ref = np.median(errs[0][quiet])
    print(f"   {'method':12s} {'median':>8s} {'P99':>8s} {'channels > 5x':>14s}")
    for nm, e in zip(names, errs):
        e = e[quiet]
        print(f"   {nm:12s} {1e9 * np.median(e):8.3f} {1e9 * pct(e, 99):8.3f} {int(np.sum(e > 5 * ref)):14d}")

    # 6. linearity
    print("\n6. Linearity: uniform strain ramp, 100 m of fibre, 40 realisations per ratio")
    FL = di.scatterers(120, ds, rng)
    ramp = np.linspace(0, 1, 200)
    zl = np.arange(10, 111, 1.0)
    for ratio in [1, 2, 5, 10]:
        LGr = ratio * Lp
        Gr = int(LGr)
        nl = []
        for _ in range(40):
            FL["a"] = (rng.standard_normal(FL["z"].size) + 1j * rng.standard_normal(FL["z"].size)) / np.sqrt(2)
            e0 = 3 / (k * LGr)
            Er = di.backscatter(FL, FL["z"][:, None] * (e0 * ramp)[None, :], zl, Lp, 0, P, 0, rng)
            er = di.demod_strain(di.gauge_product(Er, Gr), k * LGr, 1)[0]
            lin = e0 * (ramp - ramp.mean())
            nl.append(np.sqrt(np.mean((er - lin) ** 2, axis=1)) / e0)
        nl = np.concatenate(nl)
        print(f"   LG/Lp = {ratio:2d}: rms departure from linear {100 * np.median(nl):.2f}% of the range (median), "
              f"{100 * pct(nl, 95):.2f}% (P95)")

    # 7. 3x3 coupler
    r7 = np.random.default_rng(7)
    tc = np.arange(5000) / 5000
    phiT = 16 * np.sin(2 * np.pi * 3 * tc) + 2 * np.sin(2 * np.pi * 17 * tc)
    thT = np.deg2rad([0, -114, 127])
    M = np.array([1.0, 0.8, 1.15])
    Kc = np.array([0.9, 0.7, 0.95])
    S = M * (1 + Kc * np.sin(phiT[:, None] + thT)) + 0.01 * r7.standard_normal((tc.size, 3))
    ph1 = di.coupler3x3_phase(S, np.deg2rad([0, -120, 120]))
    cal = di.coupler3x3_calibrate(S)
    ph2 = di.coupler3x3_phase(S, cal)
    e1 = ph1 - phiT
    e2 = ph2 - phiT
    print(f"\n7. 3x3 coupler, true output angles (0, -114, 127) deg, unequal gains and fringe visibility")
    print(f"   nominal 120-degree angles, mean/std normalisation : rms phase error {np.std(e1):.3f} rad")
    print(f"   calibrated from the data (angles {np.rad2deg(cal['theta'][1]):.1f}, {np.rad2deg(cal['theta'][2]):.1f} deg)  : "
          f"rms phase error {np.std(e2):.3f} rad (noise floor ~{0.01 / np.mean(M * Kc) * np.sqrt(2 / 3):.3f})")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    eW = di.demod_strain(di.aggregate(D, "weighted"), k * LG, dt)[0]
    fig, ax = plt.subplots(1, 4, figsize=(15, 7))
    ax[0].plot(10 * np.log10(np.abs(E[0][:, 0]) ** 2), z_out, "k")
    ax[0].invert_yaxis()
    ax[0].set(xlabel="Backscatter power (dB)", ylabel="Distance (m)", title="Fading (one frequency)")
    ext = [t[0], t[-1], zc[-1], zc[0]]
    ax[1].imshow(1e9 * eps1, aspect="auto", cmap="gray", extent=ext, vmin=-30, vmax=30)
    ax[1].set(xlabel="Time (s)", title="Strain, one frequency (nanostrain)")
    ax[2].imshow(1e9 * eW, aspect="auto", cmap="gray", extent=ext, vmin=-30, vmax=30)
    ax[2].set(xlabel="Time (s)", title="Strain, 3 frequencies (weighted)")
    ax[3].semilogx(1e9 * errs[0], zc, color="0.6", label="1 frequency")
    ax[3].semilogx(1e9 * errs[4], zc, "k", label="3 frequencies")
    ax[3].invert_yaxis()
    ax[3].legend()
    ax[3].set(xlabel="rms strain error (nanostrain)", title="Noise along the fibre")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
