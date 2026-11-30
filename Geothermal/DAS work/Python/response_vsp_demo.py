"""DAS response to seismic waves, gauge-length choice and borehole-seismic
products. Python version of MATLAB/DAS_Response_VSP_Demo.m (Hartog 2017,
Section 9.1). Checks: gauge filter vs sinc, gauge-length trade-off, helical
cable, depth-variable gauge length on raw backscatter (measured vs predicted
SNR gain), polarity of up-going waves, corridor stack.

Run:  python response_vsp_demo.py
"""
import numpy as np
import das_tools as dt_
import interrogator as di
import response as rs


def peak_polarity(Up, Dn):
    iu = np.argmax(np.abs(Up), axis=1)
    idn = np.argmax(np.abs(Dn), axis=1)
    r = np.arange(Up.shape[0])
    return int(np.median(np.sign(Up[r, iu]) * np.sign(Dn[r, idn])))


def snr_fit(ph, tr, in_sig, in_noise):
    a = np.sum(ph[in_sig] * tr[in_sig]) / np.sum(tr[in_sig] ** 2)
    return abs(a) * np.abs(tr[in_sig]).max() / np.std(ph[in_noise], ddof=1)


def main():
    # 1. gauge filter
    print("1. Gauge filter: gauge-differenced sinusoidal wave vs sinc(k LG)")
    LG, dz = 10.0, 0.05
    zz = np.arange(0, 400 + dz / 2, dz)
    for k in [0.02, 0.05, 0.08, 0.1, 0.15]:
        u = np.sin(2 * np.pi * k * zz) / (2 * np.pi * k)
        n = int(round(LG / dz))
        g = (u[n:] - u[:-n]) / LG
        print(f"   k = {k:.2f} 1/m: measured {np.abs(g).max():.4f}, sinc {abs(rs.gauge_filter(k, LG)):.4f}")
    print("   first notch (Hz) for LG = 5/10/20/40 m:")
    for V in [1450, 2000, 3400, 5800]:
        print(f"     V = {V:4d} m/s: " + "".join(f"{x:7.0f}" for x in rs.first_notch(V, np.array([5, 10, 20, 40]))))

    # 2. trade-off
    r = np.arange(0.05, 1.2001, 0.05)
    T = rs.gauge_tradeoff(r)
    i_max = int(np.argmax(T["amp"]))
    r10 = r[np.flatnonzero(T["width"] > 1.10)[0]]
    print("\n2. Gauge-length trade-off (LG / dominant wavelength)")
    print("   r     : " + "".join(f"{x:6.2f}" for x in r[1::2]))
    print("   signal: " + "".join(f"{x:6.2f}" for x in T["amp"][1::2]))
    print("   width : " + "".join(f"{x:6.2f}" for x in T["width"][1::2]))
    print(f"   signal is largest at r = {r[i_max]:.2f}; the wavelet is >10% wider from r = {r10:.2f}")
    r_opt = min(r[i_max], r10)
    print(f"   choice used below: r = {r_opt:.2f}")

    # 3. helical cable
    print("\n3. Helically wound fibre: mean axial strain over a turn (unit strain)")
    th = np.deg2rad([0, 30, 60, 90])
    for a in np.deg2rad([0, 30, np.degrees(np.arctan(np.sqrt(2))), 70]):
        p, s = rs.helical_response(th, a)
        pc = np.cos(a) ** 2 * np.cos(th) ** 2 + 0.5 * np.sin(a) ** 2 * np.sin(th) ** 2
        sc = np.sin(th) * np.cos(th) * (0.5 * np.sin(a) ** 2 - np.cos(a) ** 2)
        print(f"   wrap {np.degrees(a):4.1f} deg: P " + "".join(f"{x:6.3f}" for x in p) + " | SV "
              + "".join(f"{x:6.3f}" for x in s) + f" | max |closed form - sampled| {np.abs(np.r_[p - pc, s - sc]).max():.1e}")

    # 4. depth-variable gauge length on raw backscatter
    print("\n4. Zero-offset VSP from raw backscatter: fixed vs depth-variable gauge length")
    rng = np.random.default_rng(21)
    P = di.defaults()
    kph = di.phase_per_metre(P)
    top, V, rho, f0, tS = [0, 250, 600], np.array([2000, 3000, 5500.0]), [2.10, 2.35, 2.65], 60.0, 0.1
    wav = lambda tt: tt * np.exp(-(np.pi * f0 * tt) ** 2)
    sc = 10e-9 / (np.abs(np.diff(wav(np.linspace(-0.05, 0.05, 2001)))).max() / (0.1 / 2000) / V[0])
    dt = 1 / 2000
    t = np.arange(1000) * dt
    zO = np.arange(25, 976, 1.0)
    F = di.scatterers(1000, 0.1, rng)
    E = []
    for dnu in [0, 150e6, 300e6]:
        Eq = np.zeros((zO.size, t.size), complex)
        for b in range(0, t.size, 250):
            cols = slice(b, b + 250)
            M = rs.layered_vsp(F["z"], t[cols], top, V, rho, f0, tS, wav)
            Eq[:, cols] = di.backscatter(F, sc * (M["uDn"] + M["uUp"]), zO, 2.0, dnu, P, 0.05, rng)
        E.append(Eq)
    Mz = rs.layered_vsp(zO, t, top, V, rho, f0, tS, wav)
    uz = sc * (Mz["uDn"] + Mz["uUp"])
    layO = (zO[:, None] >= np.array(top)[None, :]).sum(axis=1)
    LGfix = 4
    LGopt = rs.optimum_gauge(V[layO - 1], f0, r_opt, 4, 2)
    SNR = np.full((zO.size, 2), np.nan)
    for G in np.unique(np.r_[LGfix, LGopt]):
        D = [di.gauge_product(e, G) for e in E]
        ph = di.demod_strain(di.aggregate(D, "weighted"), kph * G, dt)[0] * kph * G
        for j in range(G // 2, zO.size - G // 2):
            if G != LGfix and G != LGopt[j]:
                continue
            tr = kph * (uz[j + G // 2] - uz[j - G // 2])
            ins = (t > tS + Mz["T"][j] - 1.5 / f0) & (t < tS + Mz["T"][j] + 1.5 / f0)
            inn = t < tS + Mz["T"][j] - 2 / f0
            val = snr_fit(ph[j - G // 2], tr, ins, inn)
            if G == LGfix:
                SNR[j, 0] = val
            if G == LGopt[j]:
                SNR[j, 1] = val
    Tf = rs.gauge_tradeoff(np.arange(0.01, 1.2001, 0.01))
    lam = V / f0
    print(f"   {'layer':12s} {'lambda':>8s} {'LG opt':>8s} {'SNR 4 m':>8s} {'SNR opt':>10s} {'gain':>10s} {'predicted':>10s}")
    ends = [250, 600, 1000]
    for l in range(3):
        inl = (layO == l + 1) & (zO > top[l] + 30) & (zO < ends[l] - 30) & np.all(np.isfinite(SNR), axis=1)
        Lo = LGopt[np.flatnonzero(inl)[0]]
        pg = np.interp(Lo / lam[l], Tf["r"], Tf["amp"]) / np.interp(LGfix / lam[l], Tf["r"], Tf["amp"])
        print(f"   {top[l]:4d}-{ends[l]:4d} m {lam[l]:7.0f} m {Lo:6d} m {np.median(SNR[inl, 0]):8.1f} "
              f"{np.median(SNR[inl, 1]):10.1f} {np.median(SNR[inl, 1] / SNR[inl, 0]):10.2f} {pg:10.2f}")

    # 5-6. polarity and corridor stack
    print("\n5. Polarity of up-going waves (4 layers, reflector at 1150 m below the 998 m fibre)")
    top, V, rho = [0, 250, 600, 1150], [2000, 3000, 5500, 4200], [2.10, 2.35, 2.65, 2.45]
    tS, dt = 0.03, 1 / 2000
    t = np.arange(2000) * dt
    L, dz = 10, 2.0
    z = np.arange(0, 999, dz)
    zf = np.arange(z[0] - L / 2, z[-1] + L / 2 + 0.5, 1.0)
    off = L // 2
    iC = np.round(z - zf[0]).astype(int)
    M = rs.layered_vsp(zf, t, top, V, rho, f0, tS, wav)
    vDn = np.gradient(M["uDn"], dt, axis=1)
    vUp = np.gradient(M["uUp"], dt, axis=1)
    rate = lambda v: (v[iC + off] - v[iC - off]) / L
    gavg = lambda v: dt_.mov_centered(v.T, L + 1, "mean").T
    Xdn, Xup = rate(vDn), rate(vUp)
    sigma = np.abs(Xdn).max() / 50
    print("   true reflection coefficients (displacement): " + " ".join(f"{x:+.3f}" for x in M["R"])
          + f" at {top[1:]} m, two-way times " + " ".join(f"{1e3 * x:.1f}" for x in M["TWT"]) + " ms")
    inn = (z > 400) & (z < 560)
    vUpG, vDnG = gavg(vUp), gavg(vDn)
    sD = peak_polarity(np.cumsum(Xup[inn], axis=1), np.cumsum(Xdn[inn], axis=1))
    sG = peak_polarity(vUpG[iC[inn]], vDnG[iC[inn]])
    print(f"   sign of up-going peak x sign of down-going peak, receivers 400-560 m (R = {M['R'][1]:+.3f}): "
          f"DAS strain {sD:+d}, geophone {sG:+d}")
    rng = np.random.default_rng(4)

    def process(seed_rng):
        X = Xdn + Xup + sigma * seed_rng.standard_normal(Xdn.shape) \
            + 3 * sigma * dt_.mov_centered(seed_rng.standard_normal(t.size), 30, "mean")[None, :]
        Xp = dt_.bandpass(dt_.common_mode(X), dt, 10, 150)
        tt = dt_.first_breaks(Xp, t, 0.008)
        Dn, Up = dt_.up_down_separation(dt_.strain_rate_to_velocity(Xp, dz), dt, dz)
        return Dn, Up, tt

    Dn, Up, tt = process(rng)
    sC = peak_polarity(Up[inn], Dn[inn])
    print(f"   after strain rate -> velocity conversion and f-k separation: {sC:+d} (geophone sign restored: {sC == sG})")

    print("\n6. Corridor stack (window 60 ms after the down-going arrival)")
    cs, tw, _ = rs.corridor_stack(Up, Dn, t, tt - tS, tS, 0.06, 0.8)
    print(f"   {'reflector':10s} {'TWT true':>10s} {'TWT stack':>10s} {'R true':>10s} {'R stack':>10s}")
    for i in range(3):
        w = np.flatnonzero(np.abs(tw - M["TWT"][i]) < 0.012)
        im = w[np.argmax(np.abs(cs[w]))]
        print(f"   {top[i + 1]:6d} m {1e3 * M['TWT'][i]:9.1f} ms {1e3 * tw[im]:8.1f} ms {M['R'][i]:+10.3f} {cs[im]:+10.3f}")
    Rr = np.zeros((40, 3))
    for s in range(40):
        Dn, Up, tt = process(np.random.default_rng(s + 1))
        cr = rs.corridor_stack(Up, Dn, t, tt - tS, tS, 0.06, 0.8)[0]
        for i in range(3):
            w = np.flatnonzero(np.abs(tw - M["TWT"][i]) < 0.012)
            Rr[s, i] = cr[w[np.argmax(np.abs(cr[w]))]]
    print("   40 noise realisations: R = " + "  ".join(f"{m:+.3f}+-{sd:.3f}" for m, sd in zip(Rr.mean(0), Rr.std(0, ddof=1)))
          + " (mean +- std; true " + " ".join(f"{x:+.3f}" for x in M["R"]) + ")")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 4, figsize=(15, 6))
    kk = np.linspace(0, 0.3, 400)
    ax[0].plot(kk, np.abs(rs.gauge_filter(kk, 10)), "k", label="gauge 10 m")
    ax[0].plot(kk, np.abs(rs.gauge_filter(kk, 10) * rs.gauge_filter(kk, 4)), "r--", label="x pulse 4 m")
    ax[0].set(xlabel="Wavenumber (1/m)", ylabel="|response|", title="Wavenumber response")
    ax[0].legend()
    ax[1].plot(T["r"], T["amp"], "k", label="relative signal")
    ax[1].plot(T["r"], T["width"] - 1, "r", label="wavelet broadening")
    ax[1].axvline(r_opt, ls="--", color="0.5")
    ax[1].set(xlabel="LG / dominant wavelength", title="Gauge-length trade-off")
    ax[1].legend()
    cl = 0.3 * np.abs(Dn).max()
    ax[2].imshow(Up, aspect="auto", cmap="gray", extent=[t[0], t[-1], z[-1], z[0]], vmin=-cl, vmax=cl)
    ax[2].plot(tt, z, "r")
    ax[2].set(xlabel="Time (s)", ylabel="Depth (m)", title="Up-going particle velocity")
    ax[3].plot(cs, 1e3 * tw, "k")
    ax[3].invert_yaxis()
    for x in M["TWT"]:
        ax[3].axhline(1e3 * x, color="r", ls=":")
    ax[3].set(xlabel="Reflection coefficient", ylabel="Two-way time (ms)", title="Corridor stack")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
