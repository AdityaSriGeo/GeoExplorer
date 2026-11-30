"""DAS microseismic monitoring workflow (downhole fibre, EGS well).

Python version of MATLAB/DAS_Microseismic_Demo.m. On a synthetic record with
a known answer:
  1. pre-processing   bad channels, common mode, band-pass, f-k filter
  2. conversion       strain rate -> strain, strain rate -> particle velocity
  3. detection        (a) STA/LTA + coincidence (b) semblance (c) template matching
  4-5. picking and grid-search location with 90% intervals
  6. relative magnitudes
Each step prints a check against the truth.

Run:  python microseismic_demo.py      (needs numpy; matplotlib for the figure)
"""
import time
import numpy as np
import das_tools as dt_
from synthetic import make_microseismic


def report_detections(name, t_det, ev, D):
    """A detection counts for an event if it lies between its first P on the
    fibre - 20 ms and its last S + 20 ms."""
    t_det = np.asarray(t_det)
    used = np.zeros(len(t_det), bool)
    hit = np.zeros(len(ev["t0"]), bool)
    for e in range(len(ev["t0"])):
        R = np.sqrt(ev["r"][e] ** 2 + (D["z"] - ev["zs"][e]) ** 2)
        a = ev["t0"][e] + R.min() / D["Vp"] - 0.02
        b = ev["t0"][e] + R.max() / D["Vs"] + 0.02
        i = np.flatnonzero((t_det >= a) & (t_det <= b) & ~used)
        if len(i):
            hit[e] = used[i[0]] = True
    print(f"   {name}: {len(t_det)} detections, {hit.sum()} of {len(hit)} true events found, "
          f"{(~used).sum()} false; missed events: {(np.flatnonzero(~hit) + 1).tolist()}")


def main():
    D = make_microseismic(1)
    X, t, z, dt, dz = D["X"], D["t"], D["z"], D["dt"], D["dz"]
    ev = D["events"]
    tv_true = ev["t0"] + ev["r"] / D["Vp"]
    sig = D["sigma"]
    nrm = lambda A: np.sqrt(np.mean(A ** 2)) / sig
    corr = lambda a, b: np.sum(a * b) / np.sqrt(np.sum(a ** 2) * np.sum(b ** 2))
    print(f"Synthetic: {len(z)} channels x {len(t)} samples, {len(ev['t0'])} events, noise std {sig:.3g}")

    # 1. pre-processing
    print("\n1. Pre-processing (RMS of data - clean signal, in units of the random noise std)")
    print(f"   raw data                    : {nrm(X - D['clean']):6.2f}")
    X, bad = dt_.fix_bad_channels(X)
    print(f"   bad channels found {bad.sum()} (true {D['bad_true'].sum()}, matched {(bad & D['bad_true']).sum()}); "
          f"after repair : {nrm(X - D['clean']):6.2f}")
    X = dt_.common_mode(X)
    print(f"   after common-mode removal   : {nrm(X - D['clean']):6.2f}")
    f1, f2, cmin = 20, 300, 2500
    X = dt_.bandpass(X, dt, f1, f2)
    clean_b = dt_.bandpass(D["clean"], dt, f1, f2)
    print(f"   after band-pass {f1}-{f2} Hz    : {nrm(X - clean_b):6.2f} (vs band-passed clean)")
    X = dt_.fk_filter(X, dt, dz, cmin)
    clean_f = dt_.fk_filter(clean_b, dt, dz, cmin)
    print(f"   after f-k filter |c| > {cmin}   : {nrm(X - clean_f):6.2f}; signal kept by the f-k filter: "
          f"{100 * np.sum(clean_f ** 2) / np.sum(clean_b ** 2):.1f}% of its energy")
    tube_f = dt_.fk_filter(dt_.bandpass(D["tube"], dt, f1, f2), dt, dz, cmin)
    print(f"   tube-wave energy left after the f-k filter: {100 * np.sum(tube_f ** 2) / np.sum(D['tube'] ** 2):.2f}%")
    Xp = X

    # 2. conversion
    print("\n2. Conversion")
    v_ref = dt_.bandpass(D["v_gauge"] - D["v_gauge"].mean(axis=0, keepdims=True), dt, f1, f2)
    v_clean = dt_.bandpass(dt_.strain_rate_to_velocity(D["clean"], dz), dt, f1, f2)
    v_data = dt_.strain_rate_to_velocity(Xp, dz)
    print(f"   velocity from strain rate, noise-free: correlation with true gauge-averaged v_z "
          f"{corr(v_clean, v_ref):.4f}, amplitude ratio {np.sqrt(np.mean(v_clean ** 2) / np.mean(v_ref ** 2)):.3f}")
    print(f"   velocity from processed data         : correlation {corr(v_data, dt_.fk_filter(v_ref, dt, dz, cmin)):.3f}")
    eps_ = dt_.strain_rate_to_strain(Xp, dt, f1)
    back = np.diff(eps_, axis=1) / dt
    mid = 0.5 * (Xp[:, :-1] + Xp[:, 1:])
    print(f"   strain (time integral): d(strain)/dt reproduces the strain rate, correlation "
          f"{corr(back, dt_.bandpass(mid, dt, f1, f2)):.4f}")

    # 3a. STA/LTA
    print("\n3a. STA/LTA (5 ms / 100 ms, ratio > 4; channels held on for 0.1 s; trigger when 20% more channels are on than in the noise background)")
    R = dt_.sta_lta(Xp, dt, 0.005, 0.1)
    t_trig = dt_.coincidence(R, t, 4, 0.2, 0.25, 0.1)
    report_detections("STA/LTA", t_trig, ev, D)
    print(f"   trigger times: {np.round(t_trig, 3)} s (true first P arrivals: {np.round(tv_true, 3)} s)")

    # 3b. semblance
    print("\n3b. Semblance along hyperbolic P moveouts (every 5th channel, 1000 samples/s)")
    ich, it = slice(None, None, 5), slice(None, None, 2)
    tic = time.time()
    zv_grid, r_grid = np.arange(0, 1501, 30), np.arange(50, 801, 30)
    Sb = dt_.semblance_scan(Xp[ich, it], t[it], z[ich], D["Vp"], zv_grid, r_grid, 0.01)
    print(f"   scan of {len(zv_grid) * len(r_grid)} hypotheses in {time.time() - tic:.1f} s")
    S = Sb["S"]
    thr_s = np.median(S) + 12 * 1.4826 * np.median(np.abs(S - np.median(S)))
    tv, sv = dt_.peak_times(S, t[it], thr_s, 0.35)
    cat = []
    for k in range(len(tv)):
        i = int(np.flatnonzero(t[it] == tv[k])[0])
        c = {"zv": Sb["zv"][i], "r": Sb["r"][i]}
        s = dt_.stack_along(Xp, t, z, D["Vp"], c["zv"], c["r"])
        env = dt_.envelope(s)[0]
        env[np.abs(t - tv[k]) >= 0.02] = 0
        c["tv"] = t[int(np.argmax(env))]
        cat.append(c)
    report_detections("Semblance", [c["tv"] for c in cat], ev, D)
    for k, c in enumerate(cat):
        e = int(np.argmin(np.abs(tv_true - c["tv"])))
        print(f"   detection {k + 1} (semblance {sv[k]:.2f}): vertex time {c['tv']:.4f} s (true {tv_true[e]:.4f}), "
              f"first location r = {c['r']:3.0f} m, z = {c['zv']:4.0f} m (true event {e + 1}: r {ev['r'][e]:3.0f}, z {ev['zs'][e]:4.0f})")

    # 4-5. picking and location
    print("\n4-5. AIC picks and grid-search location")
    print(f"   {'event':5s} {'P':>6s} {'S':>6s} {'r (90%)':>16s} {'true':>6s} {'z':>6s} {'(90%)':>16s} "
          f"{'true':>7s} {'err(m)':>7s} {'b(ms)':>8s}")
    locs = []
    for c in cat:
        Rz = np.sqrt(c["r"] ** 2 + (z - c["zv"]) ** 2)
        tp0 = c["tv"] + (Rz - c["r"]) / D["Vp"]
        ts0 = c["tv"] - c["r"] / D["Vp"] + Rz / D["Vs"]
        tp, snrP = dt_.pick_phase(Xp, t, tp0, 0.012, 0.005)
        ts, snrS = dt_.pick_phase(Xp, t, ts0, 0.02, 0.005)
        okP, okS = snrP > 3, snrS > 3
        L1 = dt_.locate_grid(z[okP], tp[okP], z[okS], ts[okS], D["Vp"], D["Vs"],
                             np.arange(0, 1001, 10.0), np.arange(0, 1501, 10.0))
        L1 = dt_.locate_grid(z[okP], tp[okP], z[okS], ts[okS], D["Vp"], D["Vs"],
                             np.arange(max(0, L1["r"] - 40), L1["r"] + 41, 1.0),
                             np.arange(max(0, L1["z"] - 40), L1["z"] + 41, 1.0))
        e = int(np.argmin(np.abs(tv_true - c["tv"])))
        err = np.hypot(L1["r"] - ev["r"][e], L1["z"] - ev["zs"][e])
        print(f"   {e + 1:<5d} {okP.sum():6d} {okS.sum():6d} {L1['r']:4.0f} ({L1['rCI'][0]:3.0f}-{L1['rCI'][1]:3.0f}) "
              f"{ev['r'][e]:6.0f} {L1['z']:6.0f} ({L1['zCI'][0]:4.0f}-{L1['zCI'][1]:4.0f}) {ev['zs'][e]:7.0f} "
              f"{err:7.1f} {1e3 * L1['b']:8.2f}")
        L1.update(event=e, tp=tp, okP=okP)
        locs.append(L1)

    # sensitivity to the velocity model: relocate the first event with Vp, Vs 2% too low
    L0 = locs[0]
    Rz = np.sqrt(L0["r"] ** 2 + (z - L0["z"]) ** 2)
    ts, snrS = dt_.pick_phase(Xp, t, L0["t0"] + Rz / D["Vs"], 0.02, 0.005)
    okP = L0["okP"]
    Lw = dt_.locate_grid(z[okP], L0["tp"][okP], z[snrS > 3], ts[snrS > 3], 0.98 * D["Vp"], 0.98 * D["Vs"],
                         np.arange(200, 501, 1.0), np.arange(650, 951, 1.0))
    e = L0["event"]
    print(f"   velocity model 2% too slow: event {e + 1} located at r {Lw['r']:.0f} m, z {Lw['z']:.0f} m, error "
          f"{np.hypot(Lw['r'] - ev['r'][e], Lw['z'] - ev['zs'][e]):.0f} m, 90% interval r {Lw['rCI'][0]:.0f}-{Lw['rCI'][1]:.0f} m;\n"
          "   the interval reflects pick noise only, so model errors must be added separately on real data")

    # 6a. relative magnitude
    print("\n6a. Relative magnitude (reference: the first located event)")
    logA = [dt_.log_amplitude(Xp, t, z, L1["tp"], L1["okP"], L1["r"], L1["z"], 0.003) for L1 in locs]
    ref = locs[0]["event"]
    for L1, la in zip(locs, logA):
        e = L1["event"]
        print(f"   event {e + 1}: dM = {(la - logA[0]) / 1.5:+5.2f} (true {ev['M'][e] - ev['M'][ref]:+5.2f})")

    # 3c. template matching
    print("\n3c. Template matching (each located event as a template; channels with template SNR > 4;"
          " matches overlapping a catalogued event are skipped)")
    m = int(round(0.26 / dt))
    noise_e = m * np.median(np.mean(Xp[:, :int(round(0.25 / dt))] ** 2, axis=1))
    tvs = np.array([c["tv"] for c in cat])
    new = []
    for k, c in enumerate(cat):
        i0 = int(round((c["tv"] - 0.01 - t[0]) / dt))
        Tm = Xp[:, i0:i0 + m]
        use = (Tm ** 2).sum(axis=1) > 4 * noise_e
        cc, _ = dt_.template_match(Xp[use], Tm[use])
        tc = t[:len(cc)] + 0.01
        med = np.median(cc)
        thr = med + 12 * 1.4826 * np.median(np.abs(cc - med))
        tk, vk = dt_.peak_times(cc, tc, thr, 0.3)
        for q in range(len(tk)):
            dts = tk[q] - tvs
            if np.any((dts > -0.27) & (dts < 0.27)):
                continue
            j = int(round((tk[q] - 0.01 - t[0]) / dt))
            Y = Xp[use, j:j + m]
            ratio = np.sum(Tm[use] * Y) / np.sum(Tm[use] ** 2)
            new.append((tk[q], vk[q], k, ratio))
            print(f"   template {k + 1} (event {locs[k]['event'] + 1}, {use.sum()} channels): NEW detection at {tk[q]:.3f} s, "
                  f"mean CC {vk[q]:.2f} (threshold {thr:.2f}), amplitude ratio {ratio:.3f} -> dM = {np.log10(max(ratio, 1e-12)) / 1.5:+.2f}")
    for tq, vq, k, ratio in new:
        e = int(np.argmin(np.abs(tv_true - tq)))
        eT = locs[k]["event"]
        print(f"   -> matches true event {e + 1} (time error {1e3 * abs(tv_true[e] - tq):.1f} ms); true dM relative to "
              f"event {eT + 1} = {ev['M'][e] - ev['M'][eT]:+.2f}; located at the template position "
              f"r {locs[k]['r']:.0f} m, z {locs[k]['z']:.0f} m (true {ev['r'][e]:.0f}, {ev['zs'][e]:.0f})")
    if not new:
        print("   no new detections")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 4, figsize=(15, 7))
    ext = [t[0], t[-1], z[-1], z[0]]
    ax[0].imshow(D["X"], aspect="auto", cmap="gray", extent=ext, vmin=-15 * sig, vmax=15 * sig)
    ax[0].set(title="Raw strain rate", xlabel="Time (s)", ylabel="Depth (m)")
    ax[1].imshow(Xp, aspect="auto", cmap="gray", extent=ext, vmin=-4 * sig, vmax=4 * sig)
    ax[1].set(title="Processed", xlabel="Time (s)")
    ax[2].plot(t[it], S, "k", label="semblance")
    ax[2].axhline(thr_s, color="r", ls="--", label="threshold")
    ax[2].plot(tv_true, np.full(len(tv_true), 1.02 * S.max()), "rv", label="true events")
    ax[2].set(title="Semblance detector", xlabel="Time (s)", ylabel="Max semblance")
    ax[2].legend(loc="upper right")
    for L1 in locs:
        ax[3].plot(L1["r"], L1["z"], "ko", ms=9, mfc="none")
        ax[3].plot(ev["r"][L1["event"]], ev["zs"][L1["event"]], "r+", ms=10)
    ax[3].plot(0 * z, z, "b", lw=3)
    ax[3].set(xlim=(0, 800), ylim=(1500, 0), title="Locations (o) and truth (+)",
              xlabel="Distance from well (m)", ylabel="Depth (m)")
    ax[3].grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
