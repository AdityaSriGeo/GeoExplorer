"""Microseismic location with vertical, L-shaped and turning fibre trajectories.

Python version of MATLAB/DAS_DeviatedWell_Location_Demo.m (Hartog 2017,
Section 9.5.2). Picks every 10 m where the directivity is > 0.05 of its
maximum, Gaussian pick noise 0.5 ms (P) and 1 ms (S). Checks: location error,
90% intervals and the posterior odds of the mirror image across the vertical
plane of the heel.

Run:  python deviated_well_demo.py   (about 1-2 min)
"""
import numpy as np
import location3d as l3


def main():
    rng = np.random.default_rng(5)
    Vp, Vs, sP, sS = 5800.0, 3400.0, 0.5e-3, 1e-3
    md = np.arange(0, 2601, 10.0)
    W = [l3.trajectory(md[md <= 2000], 1e9, 6, 0, 0), l3.trajectory(md, 800, 6, 0, 0), l3.trajectory(md, 800, 6, 0, 1)]
    names = ["A vertical", "B L-shaped (planar)", "C turning lateral"]
    ev = np.array([[250, 700, 1000], [-180, 1200, 1300], [400, 1500, 900], [120, 400, 1150], [-350, 900, 800.0]])
    box = [(-800, 800), (-400, 2200), (0, 2000)]
    h = 40
    for w, Wi in enumerate(W):
        print(f"\n{names[w]}: fibre ends at x {Wi['xyz'][-1, 0]:.0f}, y {Wi['xyz'][-1, 1]:.0f}, z {Wi['xyz'][-1, 2]:.0f} m")
        print(f"   {'event':5s} {'nP':>6s} {'nS':>6s} {'located (x y z)':>18s} {'error':>10s} {'90% widths x/y/z':>20s} "
              f"{'mirror odds':>12s} {'err to mirror':>14s}")
        for e, src in enumerate(ev, 1):
            aP, aS = l3.directivity(Wi["xyz"], Wi["tan"], src)
            d = np.linalg.norm(Wi["xyz"] - src, axis=1)
            iP, iS = aP > 0.05, aS > 0.025
            tP = d[iP] / Vp + sP * rng.standard_normal(iP.sum())
            tS = d[iS] / Vs + sS * rng.standard_normal(iS.sum())
            L = l3.locate(Wi["xyz"][iP], tP, Wi["xyz"][iS], tS, Vp, Vs, box, h)
            err = np.linalg.norm(L["xyz"] - src)
            x, y, zz = L["xyz"]
            if w == 0:
                rT, rL = np.hypot(src[0], src[1]), np.hypot(x, y)
                daz = abs(np.degrees(np.angle(np.exp(1j * (np.arctan2(x, y) - np.arctan2(src[0], src[1]))))))
                print(f"   {e:<5d} {iP.sum():6d} {iS.sum():6d} {x:6.0f} {y:5.0f} {zz:5.0f} {err:9.0f} m   "
                      f"r error {abs(rL - rT):.1f} m, z error {abs(zz - src[2]):.1f} m, azimuth error {daz:.0f} deg")
            else:
                o = l3.mirror_odds(L, Wi["xyz"][iP], tP, Wi["xyz"][iS], tS, Vp, Vs, box, h, [1, 0, 0], [0, 0, 0])
                odds = "< 1e-300" if o["log_odds"] < -700 else f"{np.exp(o['log_odds']):.1e}"
                wd = np.diff(L["ci"], axis=1).ravel()
                print(f"   {e:<5d} {iP.sum():6d} {iS.sum():6d} {x:6.0f} {y:5.0f} {zz:5.0f} {err:9.1f} m "
                      f"{wd[0]:6.0f} {wd[1]:6.0f} {wd[2]:6.0f} {odds:>12s} {np.linalg.norm(L['xyz'] - src * [-1, 1, 1]):12.1f} m")
    src = ev[0]
    Wv = W[0]
    aP, aS = l3.directivity(Wv["xyz"], Wv["tan"], src)
    d = np.linalg.norm(Wv["xyz"] - src, axis=1)
    iP, iS = aP > 0.05, aS > 0.025
    m = []
    for k in range(4):
        c, s = np.cos(np.radians(90 * k)), np.sin(np.radians(90 * k))
        s2 = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ src
        r = np.r_[d[iP] / Vp - np.linalg.norm(Wv["xyz"][iP] - s2, axis=1) / Vp,
                  d[iS] / Vs - np.linalg.norm(Wv["xyz"][iS] - s2, axis=1) / Vs]
        m.append(np.abs(r - np.median(r)).sum())
    print("\nVertical fibre, noise-free picks of event 1 rotated by 0/90/180/270 deg about the well: misfit "
          + " ".join(f"{x:.1e}" for x in m) + " s")


if __name__ == "__main__":
    main()
