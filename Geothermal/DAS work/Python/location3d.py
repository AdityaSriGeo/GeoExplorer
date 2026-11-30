"""Microseismic location with a fibre of any trajectory. Python version of
MATLAB/DASLocation3D.m (Hartog 2017, Section 9.5.2). Coordinates: x east,
y north, z down (m); homogeneous medium, straight rays."""
import numpy as np


def trajectory(md, kop, build, azi_heel, turn):
    """Well path from the tangent: vertical to kop, inclination increasing at
    build (deg/30 m) to 90 deg, then azimuth changing at turn (deg/30 m)."""
    md = np.asarray(md, float)
    dmd = np.r_[0, np.diff(md)]
    inc = np.clip((md - kop) * build / 30, 0, 90)
    md_h = kop + 90 * 30 / build
    azi = azi_heel + np.maximum(0, md - md_h) * turn / 30
    T = np.column_stack([np.sin(np.radians(inc)) * np.sin(np.radians(azi)),
                         np.sin(np.radians(inc)) * np.cos(np.radians(azi)), np.cos(np.radians(inc))])
    return dict(md=md, tan=T, xyz=np.cumsum(T * dmd[:, None], axis=0))


def directivity(xyz, tan, src):
    """Relative axial-strain amplitude: P cos^2, SV |cos * (p . t)|."""
    r = np.asarray(src, float)[None, :] - xyz
    r /= np.linalg.norm(r, axis=1, keepdims=True)
    c = np.sum(r * tan, axis=1)
    p = np.array([0, 0, 1.0])[None, :] - r[:, 2:3] * r
    npn = np.linalg.norm(p, axis=1, keepdims=True)
    p = np.where(npn > 0, p / np.where(npn > 0, npn, 1), p)
    return c ** 2, np.abs(c * np.sum(p * tan, axis=1))


def _dist(A, B):
    return np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))


def search(xP, tP, xS, tS, Vp, Vs, box, h, keep=None, want_post=False):
    """Exhaustive L1 search with the origin time eliminated (median residual)."""
    ax = [np.arange(box[d][0], box[d][1] + h / 2, h) for d in range(3)]
    X, Y, Z = np.meshgrid(*ax, indexing="ij")
    G = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    ok = np.ones(G.shape[0], bool) if keep is None else keep(G)
    m = np.full(G.shape[0], np.inf)
    obs = np.r_[tP, tS]
    idx = np.flatnonzero(ok)
    for b in range(0, idx.size, 4000):
        ii = idx[b:b + 4000]
        pred = np.hstack([_dist(G[ii], xP) / Vp, _dist(G[ii], xS) / Vs])
        res = obs[None, :] - pred
        t0 = np.median(res, axis=1, keepdims=True)
        m[ii] = np.abs(res - t0).sum(axis=1)
    ib = int(np.argmin(m))
    out = dict(xyz=G[ib], misfit=m[ib])
    if want_post:
        b = m[ib] / obs.size
        out["post"] = np.exp(-(m - m[ib]) / b).reshape(X.shape)
        out["ax"] = ax
    return out


def locate(xP, tP, xS, tS, Vp, Vs, box, h):
    """Coarse grid h, then 5 m within +-2h, then 1 m within +-15 m; 90% marginal
    intervals from the 1 m grid."""
    s0 = search(xP, tP, xS, tS, Vp, Vs, box, h)
    s1 = search(xP, tP, xS, tS, Vp, Vs, [(c - 2 * h, c + 2 * h) for c in s0["xyz"]], 5)
    s2 = search(xP, tP, xS, tS, Vp, Vs, [(c - 15, c + 15) for c in s1["xyz"]], 1, want_post=True)
    n = tP.size + tS.size
    ci = np.zeros((3, 2))
    for d in range(3):
        mg = s2["post"].sum(axis=tuple(i for i in range(3) if i != d))
        c = np.cumsum(mg) / mg.sum()
        ci[d] = [s2["ax"][d][np.argmax(c >= 0.05)], s2["ax"][d][np.argmax(c >= 0.95)]]
    return dict(xyz=s2["xyz"], misfit=s2["misfit"], b=s2["misfit"] / n, ci=ci)


def mirror_odds(L, xP, tP, xS, tS, Vp, Vs, box, h, nrm, p0):
    """Best solution on the other side of the plane (p0, nrm) and its posterior
    log-odds against the best solution."""
    nrm, p0 = np.asarray(nrm, float), np.asarray(p0, float)
    side0 = (L["xyz"] - p0) @ nrm

    def keep(G):
        return ((G - p0) @ nrm) * side0 < 0

    s0 = search(xP, tP, xS, tS, Vp, Vs, box, h, keep)
    s1 = search(xP, tP, xS, tS, Vp, Vs, [(c - 2 * h, c + 2 * h) for c in s0["xyz"]], 5, keep)
    s2 = search(xP, tP, xS, tS, Vp, Vs, [(c - 15, c + 15) for c in s1["xyz"]], 1, keep)
    return dict(xyz=s2["xyz"], misfit=s2["misfit"], log_odds=-(s2["misfit"] - L["misfit"]) / L["b"])
