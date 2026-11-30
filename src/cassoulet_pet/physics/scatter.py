"""TOF single-scatter simulation (Watson 2000, TOF extension Watson 2007) and singles-based randoms.

Backend-neutral (xp = numpy, cupy or the torch shim); ray integrals come from a supplied `fwd(a, b, img)`
(parallelproj Joseph, CPU or GPU). Physics (Klein-Nishina, both broken paths, energy acceptance, incidence and solid angles)
with these additions:

- coarse detector grid on the DMI polygon (crystal ids + fractional rows), interpolated to
  any crystal pair (periodic transaxial, linear axial);
- stratified scatter points (one random voxel per cell, weight = cell volume above mu cut);
- TOF: emission on S->A at distance u from S has tau = (R_SA - R_SB)/2 - u, on S->B at v has
  tau = (R_SA - R_SB)/2 + v, with tau = (d_A - d_B)/2 positive towards B. Paths are cut in
  chunks, deposited on a 5 mm tau grid, convolved with the TOF Gaussian and integrated
  over the TOF bins (the bins span the coincidence window, so TOF sum == windowed non-TOF);
- geometric normalization R_AB^2 / (cos_A cos_B): the result is per unit LOR measure, i.e.
  in the same space as the worker's normalized trues (line integral x attenuation);
- absolute constants kept (KN normalized by the 511 keV total cross-section), so the ratio
  scatter / (eps511^2 * trues) is an independent single-scatter fraction estimate.
"""

import math, time
import numpy as np
from scipy.special import ndtr

from .geometry import axial_centres, detector_endpoints
from .detector import face_normals


def total_kn(e_kev):
    a = np.asarray(e_kev, dtype="f8") / 511.0
    l = np.log1p(2 * a)
    return 0.75 * (
        (1 + a) / a**2 * (2 * (1 + a) / (1 + 2 * a) - l / a)
        + l / (2 * a)
        - (1 + 3 * a) / (1 + 2 * a) ** 2
    )


def _total_kn_xp(xp, e):
    a = e / 511.0
    l = xp.log1p(2 * a)
    return 0.75 * (
        (1 + a) / a**2 * (2 * (1 + a) / (1 + 2 * a) - l / a)
        + l / (2 * a)
        - (1 + 3 * a) / (1 + 2 * a) ** 2
    )


def _host(a):
    """Copy a NumPy / CuPy / PyTorch array to a NumPy array."""
    if hasattr(a, "get"):
        return a.get()
    if hasattr(a, "detach"):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def _ndtr(xp, x):
    if xp is np:
        return ndtr(x)
    if hasattr(xp, "ndtr"):
        return xp.ndtr(x)
    from cupyx.scipy.special import ndtr as cndtr

    return cndtr(x)


class CoarseGrid:
    """Coarse detectors: n_t transaxial crystals x n_ax fractional rows; index = ia * n_t + it."""

    def __init__(self, xp, g, n_t=68, n_ax=9):
        nc, nr = g["crystals_per_row"], g["crystal_rows"]
        if nc % n_t:
            raise ValueError("n_t must divide crystals per row")
        self.xp, self.g, self.n_t, self.n_ax, self.nc, self.nr = xp, g, n_t, n_ax, nc, nr
        self.step = nc // n_t
        self.c0 = self.step // 2
        crystals = np.arange(n_t) * self.step + self.c0
        rows_f = np.linspace(0, nr - 1, n_ax)
        z = np.interp(rows_f, np.arange(nr), axial_centres(g))
        xy = detector_endpoints(np, crystals.astype("i8"), g)[:, :2]
        nrm = face_normals(np, crystals.astype("i8"), g)
        pos = np.zeros((n_ax, n_t, 3), "f4")
        pos[:, :, :2] = xy[None]
        pos[:, :, 2] = z[:, None]
        self.pos = xp.asarray(pos.reshape(-1, 3))
        self.normal = xp.asarray(np.broadcast_to(nrm[None], (n_ax, n_t, 3)).reshape(-1, 3).copy())
        self.nd = n_t * n_ax

    def coords(self, crystal, row):
        """Fractional coarse coordinates (transaxial, axial) of crystal ids/rows (arrays, xp)."""
        xp = self.xp
        t = (crystal.astype("f4") - self.c0) / self.step
        a = row.astype("f4") * (self.n_ax - 1) / (self.nr - 1)
        return t, a

    def corners(self, t, a):
        """4 (index, weight) corners for bilinear interpolation; transaxial periodic."""
        xp = self.xp
        t0 = xp.floor(t)
        ft = t - t0
        t0 = t0.astype("i8") % self.n_t
        t1 = (t0 + 1) % self.n_t
        a0 = xp.clip(xp.floor(a), 0, self.n_ax - 2)
        fa = a - a0
        a0 = a0.astype("i8")
        a1 = a0 + 1
        idx = [a0 * self.n_t + t0, a0 * self.n_t + t1, a1 * self.n_t + t0, a1 * self.n_t + t1]
        w = [(1 - fa) * (1 - ft), (1 - fa) * ft, fa * (1 - ft), fa * ft]
        return idx, w


def stratified_points(vol, mask, cell_mm, origin, vox, seed):
    """One random masked voxel per cell. Returns centres (n,3), voxel indices (n,3), masked voxel counts (n,)."""
    rng = np.random.default_rng(seed)
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return np.zeros((0, 3), "f4"), np.zeros((0, 3), "i8"), np.zeros(0)
    cells = np.maximum(1, np.round(cell_mm / np.asarray(vox)).astype(int))
    cid = idx // cells
    key = np.ravel_multi_index(cid.T, cid.max(0) + 1)
    order = np.lexsort((rng.random(len(key)), key))
    key_sorted = key[order]
    first = np.r_[True, key_sorted[1:] != key_sorted[:-1]]
    counts = np.diff(np.r_[np.flatnonzero(first), len(key_sorted)])
    chosen = idx[order[first]]
    centres = (np.asarray(origin) + chosen * np.asarray(vox)).astype("f4")
    return centres, chosen, counts.astype("f8")


def ray_integrals(xp, fwd, P, D, img, chunks=0, batch_rays=2_000_000):
    """Line integrals of img from each point P (n,3) to each detector D (m,3); (n,m) or (n,m,chunks)."""
    n, m = len(P), len(D)
    k = max(chunks, 1)
    out = xp.zeros((n, m, k), "f4")
    per = max(1, batch_rays // (m * k))
    frac = xp.arange(k + 1, dtype="f4") / k
    for s in range(0, n, per):
        p = P[s : s + per]
        d = D[None] - p[:, None]  # (b,m,3)
        a = p[:, None, None] + frac[None, None, :-1, None] * d[:, :, None]
        b = p[:, None, None] + frac[None, None, 1:, None] * d[:, :, None]
        y = fwd(a.reshape(-1, 3), b.reshape(-1, 3), img)
        out[s : s + len(p)] = y.reshape(len(p), m, k)
    return out if chunks else out[..., 0]


class TOFBins:
    def __init__(self, n_bins, bin_mm, sigma_mm, fine_mm=5.0, half_range_mm=800.0):
        self.n_bins, self.bin_mm, self.sigma_mm, self.fine_mm = n_bins, bin_mm, sigma_mm, fine_mm
        self.centres = (np.arange(n_bins) - (n_bins - 1) / 2) * bin_mm
        self.nf = int(2 * half_range_mm / fine_mm) + 1
        self.fine = (np.arange(self.nf) - (self.nf - 1) / 2) * fine_mm
        lo, hi = self.centres - bin_mm / 2, self.centres + bin_mm / 2
        # K[f, j]: fraction of a delta at fine position f falling in bin j after Gaussian blur.
        self.K = (
            ndtr((hi[None] - self.fine[:, None]) / sigma_mm)
            - ndtr((lo[None] - self.fine[:, None]) / sigma_mm)
        ).astype("f4")


def sss_coarse(
    xp, fwd, grid, activity, mu, origin, vox, P, tof, pairs=None, sign=1.0, log=print, with_tof=True
):
    """Coarse TOF-SSS table. Returns dict(tof (npair, nbins) normalized-LOR scatter, nontof_window,
    nontof_all, pairs (A,B), audit). `pairs` restricts the coarse pairs (default: all A<B)."""
    t0 = time.time()
    vox_np = np.asarray([float(v) for v in vox])
    org_np = np.asarray([float(v) for v in origin])
    mu_np = _host(mu)
    pts, vidx, counts = stratified_points(
        mu_np, mu_np > P["mu_threshold_per_mm"], P["scatter_cell_mm"], org_np, vox_np, P["seed"]
    )
    musel = mu_np[tuple(vidx.T)]
    wS = xp.asarray(musel * counts * np.prod(vox_np), dtype="f4")
    S = xp.asarray(pts)
    D = grid.pos
    if pairs is None:
        A, B = np.triu_indices(grid.nd, 1)
        pairs = (xp.asarray(A), xp.asarray(B))
    pa, pb = pairs
    used = xp.unique(xp.concatenate([pa, pb]))
    remap = xp.full(grid.nd, -1, dtype="i8")
    remap[used] = xp.arange(len(used))
    Du = D[used]
    log(f"SSS: {len(pts)} scatter points, {len(used)} coarse detectors, {len(pa)} coarse pairs")
    T = ray_integrals(xp, fwd, S, Du, mu)  # (ns, nu)
    M = P["segment_chunks"] if with_tof else 1
    act = ray_integrals(xp, fwd, S, Du, activity, chunks=M)  # (ns, nu, M)
    vec = Du[None] - S[:, None]
    R = xp.linalg.norm(vec, axis=2)
    cosI = xp.maximum(xp.sum(vec / R[..., None] * grid.normal[used][None], axis=2), 0)
    t1 = time.time()
    ia, ib = remap[pa], remap[pb]
    npair = len(pa)
    nf = tof.nf
    hist = xp.zeros(npair * nf if with_tof else 1, "f4")
    ntot = xp.zeros(npair, "f8")
    elo, ehi = P["energy_window_keV"]
    esig = P["energy_resolution_fwhm"] * 511 / 2.354820045
    eps511 = float(ndtr((ehi - 511) / esig) - ndtr((elo - 511) / esig))
    knorm = 1.0 / ((8 * math.pi / 3) * float(total_kn(511.0)))
    kn511 = float(total_kn(511.0))
    cfrac = (xp.arange(M, dtype="f4") + 0.5) / M
    base = (xp.arange(npair, dtype="i8") * nf)[:, None]
    for s in range(len(pts)):
        va = D[pa] - S[s]
        vb = D[pb] - S[s]
        ra, rb = R[s, ia], R[s, ib]
        cosang = xp.clip(-xp.sum(va * vb, axis=1) / (ra * rb), -1, 1)
        ratio = 1 / (2 - cosang)
        E = 511 * ratio
        accept = _ndtr(xp, (ehi - E) / esig) - _ndtr(xp, (elo - E) / esig)
        kn = 0.5 * ratio**2 * (ratio + 1 / ratio - (1 - cosang**2)) * knorm
        rmu = _total_kn_xp(xp, E) / kn511
        geom = wS[s] * kn * accept * eps511 * cosI[s, ia] * cosI[s, ib] / (ra**2 * rb**2)
        ta, tb = T[s, ia], T[s, ib]
        w1 = geom * xp.exp(-(ta + rmu * tb))  # emission on S->A
        w2 = geom * xp.exp(-(rmu * ta + tb))  # emission on S->B
        v1 = w1[:, None] * act[s, ia]
        v2 = w2[:, None] * act[s, ib]  # (npair, M)
        tau0 = (ra - rb)[:, None] / 2
        tau1 = sign * (tau0 - cfrac[None] * ra[:, None])
        tau2 = sign * (tau0 + cfrac[None] * rb[:, None])
        for v, tau in (((v1, tau1), (v2, tau2)) if with_tof else ()):
            x = tau / tof.fine_mm + (nf - 1) / 2
            x0 = xp.clip(xp.floor(x), 0, nf - 2)
            f = xp.clip(x - x0, 0, 1)
            x0 = x0.astype("i8")
            idx = xp.concatenate([(base + x0).ravel(), (base + x0 + 1).ravel()])
            wt = xp.concatenate([(v * (1 - f)).ravel(), (v * f).ravel()])
            if xp is np:
                hist += np.bincount(idx, weights=wt, minlength=npair * nf).astype("f4")
            elif hasattr(xp, "scatter_add"):
                xp.scatter_add(hist, idx, wt.astype("f4"))
            else:
                import cupyx

                cupyx.scatter_add(hist, idx, wt.astype("f4"))
        ntot += v1.sum(1) + v2.sum(1)
    tofv = (
        hist.reshape(npair, nf) @ xp.asarray(tof.K)
        if with_tof
        else xp.zeros((npair, tof.n_bins), "f4")
    )
    # Geometric normalization to per-unit-LOR-measure (normalized data space).
    dAB = D[pb] - D[pa]
    LAB = xp.linalg.norm(dAB, axis=1)
    u = dAB / LAB[:, None]
    cA = xp.maximum(xp.abs(xp.sum(u * grid.normal[pa], 1)), P["min_cos"])
    cB = xp.maximum(xp.abs(xp.sum(u * grid.normal[pb], 1)), P["min_cos"])
    gnorm = (LAB**2 / (cA * cB)).astype("f4")
    tofv *= gnorm[:, None]
    nontof_all = ntot.astype("f4") * gnorm
    win = tofv.sum(1)
    if not with_tof:
        win = nontof_all
    audit = dict(
        scatter_points=len(pts),
        coarse_detectors_used=int(len(used)),
        coarse_pairs=int(npair),
        energy_window_keV=[elo, ehi],
        energy_resolution_fwhm=P["energy_resolution_fwhm"],
        eps511=eps511,
        fraction_outside_tof_window=(
            float(1 - win.sum() / max(float(nontof_all.sum()), 1e-30)) if with_tof else None
        ),
        with_tof=with_tof,
        ray_seconds=t1 - t0,
        assembly_seconds=time.time() - t1,
        tof_sign=sign,
    )
    log("SSS audit " + str(audit))
    return dict(tof=tofv, nontof_window=win, nontof_all=nontof_all, pairs=(pa, pb), audit=audit)


def full_table(xp, grid, res):
    """(nd, nd, nbins) ordered table; T[B,A] = T[A,B] with tau reversed."""
    pa, pb = res["pairs"]
    nb = res["tof"].shape[1]
    T = xp.zeros((grid.nd, grid.nd, nb), "f4")
    T[pa, pb] = res["tof"]
    T[pb, pa] = xp.flip(res["tof"], axis=1)
    return T


def interpolate(xp, grid, table, crystal_a, row_a, crystal_b, row_b, chunk=100000):
    """Scatter (n, nbins) for crystal pairs by 4D (2 x bilinear) interpolation of the coarse table."""
    n = len(crystal_a)
    out = xp.zeros((n, table.shape[2]), "f4")
    for q in range(0, n, chunk):
        sl = slice(q, min(q + chunk, n))
        ia, wa = grid.corners(*grid.coords(crystal_a[sl], row_a[sl]))
        ib, wb = grid.corners(*grid.coords(crystal_b[sl], row_b[sl]))
        acc = xp.zeros((sl.stop - sl.start, table.shape[2]), "f4")
        for i, w1 in zip(ia, wa):
            for j, w2 in zip(ib, wb):
                acc += (w1 * w2)[:, None] * table[i, j]
        out[sl] = acc
    return out


def singles_coarse(xp, fwd, grid, activity, mu, origin, vox, P):
    """Single-photon flux on coarse detectors from activity (attenuated, incidence, 1/R^2)."""
    vox_np = np.asarray([float(v) for v in vox])
    org_np = np.asarray([float(v) for v in origin])
    act_np = _host(activity)
    pts, vidx, counts = stratified_points(
        act_np, act_np > 0, P["singles_cell_mm"], org_np, vox_np, P["seed"] + 1
    )
    w = xp.asarray(act_np[tuple(vidx.T)] * counts * np.prod(vox_np), dtype="f4")
    S = xp.asarray(pts)
    T = ray_integrals(xp, fwd, S, grid.pos, mu)
    vec = grid.pos[None] - S[:, None]
    R = xp.linalg.norm(vec, axis=2)
    cosI = xp.maximum(xp.sum(vec / R[..., None] * grid.normal[None], axis=2), 0)
    return (w[:, None] * xp.exp(-T) * cosI / R**2).sum(0)


def singles_per_crystal(xp, grid, s_coarse, crystal, row):
    idx, w = grid.corners(*grid.coords(crystal, row))
    return sum(wi * s_coarse[i] for i, wi in zip(idx, w))


def tof_sign_probe(xp, fwd_tof, origin, vox, shape, width, nbins):
    """+1 if the projector's TOF axis is (d_A - d_B)/2 towards B (our convention), else -1."""
    img = xp.zeros(shape, "f4")
    c = [s // 2 for s in shape]
    off = 20
    img[c[0] + off, c[1], c[2]] = 1
    x0 = float(origin[0]) + (c[0] + off) * float(vox[0])
    yc = float(origin[1]) + c[1] * float(vox[1])
    zc = float(origin[2]) + c[2] * float(vox[2])
    a = xp.asarray([[-400.0, yc, zc]], "f4")
    b = xp.asarray([[400.0, yc, zc]], "f4")
    p = fwd_tof(a, b, img)[0]
    k = int(xp.argmax(p))
    expected = (nbins - 1) / 2 + x0 / width
    return 1.0 if abs(k - expected) <= abs(k - ((nbins - 1) / 2 - x0 / width)) else -1.0
