"""Quadra model check: NEMA NU 2-2018 spatial resolution at the six positions of Prenosil et al. 2022 (Table 2).

A point source (0.25 mm) is simulated noise-free with the full acquisition model (positron range, non-collinearity,
residual detector blur, 3 x 3 depth-of-interaction quadrature, TOF). It is reconstructed with OSEM WITHOUT a
resolution model, so the iterate converges to the point convolved with the unmodelled physical blur, the analogue
of the analytic (DIFT) reconstruction used for NEMA. Lines are sampled through the source (crystal A uniform,
crystal B on the opposite side of a line through a point within 25 mm of the source), MRD <= 85.

FWHM/FWTM: 1D profile through the peak voxel along x (radial), y (tangential) and z (axial), parabolic peak fit
over 3 points, linear interpolation at 50 % and 10 % (NEMA NU 2-2018 section 3).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import cassoulet_pet as cp
from cassoulet_pet.physics.geometry import axial_centres, detector_endpoints
from cassoulet_pet.simulation.scan import ScanData, expected_trues

PUBLISHED = {  # Prenosil 2022 Table 2, MRD 85: (axial position from centre mm, radial mm) -> FWHM r, t, a; FWTM r, t, a
    (0, 10): ((3.35, 3.31, 3.77), (6.47, 6.33, 7.62)),
    (0, 100): ((4.38, 3.53, 3.90), (8.19, 6.81, 7.80)),
    (0, 200): ((5.84, 3.33, 4.27), (10.82, 6.24, 9.06)),
    (397, 10): ((3.19, 3.58, 3.78), (6.49, 7.15, 7.63)),
    (397, 100): ((4.38, 3.47, 3.84), (8.22, 6.88, 7.74)),
    (397, 200): ((5.82, 3.12, 4.21), (10.71, 6.25, 8.87)),
}
TWIN = {  # Pommranz 2025 Table 2 (GATE + vendor reconstruction), FWHM r, t, a
    (0, 10): (2.6, 3.1, 2.7), (0, 100): (4.3, 3.1, 3.7), (0, 200): (6.0, 2.8, 3.8),
    (397, 10): (2.6, 3.1, 3.4), (397, 100): (4.4, 3.1, 3.9), (397, 200): (6.1, 2.9, 3.9),
}


def lors_through(sc, point, n, rng, spread=25.0, mrd=85):
    g = sc.geometry
    nc, nr = g["crystals_per_row"], g["crystal_rows"]
    z = np.asarray(axial_centres(g))
    ring = detector_endpoints(np, np.arange(nc), g)
    phi = np.arctan2(ring[:, 1], ring[:, 0])
    order = np.argsort(phi)
    a_ids, b_ids = [], []
    need = n
    while need > 0:
        m = 2 * need
        ca, ra = rng.integers(0, nc, m), rng.integers(0, nr, m)
        A = np.stack([ring[ca, 0], ring[ca, 1], z[ra]], 1)
        P = point + rng.uniform(-spread, spread, (m, 3))
        d = P - A
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        # far intersection with the cylinder of radius R (transaxial)
        R = g["transaxial"]["face_apothem_mm"]
        a2 = d[:, 0] ** 2 + d[:, 1] ** 2
        b2 = 2 * (A[:, 0] * d[:, 0] + A[:, 1] * d[:, 1])
        c2 = A[:, 0] ** 2 + A[:, 1] ** 2 - R**2
        t = (-b2 + np.sqrt(np.maximum(b2**2 - 4 * a2 * c2, 0))) / (2 * a2)
        B = A + t[:, None] * d
        pb = np.arctan2(B[:, 1], B[:, 0])
        k = np.searchsorted(phi[order], pb) % nc
        cb = order[k]
        j = np.searchsorted(z, B[:, 2]).clip(1, nr - 1)
        rb = np.where(np.abs(z[j - 1] - B[:, 2]) <= np.abs(z[j] - B[:, 2]), j - 1, j)
        ok = (np.abs(B[:, 2]) <= z.max()) & (np.abs(ra - rb) <= mrd) & (ca != cb)
        a_ids.append((ra * nc + ca)[ok]); b_ids.append((rb * nc + cb)[ok])
        need -= int(ok.sum())
    return np.concatenate(a_ids)[:n].astype(np.int64), np.concatenate(b_ids)[:n].astype(np.int64)


def widths(profile, voxel):
    i = int(np.argmax(profile))
    if 0 < i < len(profile) - 1:
        y0, y1, y2 = profile[i - 1 : i + 2]
        den = y0 - 2 * y1 + y2
        peak = y1 - (y0 - y2) ** 2 / (8 * den) if den < 0 else y1
    else:
        peak = profile[i]

    def at(frac):
        lvl = frac * peak
        l = i
        while l > 0 and profile[l] > lvl:
            l -= 1
        r = i
        while r < len(profile) - 1 and profile[r] > lvl:
            r += 1
        xl = l + (lvl - profile[l]) / (profile[l + 1] - profile[l])
        xr = r - 1 + (profile[r - 1] - lvl) / (profile[r - 1] - profile[r])
        return (xr - xl) * voxel

    return at(0.5), at(0.1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-lors", type=int, default=2_000_000)
    ap.add_argument("--voxel", type=float, default=1.0)
    ap.add_argument("--size", type=int, default=48)
    ap.add_argument("--iterations", default="5,10,20")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="quadra_nema_resolution")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sc = cp.load_scanner("quadra")
    its = [int(v) for v in a.iterations.split(",")]
    rng = np.random.default_rng(20261130)
    rows = []
    for (zpos, rpos) in PUBLISHED:
        t0 = time.time()
        point = np.array([float(rpos), 0.0, float(zpos)])
        v = a.voxel
        grid = cp.ImageGrid((a.size,) * 3, (v,) * 3, tuple(point - (a.size - 1) / 2 * v))
        ia, ib = lors_through(sc, point, a.n_lors, rng)
        from cassoulet_pet.projection import PETSystem

        system = PETSystem(cp.get_backend(a.device), sc, ia, ib, grid.origin_mm, grid.voxel_mm, grid.shape)
        xp = system.xp
        act = np.zeros(grid.shape, "f4"); c = a.size // 2
        act[c, c, c] = 1.0  # 0.25 mm source is far below the 1 mm voxel; one voxel represents it
        mu = xp.zeros(grid.shape, "f4")
        y = expected_trues(system, xp.asarray(act), mu)
        w = system.efficiency.astype("f4")
        y *= 1e6 / float(xp.sum(y, dtype="f8"))
        scan = ScanData(y, xp.full(y.shape, 1e-9, "f4"), w * 1e6 / 1.0, {})
        res = dict(axial_mm=zpos, radial_mm=rpos, seconds=None, iterations={})
        x = None
        done = 0
        for it in its:
            x = cp.osem(system, scan, psf_fwhm_mm=(1e-3, 1e-3, 1e-3), subsets=5, iterations=it)  # no resolution model
            img = system.bk.asnumpy(x)
            pk = np.unravel_index(np.argmax(img), img.shape)
            prof = [img[:, pk[1], pk[2]], img[pk[0], :, pk[2]], img[pk[0], pk[1], :]]
            fw = [widths(p, v) for p in prof]
            res["iterations"][it] = dict(FWHM=[round(f[0], 2) for f in fw], FWTM=[round(f[1], 2) for f in fw],
                                         peak_offset_vox=[int(p - c) for p in pk])
        res["seconds"] = round(time.time() - t0, 1)
        res["published_FWHM"], res["published_FWTM"] = PUBLISHED[(zpos, rpos)]
        res["twin_FWHM"] = TWIN[(zpos, rpos)]
        rows.append(res)
        print(json.dumps(res), flush=True)
        np.save(out / f"point_z{zpos}_r{rpos}.npy", img)
    (out / "resolution.json").write_text(json.dumps(rows, indent=1))
    print("ALLDONE")


if __name__ == "__main__":
    main()
