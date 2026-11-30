"""PET system model on a sampled set of crystal pairs: data model with DOI/parallax and a reconstruction projector.

Data generation uses K x K depth-of-interaction sub-LORs per crystal pair (parallax), attenuation along each
sub-LOR and TOF binning referred to the nominal LOR. Reconstruction uses one LOR per pair at the mean
interaction depth with the per-pair DOI efficiency as a known normalisation, so the reconstruction is
deliberately not given the exact data model.

All projections use the Joseph projectors of parallelproj (CPU or CUDA).
"""

from ..physics.geometry import detector_endpoints
from ..physics.normalization import pair_efficiency
from ..physics.detector import acquisition_blur, doi_sub_lors, effective_endpoints, face_normals


class PETSystem:
    """Scanner + image grid + sampled LORs.

    Parameters
    ----------
    backend : Backend from ``get_backend``
    scanner : Scanner from ``load_scanner``
    ids_a, ids_b : crystal indices of the sampled pairs (NumPy or backend arrays)
    origin_mm, voxel_mm : image grid (centre of the first voxel, voxel size), x/y/z order
    shape : image shape (nx, ny, nz)
    chunk : LORs processed per batch (memory vs. speed)
    """

    def __init__(self, backend, scanner, ids_a, ids_b, origin_mm, voxel_mm, shape, chunk=50000):
        xp = backend.xp
        self.bk, self.xp, self.pp, self.scanner = backend, xp, backend.pp, scanner
        self.g, self.P = scanner.geometry, scanner.physics
        self.origin = xp.asarray(origin_mm, dtype="f4")
        self.vox = xp.asarray(voxel_mm, dtype="f4")
        self.voxel_mm = [float(v) for v in voxel_mm]
        self.shape = tuple(int(s) for s in shape)
        self.chunk = int(chunk)
        self.tof = scanner.tof
        ids_a, ids_b = xp.asarray(ids_a), xp.asarray(ids_b)
        self.ids_a, self.ids_b = ids_a, ids_b
        self.n_lors = int(len(ids_a))
        if self.tof:
            T = self.P["tof"]
            self.nb = int(T["num_bins"])
            self.width = T["bin_mm"]
            self.sig = xp.asarray([T["fwhm_ps"] * 0.299792458 / 2 / 2.354820045], dtype="f4")
        else:
            self.nb, self.width, self.sig = 1, None, None
        self.offset = xp.zeros(1, dtype="f4")

        self.response = pair_efficiency(
            xp,
            detector_endpoints(xp, ids_a, self.g),
            detector_endpoints(xp, ids_b, self.g),
            scanner.detector_response,
        )
        nc = self.g["crystals_per_row"]
        self.fa = detector_endpoints(xp, ids_a, self.g)
        self.fb = detector_endpoints(xp, ids_b, self.g)
        self.na = face_normals(xp, ids_a % nc, self.g)
        self.nb_ = face_normals(xp, ids_b % nc, self.g)
        self.a = effective_endpoints(xp, self.fa, self.na, self.P)
        self.b = effective_endpoints(xp, self.fb, self.nb_, self.P)
        eff = xp.empty(self.n_lors, dtype="f4")
        for q in range(0, self.n_lors, self.chunk):
            sl = slice(q, min(q + self.chunk, self.n_lors))
            eff[sl] = doi_sub_lors(xp, self.fa[sl], self.fb[sl], self.na[sl], self.nb_[sl], self.P)[
                2
            ].sum(0)
        self.doi_efficiency = eff
        self.efficiency = (self.response * eff).astype("f4")

    # ---- slices ------------------------------------------------------------------------------------
    def chunks(self, lo=0, hi=None):
        hi = self.n_lors if hi is None else hi
        for q in range(lo, hi, self.chunk):
            yield slice(q, min(q + self.chunk, hi))

    # ---- acquisition physics -----------------------------------------------------------------------
    def acquisition_blur(self, x):
        """Positron range (F-18 in water) + non-collinearity + residual detector blur, applied to activity."""
        # Voxel sizes as stored on the device (float32), as in the validated reference implementation.
        return acquisition_blur(self.xp, self.bk.ndimage, x, [float(v) for v in self.vox], self.P)

    def forward_data(self, x, mu, sl):
        """Expected trues on LOR slice ``sl`` (n, n_tof_bins): sum over DOI sub-LORs, attenuated and weighted.

        The detector response (normalisation) is NOT applied here.
        """
        xp, pp = self.xp, self.pp
        xa, xb, w = doi_sub_lors(xp, self.fa[sl], self.fb[sl], self.na[sl], self.nb_[sl], self.P)
        n = xa.shape[1]
        mid_nom = (self.a[sl] + self.b[sl]) / 2
        out = xp.zeros((n, self.nb) if self.tof else (n,), dtype="f4")
        for s in range(xa.shape[0]):
            att = xp.exp(-pp.joseph3d_fwd(xa[s], xb[s], mu, self.origin, self.vox))
            if self.tof:
                u = xb[s] - xa[s]
                u /= xp.linalg.norm(u, axis=1, keepdims=True)
                off = xp.sum((mid_nom - (xa[s] + xb[s]) / 2) * u, axis=1).astype("f4")
                p = pp.joseph3d_fwd_tof_sino(
                    xa[s], xb[s], x, self.origin, self.vox, self.width, self.sig, off, 4.0, self.nb
                )
                out += p * (att * w[s])[:, None]
            else:
                out += pp.joseph3d_fwd(xa[s], xb[s], x, self.origin, self.vox) * att * w[s]
        return out if self.tof else out[:, None]

    # ---- reconstruction projector (effective-depth LORs) -------------------------------------------
    def fwd(self, x, sl, tof=None):
        """Joseph forward projection on the reconstruction LORs, shape (n, n_tof_bins).

        On a TOF system, ``tof=False`` returns the non-TOF projection with shape (n,).
        """
        if self.tof and tof is not False:
            return self.pp.joseph3d_fwd_tof_sino(
                self.a[sl],
                self.b[sl],
                x,
                self.origin,
                self.vox,
                self.width,
                self.sig,
                self.offset,
                4.0,
                self.nb,
            )
        y = self.pp.joseph3d_fwd(self.a[sl], self.b[sl], x, self.origin, self.vox)
        return y if self.tof else y[:, None]

    def back(self, z, sl):
        """Adjoint of ``fwd`` (z has shape (n, n_tof_bins))."""
        if self.tof:
            return self.pp.joseph3d_back_tof_sino(
                self.a[sl],
                self.b[sl],
                self.shape,
                self.origin,
                self.vox,
                z,
                self.width,
                self.sig,
                self.offset,
                4.0,
                self.nb,
            )
        return self.pp.joseph3d_back(
            self.a[sl], self.b[sl], self.shape, self.origin, self.vox, z[:, 0]
        )

    def line_integrals(self, img, sl):
        """Non-TOF line integrals on the reconstruction LORs, shape (n,)."""
        return self.pp.joseph3d_fwd(self.a[sl], self.b[sl], img, self.origin, self.vox)

    def adjoint_check(self, n=20000, seed=1301):
        """Relative adjoint error of fwd/back on the first ``n`` LORs (should be < 1e-4)."""
        xp = self.xp
        sl = slice(0, min(n, self.n_lors))
        x = xp.ones(self.shape, "f4")
        q = xp.random.RandomState(seed).uniform(0.1, 1.0, size=(sl.stop, self.nb)).astype("f4")
        lhs = float(xp.sum(self.fwd(x, sl) * q, dtype="f8"))
        rhs = float(xp.sum(x * self.back(q, sl), dtype="f8"))
        return abs(lhs - rhs) / max(abs(lhs), abs(rhs))
