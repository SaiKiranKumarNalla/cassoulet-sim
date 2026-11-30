"""DMI physics add-on v2 (2026-10-14): DOI/parallax, positron range, non-collinearity.

NumPy/CuPy agnostic (pass xp). Opt-in: nothing here changes the active scanner
model or existing session workers.

Model summary
- DOI / parallax: each crystal is a line of K depth points along its module
  normal (0..crystal_depth). A crystal pair (i, j) is the weighted sum of K*K
  sub-LORs P_i(d_k) <-> P_j(d_m). Weight = probability that a photon travelling
  along that sub-LOR interacts at that depth after crossing scintillator in
  front of it: mu*exp(-mu*d/cos)/cos * dd (continuous-scintillator approximation,
  inter-crystal gaps ignored). Off-centre, oblique sub-LORs enter neighbouring
  crystals' faces, which is the parallax blur.
- Reconstruction uses one LOR per pair at the effective (mean) depth, and the
  per-pair efficiency sum(w) as a known normalization factor.
- Positron range: Levin & Hoffman 1999 bi-exponential 1D projected kernel
  (F-18 in water: C=0.516, k1=37.9 /cm, k2=3.10 /cm), applied separably.
- Non-collinearity: Gaussian, FWHM = 0.0022 * ring diameter (mm).
- Residual intrinsic blur (finite crystal width, inter-crystal scatter, block
  decoding): Gaussian, fitted so the total centre resolution matches the
  published 1 cm values (see mc_resolution_check.py / resolution_fit.json).
"""

import math

LN2 = math.log(2.0)


def face_normals(xp, crystal, g):
    """Outward unit normals (x, y, 0) of the crystal faces."""
    if g.get("transaxial_model") == "polygon_modules":
        t = g["transaxial"]
        per_module = t["blocks_per_module"] * t["crystals_per_block"]
        module = crystal // per_module
        phase = (module * per_module + (per_module - 1) / 2) * 2 * xp.pi / g["crystals_per_row"]
    else:
        phase = crystal * (2 * xp.pi / g["crystals_per_row"])
    return xp.stack([xp.cos(phase), xp.sin(phase), xp.zeros_like(phase)], axis=1).astype("f4")


def mean_depth_mm(mu, depth):
    """Mean interaction depth at normal incidence for an exponential truncated at `depth`."""
    e = math.exp(-mu * depth)
    return 1 / mu - depth * e / (1 - e)


def gauss_legendre(xp, K):
    import numpy as np

    x, w = np.polynomial.legendre.leggauss(K)
    return xp.asarray(x, dtype="f4"), xp.asarray(w, dtype="f4")


def doi_sub_lors(xp, a_face, b_face, na, nb, P, min_cos=0.05):
    """Sub-LOR endpoints and weights for crystal pairs.

    Depth [0, D] is split in K equal intervals; each sub-LOR end sits at the interval centre and
    its weight is the exact interaction probability inside that interval along the sub-LOR,
    exp(-mu d_lo / cos) - exp(-mu d_hi / cos). Per end the weights sum to 1 - exp(-mu D / cos),
    so the pair efficiency is in [0, 1] for every obliquity.
    a_face, b_face: (N,3) crystal face centres; na, nb: (N,3) outward normals.
    Returns xa, xb of shape (K*K, N, 3) and weights (K*K, N).
    """
    D = P["crystal_depth_mm"]
    mu = P["crystal_mu_per_mm"]
    K = P["doi_points"]
    edges = xp.linspace(0, D, K + 1).astype("f4")
    d = (edges[:-1] + edges[1:]) / 2
    pa = a_face[None] + d[:, None, None] * na[None]  # (K,N,3)
    pb = b_face[None] + d[:, None, None] * nb[None]
    xa = xp.repeat(pa, K, axis=0)  # index k*K+m -> pa[k]
    xb = xp.tile(pb, (K, 1, 1))  # -> pb[m]
    u = xb - xa
    u = u / xp.linalg.norm(u, axis=2, keepdims=True)
    ca = xp.maximum(xp.sum(-u * na[None], axis=2), min_cos)
    cb = xp.maximum(xp.sum(u * nb[None], axis=2), min_cos)
    ka = xp.repeat(xp.arange(K), K)[:, None]
    kb = xp.tile(xp.arange(K), K)[:, None]
    wa = xp.exp(-mu * edges[ka] / ca) - xp.exp(-mu * edges[ka + 1] / ca)
    wb = xp.exp(-mu * edges[kb] / cb) - xp.exp(-mu * edges[kb + 1] / cb)
    w = wa * wb
    # Renormalize to the exact pair efficiency on the nominal face-to-face LOR (sub-LOR angles differ, so
    # the K*K products do not telescope); keeps the parallax distribution, bounds efficiency by 1.
    u0 = b_face - a_face
    u0 = u0 / xp.linalg.norm(u0, axis=1, keepdims=True)
    c0a = xp.maximum(xp.sum(-u0 * na, axis=1), min_cos)
    c0b = xp.maximum(xp.sum(u0 * nb, axis=1), min_cos)
    eff = (1 - xp.exp(-mu * D / c0a)) * (1 - xp.exp(-mu * D / c0b))
    w = w * (eff / xp.maximum(w.sum(0), 1e-30))[None]
    return xa.astype("f4"), xb.astype("f4"), w.astype("f4")


def effective_endpoints(xp, face, normal, P):
    """Reconstruction endpoints at the mean normal-incidence interaction depth."""
    return (face + mean_depth_mm(P["crystal_mu_per_mm"], P["crystal_depth_mm"]) * normal).astype(
        "f4"
    )


def positron_kernel_1d(xp, voxel_mm, P, half_width_mm=6.0):
    """Levin & Hoffman projected 1D positron-range kernel sampled on a voxel grid."""
    C = P["positron_range"]["C"]
    k1 = P["positron_range"]["k1_per_mm"]
    k2 = P["positron_range"]["k2_per_mm"]
    n = max(1, int(math.ceil(half_width_mm / voxel_mm)))
    # Integrate the kernel over each voxel (sub-sampled) so narrow cores are not aliased.
    import numpy as np

    sub = np.linspace(-0.5, 0.5, 41)[:, None]
    x = (np.arange(-n, n + 1)[None] + sub) * voxel_mm
    k = (C * np.exp(-k1 * np.abs(x)) + (1 - C) * np.exp(-k2 * np.abs(x))).mean(axis=0)
    return xp.asarray(k / k.sum(), dtype="f4")


def acquisition_blur(xp, ndimage, x, voxel_mm, P):
    """Shift-invariant physics applied to the activity before projection.

    positron range (separable) -> non-collinearity + residual intrinsic Gaussian.
    `ndimage` is scipy.ndimage or cupyx.scipy.ndimage.
    """
    y = x
    if P["positron_range"]["enabled"]:
        for ax, v in enumerate(voxel_mm):
            y = ndimage.convolve1d(y, positron_kernel_1d(xp, v, P), axis=ax, mode="constant")
    fwhm = gaussian_fwhm_mm(P)
    sigma = [f / 2.354820045 / v for f, v in zip(fwhm, voxel_mm)]
    return ndimage.gaussian_filter(y, sigma, mode="constant", truncate=4)


def gaussian_fwhm_mm(P):
    """Combined Gaussian part: non-collinearity (transaxial and axial) + residual intrinsic."""
    nc = 0.0022 * P["ring_diameter_mm"] if P["non_collinearity"]["enabled"] else 0.0
    return [math.sqrt(nc**2 + r**2) for r in P["residual_intrinsic_fwhm_mm"]]
