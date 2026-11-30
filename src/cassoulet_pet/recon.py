"""Penalised reconstruction: BSREM with a relative difference prior (RDP) and image-space resolution model.

Update (per subset s):  x <- x + step_k * (x / S) * (N_s * (B_s(y / (F_s x + r)) - S_s) - beta * grad R_q(x))
with step_k = step0 / (1 + 0.02 k)^0.7, OSEM-like warm-up passes (beta = 0), positivity floor 1e-6 and a
sensitivity support mask. The prior is the 26-neighbour RDP (gamma, eps) with an optional axial pair weight
q proportional to the slice-mean sensitivity, normalised to a voxel-weighted mean of 1 inside ``beta_mask``.

No parameter set is calibrated to any vendor reconstruction: beta, the reconstruction PSF and the step are
user inputs.
"""
from .prior import axial_weights, penalty_gradient


def bsrem(system, scan, beta, psf_fwhm_mm, subsets=10, warmup_passes=5, passes=35, step0=0.8,
          axial_prior=True, beta_mask=None, gamma=2.0, eps=1e-5, callback=None):
    """Reconstruct ``scan`` (ScanData) on ``system``. Returns (image, info).

    beta : penalty strength applied to the RDP gradient (no rescaling is applied)
    psf_fwhm_mm : reconstruction PSF FWHM (x, y, z) in mm (Gaussian, image space)
    beta_mask : boolean image; voxels where the axial weight is normalised (default: sensitivity support)
    callback(phase, pass_number, x) : optional, receives the live iterate
    """
    xp, nd = system.xp, system.bk.ndimage
    shape, vv, N, NS, NB = system.shape, system.voxel_mm, system.n_lors, subsets, system.nb
    y, bg, weights = scan.counts, scan.background, scan.weights
    sigma = [f / 2.354820045 / v for f, v in zip(psf_fwhm_mm, vv)]
    H = lambda x: nd.gaussian_filter(x, sigma, mode="constant", truncate=4)

    def subset(k):
        return k * N // NS, (k + 1) * N // NS

    bases = []
    for k in range(NS):
        lo, hi = subset(k)
        v = xp.zeros(shape, "f4")
        for sl in system.chunks(lo, hi):
            v += system.back(xp.broadcast_to(weights[sl, None], (sl.stop - sl.start, NB)).copy(), sl)
        bases.append(xp.maximum(H(v), 0))
    S = sum(bases)
    support = S > S.max() * 1e-5
    safe = xp.maximum(S, 1e-8)

    if axial_prior:
        q_central = axial_weights(xp, S)
        mask = support if beta_mask is None else xp.asarray(beta_mask, dtype=bool)
        n_mask = mask.sum(axis=(0, 1)).astype("f8")
        q_factor = float(n_mask.sum() / (q_central.astype("f8") * n_mask).sum())
        q = (q_central * q_factor).astype(S.dtype)
    else:
        q, q_factor = None, None

    def advance(x, b, step):
        for k in range(NS):
            hx = H(x)
            bp = xp.zeros(shape, "f4")
            lo, hi = subset(k)
            for sl in system.chunks(lo, hi):
                pred = xp.maximum(system.fwd(hx, sl) * weights[sl, None] + bg[sl], 1e-8)
                bp += system.back(y[sl] / pred * weights[sl, None], sl)
            bp = H(bp)
            pre = x / safe
            g = penalty_gradient(xp, x, vv, q, gamma=gamma, eps=eps)[1] if b > 0 else 0
            x += step * pre * (NS * (bp - bases[k]) - b * g)
            if not bool(xp.all(xp.isfinite(x))):
                raise FloatingPointError("non-finite iterate")
            xp.maximum(x, 1e-6, out=x)
            x[~support] = 0
        return x

    x = xp.where(support, 1.0, 0.0).astype("f4")
    for k in range(warmup_passes):
        x = advance(x, 0.0, step0 / (1.0 + 0.02 * k) ** 0.7)
        if callback:
            callback("warmup", k + 1, x)
    for it in range(1, passes + 1):
        x = advance(x, float(beta), step0 / (1.0 + 0.02 * (it - 1)) ** 0.7)
        if callback:
            callback("penalized", it, x)
    info = dict(beta=float(beta), psf_fwhm_mm=list(psf_fwhm_mm), subsets=NS, warmup_passes=warmup_passes,
                passes=passes, step0=step0, axial_prior=axial_prior, axial_q_factor=q_factor,
                mean_sensitivity=float(S[support].mean()))
    return x, info


def osem(system, scan, psf_fwhm_mm, subsets=10, iterations=3):
    """Plain OSEM with the same image-space PSF; a quick unpenalised baseline."""
    xp, nd = system.xp, system.bk.ndimage
    shape, vv, N, NB = system.shape, system.voxel_mm, system.n_lors, system.nb
    sigma = [f / 2.354820045 / v for f, v in zip(psf_fwhm_mm, vv)]
    H = lambda x: nd.gaussian_filter(x, sigma, mode="constant", truncate=4)
    y, bg, w = scan.counts, scan.background, scan.weights
    sens = []
    for k in range(subsets):
        v = xp.zeros(shape, "f4")
        for sl in system.chunks(k * N // subsets, (k + 1) * N // subsets):
            v += system.back(xp.broadcast_to(w[sl, None], (sl.stop - sl.start, NB)).copy(), sl)
        sens.append(xp.maximum(H(v), 1e-8))
    x = xp.ones(shape, "f4")
    for _ in range(iterations):
        for k in range(subsets):
            hx = H(x)
            bp = xp.zeros(shape, "f4")
            for sl in system.chunks(k * N // subsets, (k + 1) * N // subsets):
                pred = xp.maximum(system.fwd(hx, sl) * w[sl, None] + bg[sl], 1e-8)
                bp += system.back(y[sl] / pred * w[sl, None], sl)
            x *= H(bp) / sens[k]
    return x
