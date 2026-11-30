"""Unregularised OSEM with the same system model and image-space PSF as BSREM."""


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
