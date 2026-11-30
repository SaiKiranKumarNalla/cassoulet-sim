"""Validated reconstruction settings (CASSOULET beta scale; not vendor-equivalent)."""

RECON = {
    "dmi_5r": dict(psf_fwhm_mm=(3.6125, 3.6125, 3.825), subsets=10, step0=0.8),
    "omni_legend_32": dict(psf_fwhm_mm=(3.73, 3.89, 3.61), subsets=10, step0=0.4),
}
BETA = {"dmi_5r": 40.0, "omni_legend_32": 17.5}


def recon(scanner):
    """Keyword arguments for cassoulet_pet.BSREM validated on ``scanner``."""
    return dict(RECON[scanner])


def beta(scanner):
    return BETA[scanner]

# Vendor clinical reconstruction of the Siemens Biograph Vision Quadra (Prenosil et al. J Nucl Med 2022):
# PSF-TOF OSEM, 4 iterations x 5 subsets, MRD 85, 440 x 440 x 645 at 1.65 mm, 2 mm Gaussian post-filter.
# Use with cp.OSEM to compare against Quadra images; no BSREM beta has been validated for this scanner.
VENDOR_OSEM = {
    "quadra": dict(iterations=4, subsets=5, max_ring_difference=85, matrix=(440, 440, 645),
                   voxel_mm=(1.65, 1.65, 1.65), postfilter_fwhm_mm=2.0),
}


def vendor_osem(scanner):
    return dict(VENDOR_OSEM[scanner])
