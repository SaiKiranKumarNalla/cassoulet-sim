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
