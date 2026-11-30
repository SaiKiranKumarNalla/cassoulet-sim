"""511 keV attenuation maps."""

import numpy as np

MU_WATER_511 = 0.0096  # 1/mm


def ct_to_mu511(hu):
    """Piecewise-linear CT (HU) -> 511 keV linear attenuation (1/mm).

    air..-100 HU: 0 -> 0.0086; -100..0: 0.0086 -> 0.0096; 0..90: 0.0096 -> 0.0100; > 90 HU (bone): +5.9e-6 per HU.
    """
    ct = np.asarray(hu, dtype="f8")
    mu = np.zeros_like(ct)
    m = (ct > -1000) & (ct <= -100)
    mu[m] = 0.0086 * (ct[m] + 1000) / 900
    m = (ct > -100) & (ct <= 0)
    mu[m] = 0.0086 + 0.0010 * (ct[m] + 100) / 100
    m = (ct > 0) & (ct <= 90)
    mu[m] = 0.0096 + 0.0004 * ct[m] / 90
    m = ct > 90
    mu[m] = 0.0100 + 5.9e-6 * (ct[m] - 90)
    return np.maximum(mu, 0).astype("f4")


def uniform_mu(mask, mu=MU_WATER_511):
    """Attenuation map with a single material inside ``mask``."""
    return (np.asarray(mask, dtype=bool) * mu).astype("f4")
