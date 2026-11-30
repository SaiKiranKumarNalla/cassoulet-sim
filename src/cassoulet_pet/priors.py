"""Penalties for BSREM. Subclass :class:`Prior` to add your own.

A prior needs two methods:

``prepare(xp, sensitivity, support, beta_mask, voxel_mm) -> beta_eff``
    called once before the penalised passes; returns the strength applied to the gradient.
``gradient(x) -> array``
    gradient of the penalty R(x) (without beta) for the current image, same shape as x.

BSREM then updates x <- x + step * (x / S) * (data term - beta_eff * gradient(x)).
"""

from .recon.bsrem import BETA_SCALE
from .recon.prior import axial_weights, penalty_gradient


class Prior:
    beta = 0.0

    def prepare(self, xp, sensitivity, support, beta_mask, voxel_mm):
        raise NotImplementedError

    def gradient(self, x):
        raise NotImplementedError


def _scale(beta, scale, sensitivity, beta_mask):
    if scale == "cassoulet":
        return float(beta) * BETA_SCALE * float(sensitivity[beta_mask].mean())
    if scale == "effective":
        return float(beta)
    raise ValueError("beta_scale must be 'cassoulet' or 'effective'")


class RDP(Prior):
    """Relative difference prior, 26 neighbours, with the optional normalised axial pair weight.

    This is the validated penalty. ``RDP(40)`` on the DMI 5R reproduces the built-in BSREM exactly.
    """

    def __init__(self, beta, gamma=2.0, eps=1e-5, axial=True, beta_scale="cassoulet"):
        self.beta, self.gamma, self.eps, self.axial, self.beta_scale = beta, gamma, eps, axial, beta_scale
        self.q_factor = None

    def prepare(self, xp, sensitivity, support, beta_mask, voxel_mm):
        self.xp, self.voxel_mm, self.q = xp, voxel_mm, None
        if self.axial:
            q0 = axial_weights(xp, sensitivity)
            n = xp.sum(beta_mask, axis=(0, 1), dtype="f8")
            self.q_factor = float(n.sum() / (q0.astype("f8") * n).sum())
            self.q = (q0 * self.q_factor).astype(sensitivity.dtype)
        return _scale(self.beta, self.beta_scale, sensitivity, beta_mask)

    def gradient(self, x):
        return penalty_gradient(self.xp, x, self.voxel_mm, self.q, gamma=self.gamma, eps=self.eps)[1]


class Quadratic(Prior):
    """Quadratic smoothing on the 6-neighbourhood: R(x) = 1/2 sum (x_i - x_j)^2. A minimal custom-prior example."""

    def __init__(self, beta, beta_scale="cassoulet"):
        self.beta, self.beta_scale = beta, beta_scale

    def prepare(self, xp, sensitivity, support, beta_mask, voxel_mm):
        self.xp = xp
        return _scale(self.beta, self.beta_scale, sensitivity, beta_mask)

    def gradient(self, x):
        xp, g = self.xp, self.xp.zeros_like(x)
        for ax in range(3):
            d = xp.diff(x, axis=ax)
            lo = [slice(None)] * 3; hi = [slice(None)] * 3
            lo[ax] = slice(0, -1); hi[ax] = slice(1, None)
            g[tuple(lo)] -= d
            g[tuple(hi)] += d
        return g
