"""Backend-neutral, assumed periodic efficiency on unchanged cylindrical endpoints."""

import math


def endpoint_efficiency(xp, endpoints, parameters):
    # UPDATED 2026-10-13: explicit opt-out for geometric-only projection.
    if not parameters.get("enabled", True):
        return xp.ones(len(endpoints), dtype="f4")
    phi = xp.arctan2(endpoints[:, 1], endpoints[:, 0])
    distance = (
        phi * parameters["periods"] / (2 * math.pi) - parameters["phase_cycles"] + 0.5
    ) % 1 - 0.5
    return 1 - parameters["depth"] * xp.exp(
        -0.5 * (distance / parameters["width_sigma_fraction_period"]) ** 2
    )


def pair_efficiency(xp, a, b, parameters):
    return (endpoint_efficiency(xp, a, parameters) * endpoint_efficiency(xp, b, parameters)).astype(
        "f4"
    )
