"""Relative difference prior (RDP) on the 26-neighbourhood with an optional axial pair weight.

R_q(x) sums each undirected neighbour pair once. Pair coefficient: (voxel_x / distance) * (q_i + q_j) / 2.
Backend-neutral: pass xp = numpy or cupy. No beta scaling is applied here.
"""

import math


def axial_weights(xp, sensitivity):
    """Frozen slice-mean sensitivity / central-slice mean; no clipping/taper."""
    if (
        sensitivity.ndim != 3
        or not bool(xp.all(xp.isfinite(sensitivity)))
        or bool(xp.any(sensitivity < 0))
    ):
        raise ValueError("sensitivity must be finite, nonnegative and 3D")
    s = sensitivity.mean(axis=(0, 1))
    if float(s[len(s) // 2]) <= 0:
        raise ValueError("central slice must have positive mean sensitivity")
    return (s / s[len(s) // 2]).copy()


def pairs(voxel_mm):
    if len(voxel_mm) != 3 or any(not math.isfinite(float(v)) or v <= 0 for v in voxel_mm):
        raise ValueError("three positive finite voxel sizes required")
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                d = (i, j, k)
                if d <= (0, 0, 0):
                    continue
                u = tuple(
                    slice(0, -a) if a > 0 else slice(-a, None) if a < 0 else slice(None) for a in d
                )
                v = tuple(
                    slice(a, None) if a > 0 else slice(0, a) if a < 0 else slice(None) for a in d
                )
                yield u, v, float(voxel_mm[0]) / math.sqrt(
                    sum((a * b) ** 2 for a, b in zip(d, voxel_mm))
                )


def penalty_gradient(xp, x, voxel_mm, q=None, gamma=2.0, eps=1e-5):
    """Return scalar R_q and its analytic gradient, WITHOUT beta scaling.

    q is a fixed nonnegative axial vector (nz,) or full x-shaped map.
    Pair coefficient: (voxel_x / distance) * (q_i + q_j)/2.
    """
    kind = getattr(x.dtype, "kind", None)
    is_float = (
        kind == "f" if kind is not None else bool(getattr(x.dtype, "is_floating_point", False))
    )
    if x.ndim != 3 or not is_float:
        raise ValueError("x must be floating-point 3D")
    if gamma < 0 or eps <= 0 or not math.isfinite(gamma + eps):
        raise ValueError("invalid gamma/eps")
    if q is None:
        q = xp.ones(x.shape[2], dtype=x.dtype)
    q = xp.asarray(q, dtype=x.dtype)
    if q.shape == (x.shape[2],):
        q = xp.broadcast_to(q[None, None, :], x.shape)
    if q.shape != x.shape:
        raise ValueError("q shape mismatch")
    # Input nonnegativity/finiteness is checked by reconstruct; standalone callers
    # must provide nonnegative finite x and q for the stated objective.
    g = xp.zeros_like(x)
    value = xp.zeros((), dtype=xp.float64)
    for u, v, w in pairs(voxel_mm):
        a, b = x[u], x[v]
        d = a - b
        h = xp.sqrt(d * d + eps * eps)
        den = a + b + gamma * h
        t = d / den
        c = w * (q[u] + q[v]) * 0.5
        value += xp.sum(c * d * d / den, dtype=xp.float64)
        g[u] += c * (2 * t - t * t * (1 + gamma * d / h))
        g[v] += c * (-2 * t - t * t * (1 - gamma * d / h))
    return value, g
