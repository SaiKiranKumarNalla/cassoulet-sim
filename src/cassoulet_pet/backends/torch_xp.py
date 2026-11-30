"""PyTorch backend: a NumPy-style array namespace and ndimage filters implemented with torch.

The physics code is written against a NumPy-like namespace ``xp``. This module provides that namespace for
torch tensors (CPU or CUDA), so the same code runs with ``get_backend("torch")``. Results agree with the
NumPy/CuPy backends to floating-point precision for the deterministic parts; Poisson noise comes from torch's
generator, so noisy data are statistically, not bit-wise, equivalent to a CuPy run.

``Tensor.astype`` and ``Tensor.copy`` (NumPy method names used throughout the physics code) are added to
``torch.Tensor`` when this backend is created, unless torch already defines them.
"""

import math
import types

import numpy as np

_DT = None


def _dtypes(torch):
    return {
        "f4": torch.float32,
        "float32": torch.float32,
        "f8": torch.float64,
        "float64": torch.float64,
        "i8": torch.int64,
        "int64": torch.int64,
        "i4": torch.int32,
        "int32": torch.int32,
        "bool": torch.bool,
        float: torch.float64,
        int: torch.int64,
        bool: torch.bool,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.int64: torch.int64,
        np.int32: torch.int32,
        np.bool_: torch.bool,
    }


def _patch_tensor(torch):
    T = torch.Tensor
    if not hasattr(T, "astype"):
        T.astype = lambda self, dtype, copy=True: self.to(
            _DT[dtype] if not isinstance(dtype, torch.dtype) else dtype
        )
    if not hasattr(T, "copy"):
        T.copy = lambda self: self.clone()


def make_namespace(device="cuda"):
    """Return (xp, ndimage) for torch on ``device``."""
    import torch

    global _DT
    _DT = _dtypes(torch)
    _patch_tensor(torch)
    dev = torch.device(device)

    def dt(d, default=None):
        if d is None:
            return default
        return (
            d if isinstance(d, torch.dtype) else _DT[d if not isinstance(d, np.dtype) else d.type]
        )

    xp = types.SimpleNamespace()
    xp.__name__ = "torch_xp"
    xp.torch, xp.device = torch, dev
    xp.pi, xp.float64, xp.float32, xp.int64 = math.pi, torch.float64, torch.float32, torch.int64

    def asarray(a, dtype=None):
        if isinstance(a, torch.Tensor):
            t = a.to(dev)
        elif hasattr(a, "__cuda_array_interface__") and hasattr(a, "get"):  # cupy
            t = torch.as_tensor(a, device=dev)
        else:
            t = torch.as_tensor(np.asarray(a), device=dev)
        return t.to(dt(dtype)) if dtype is not None else t

    xp.asarray = asarray
    xp.zeros = lambda shape, dtype="f8": torch.zeros(shape, dtype=dt(dtype), device=dev)
    xp.ones = lambda shape, dtype="f8": torch.ones(shape, dtype=dt(dtype), device=dev)
    xp.empty = lambda shape, dtype="f8": torch.empty(shape, dtype=dt(dtype), device=dev)
    xp.full = lambda shape, v, dtype=None: torch.full(
        shape if isinstance(shape, tuple) else (shape,),
        v,
        dtype=dt(dtype, torch.float64 if isinstance(v, float) else torch.int64),
        device=dev,
    )
    xp.zeros_like = lambda a, dtype=None: torch.zeros_like(a, dtype=dt(dtype))
    xp.ones_like = lambda a, dtype=None: torch.ones_like(a, dtype=dt(dtype))
    xp.arange = lambda *a, dtype=None: torch.arange(*a, device=dev, dtype=dt(dtype))
    xp.linspace = lambda a, b, n, dtype=None: torch.linspace(
        a, b, n, device=dev, dtype=dt(dtype, torch.float64)
    )
    for f in (
        "exp",
        "sin",
        "cos",
        "sqrt",
        "log",
        "log1p",
        "abs",
        "floor",
        "arctan",
        "arctan2",
        "isfinite",
        "argmax",
        "unique",
        "where",
    ):
        setattr(xp, f, getattr(torch, f))

    def _scalar(b, a):
        return (
            torch.as_tensor(b, dtype=a.dtype, device=a.device)
            if not isinstance(b, torch.Tensor)
            else b
        )

    def maximum(a, b, out=None):
        r = torch.maximum(a, _scalar(b, a))
        if out is not None:
            out.copy_(r)
            return out
        return r

    xp.maximum = maximum
    xp.minimum = lambda a, b: torch.minimum(a, _scalar(b, a))
    xp.clip = lambda a, lo, hi: torch.clamp(a, lo, hi)

    def _reduce(fn):
        def r(a, axis=None, dtype=None, keepdims=False):
            if dtype is not None:
                a = a.to(dt(dtype))
            if axis is None:
                return fn(a)
            return fn(a, dim=axis, keepdim=keepdims)

        return r

    xp.sum = _reduce(torch.sum)
    xp.mean = _reduce(torch.mean)
    xp.all = lambda a: torch.all(a)
    xp.any = lambda a: torch.any(a)
    xp.stack = lambda seq, axis=0: torch.stack(list(seq), dim=axis)
    xp.concatenate = lambda seq, axis=0: torch.cat(list(seq), dim=axis)
    xp.repeat = lambda a, k, axis=None: torch.repeat_interleave(a, k, dim=axis)
    xp.tile = lambda a, reps: a.repeat(reps if isinstance(reps, tuple) else (reps,))
    xp.broadcast_to = lambda a, shape: a.expand(*shape)
    xp.flip = lambda a, axis: torch.flip(a, dims=(axis,))
    xp.linalg = types.SimpleNamespace(
        norm=lambda a, axis=None, keepdims=False: torch.linalg.vector_norm(
            a, dim=axis, keepdim=keepdims
        )
    )
    xp.ndtr = lambda x: torch.special.ndtr(x)

    def scatter_add(target, idx, vals):
        target.index_add_(0, idx, vals.to(target.dtype))

    xp.scatter_add = scatter_add

    class RandomState:
        def __init__(self, seed):
            self.g = torch.Generator(device=dev)
            self.g.manual_seed(int(seed))

        def poisson(self, lam):
            return torch.poisson(lam.to(torch.float32), generator=self.g)

        def uniform(self, lo, hi, size):
            return (
                torch.rand(size, generator=self.g, device=dev, dtype=torch.float64) * (hi - lo) + lo
            )

        def standard_normal(self, size, dtype=None):
            return torch.randn(size, generator=self.g, device=dev, dtype=dt(dtype, torch.float64))

    xp.random = types.SimpleNamespace(RandomState=RandomState)
    xp.asnumpy = lambda a: a.detach().cpu().numpy()
    return xp, _ndimage(torch)


def _ndimage(torch):
    import torch.nn.functional as F

    def correlate1d(x, w, axis):
        """Zero-padded ('constant' mode) 1D correlation of x along axis with odd-length weights w."""
        w = torch.as_tensor(w, dtype=x.dtype, device=x.device)
        r = (len(w) - 1) // 2
        xm = torch.movedim(x, axis, -1)
        shp = xm.shape
        y = F.conv1d(xm.reshape(-1, 1, shp[-1]), w.view(1, 1, -1), padding=r)
        return torch.movedim(y.reshape(shp), -1, axis)

    def gaussian_filter(x, sigma, mode="constant", truncate=4.0):
        if mode != "constant":
            raise NotImplementedError("only mode='constant'")
        sig = sigma if hasattr(sigma, "__len__") else [sigma] * x.ndim
        for ax, s in enumerate(sig):
            if s <= 0:
                continue
            r = int(truncate * float(s) + 0.5)
            g = np.exp(-0.5 * (np.arange(-r, r + 1) / float(s)) ** 2)
            x = correlate1d(x, g / g.sum(), ax)
        return x

    def convolve1d(x, w, axis=-1, mode="constant"):
        if mode != "constant":
            raise NotImplementedError("only mode='constant'")
        w = w.flip(0) if hasattr(w, "flip") else np.asarray(w)[::-1].copy()
        return correlate1d(x, w, axis)

    return types.SimpleNamespace(
        gaussian_filter=gaussian_filter, convolve1d=convolve1d, correlate1d=correlate1d
    )
