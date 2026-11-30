"""Array backend selection: NumPy on the CPU or CuPy on a CUDA GPU.

The physics code is written against an array namespace ``xp``. A GPU is strongly recommended for 3D
simulations: the CPU path is correct but slow (hours instead of minutes for a full scan).
"""

from dataclasses import dataclass
from types import ModuleType


@dataclass
class Backend:
    xp: object  # numpy, cupy or the torch namespace
    ndimage: object  # scipy.ndimage, cupyx.scipy.ndimage or torch filters
    pp: ModuleType  # parallelproj
    name: str  # "cpu", "cuda", "torch-cpu" or "torch-cuda"

    def asnumpy(self, a):
        return a if self.name == "cpu" else self.xp.asnumpy(a)

    def synchronize(self):
        if self.name == "cuda":
            self.xp.cuda.get_current_stream().synchronize()
        elif self.name == "torch-cuda":
            self.xp.torch.cuda.synchronize()


def _cuda_available():
    try:
        import cupy

        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def get_backend(device="auto"):
    """Return a Backend.

    device: "auto" (CuPy on CUDA if present, else NumPy), "cuda" (CuPy), "cpu" (NumPy),
    "torch" (PyTorch on CUDA if present, else CPU), "torch-cuda" or "torch-cpu".
    """
    if device not in ("auto", "cuda", "cpu", "torch", "torch-cuda", "torch-cpu"):
        raise ValueError("device must be auto, cuda, cpu, torch, torch-cuda or torch-cpu")
    try:
        import parallelproj as pp
    except ImportError as e:
        raise ImportError(
            "parallelproj is required for projection. Install it from conda-forge "
            "(conda install -c conda-forge parallelproj libparallelproj), see README."
        ) from e
    if device.startswith("torch"):
        import torch
        from .torch_xp import make_namespace

        on_gpu = device == "torch-cuda" or (device == "torch" and torch.cuda.is_available())
        if device == "torch" and not on_gpu:
            import warnings

            warnings.warn(
                "No CUDA GPU found: PyTorch on the CPU. 3D simulations will be slow; a GPU is recommended."
            )
        xp, nd = make_namespace("cuda" if on_gpu else "cpu")
        return Backend(xp, nd, pp, "torch-cuda" if on_gpu else "torch-cpu")
    use_cuda = device == "cuda" or (device == "auto" and _cuda_available())
    if use_cuda:
        import cupy
        import cupyx.scipy.ndimage as cnd

        return Backend(cupy, cnd, pp, "cuda")
    import numpy
    import scipy.ndimage as snd

    if device == "auto":
        import warnings

        warnings.warn(
            "No CUDA GPU found: running on the CPU. 3D simulations will be slow; a GPU is recommended."
        )
    return Backend(numpy, snd, pp, "cpu")
