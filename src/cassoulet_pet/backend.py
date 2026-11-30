"""Array backend selection: NumPy on the CPU or CuPy on a CUDA GPU.

The physics code is written against an array namespace ``xp``. A GPU is strongly recommended for 3D
simulations: the CPU path is correct but slow (hours instead of minutes for a full scan).
"""
from dataclasses import dataclass
from types import ModuleType


@dataclass
class Backend:
    xp: ModuleType          # numpy or cupy
    ndimage: ModuleType     # scipy.ndimage or cupyx.scipy.ndimage
    pp: ModuleType          # parallelproj
    name: str               # "cpu" or "cuda"

    def asnumpy(self, a):
        return self.xp.asnumpy(a) if self.name == "cuda" else a

    def synchronize(self):
        if self.name == "cuda":
            self.xp.cuda.get_current_stream().synchronize()


def _cuda_available():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def get_backend(device="auto"):
    """Return a Backend. device: "auto" (CUDA if present), "cuda" or "cpu"."""
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError("device must be 'auto', 'cuda' or 'cpu'")
    try:
        import parallelproj as pp
    except ImportError as e:
        raise ImportError(
            "parallelproj is required for projection. Install it from conda-forge "
            "(conda install -c conda-forge parallelproj libparallelproj), see README."
        ) from e
    use_cuda = device == "cuda" or (device == "auto" and _cuda_available())
    if use_cuda:
        import cupy
        import cupyx.scipy.ndimage as cnd
        return Backend(cupy, cnd, pp, "cuda")
    import numpy
    import scipy.ndimage as snd
    if device == "auto":
        import warnings
        warnings.warn("No CUDA GPU found: running on the CPU. 3D simulations will be slow; a GPU is recommended.")
    return Backend(numpy, snd, pp, "cpu")
