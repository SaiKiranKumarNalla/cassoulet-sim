"""Lesion preparation and insertion into activity maps (NumPy, CPU).

Arrays are indexed (x, y, z); voxel sizes are (dx, dy, dz) in mm; positions are voxel indices (may be
fractional). All inserted lesions carry a partial-volume mask in [0, 1] obtained by sub-voxel sampling, and
are blended as ``result = background * (1 - mask) + lesion * mask``.

Two families (ported from the MATLAB CASSOULET simulator):

* mask-based lesions (``prepare_lesion_from_mask``): a segmented high-resolution lesion mask is resampled
  onto the PET grid with sub-voxel accuracy and filled as homogeneous, necrotic (cold core), crescent or
  textured (Voronoi clusters with shuffled uptake levels) uptake;
* analytic lesions (``analytic_lesion``): sphere, sphere with a cold core, crescent, optionally inside a cube
  of diluted background (porous-insert style), inserted with ``insert_analytic`` in "lesion", "background" or
  "both" mode.
"""

from .analytic import AnalyticLesion, analytic_lesion, insert_analytic
from .common import LesionPatch, local_background
from .from_mask import insert_lesion, prepare_lesion_from_mask
