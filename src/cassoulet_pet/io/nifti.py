"""NIfTI input/output on the simulator grid (origin = centre of voxel [0, 0, 0], axis-aligned)."""

import numpy as np


def grid_affine(origin_mm, voxel_mm):
    a = np.diag([float(voxel_mm[0]), float(voxel_mm[1]), float(voxel_mm[2]), 1.0])
    a[:3, 3] = origin_mm
    return a


def save_nifti(path, image, origin_mm, voxel_mm):
    from pathlib import Path

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    import nibabel as nib

    aff = grid_affine(origin_mm, voxel_mm)
    nii = nib.Nifti1Image(np.asarray(image, dtype=np.float32), aff)
    nii.header.set_xyzt_units("mm")
    nii.set_qform(aff, 1)
    nii.set_sform(aff, 1)
    nib.save(nii, str(path))


def load_nifti(path):
    """Returns (array, origin_mm, voxel_mm). Only axis-aligned affines with positive spacing are accepted."""
    import nibabel as nib

    nii = nib.load(str(path))
    a = nii.affine
    if not np.allclose(a[:3, :3], np.diag(np.diag(a[:3, :3]))) or np.any(np.diag(a)[:3] <= 0):
        raise ValueError(
            "expected an axis-aligned affine with positive voxel sizes; reorient first"
        )
    return np.asarray(nii.dataobj, dtype=np.float32), a[:3, 3].copy(), np.diag(a)[:3].copy()
