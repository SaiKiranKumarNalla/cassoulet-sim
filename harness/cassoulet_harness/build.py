"""Build the activity map, attenuation map and truth label map for a study spec.

Output (``inputs.npz``): activity (kBq/mL), mu (1/mm), labels (int32), voxel_mm, origin_mm;
``truth.json``: one entry per truth region with its name, kind and true activity.
Partial-volume fractions are kept at boundaries (sub-voxel sampling).
"""

import json
from pathlib import Path

import numpy as np

SUB = 4  # sub-samples per axis for boundary fractions


def _axes(shape, voxel_mm):
    return [(np.arange(n) - (n - 1) / 2) * v for n, v in zip(shape, voxel_mm)]


def _sphere_fraction(shape, voxel_mm, centre_mm, radius_mm):
    """Fraction of each voxel inside a sphere, computed in the sphere's bounding box only."""
    frac = np.zeros(shape, "f4")
    ax = _axes(shape, voxel_mm)
    lo, hi = [], []
    for a, c, v in zip(ax, centre_mm, voxel_mm):
        i0 = max(0, int(np.searchsorted(a, c - radius_mm - v)))
        i1 = min(len(a), int(np.searchsorted(a, c + radius_mm + v)) + 1)
        lo.append(i0)
        hi.append(i1)
    if any(h <= l for l, h in zip(lo, hi)):
        return frac
    off = (np.arange(SUB) + 0.5) / SUB - 0.5
    g = [a[l:h, None] + off[None] * v for a, l, h, v in zip(ax, lo, hi, voxel_mm)]
    dx = (g[0] - centre_mm[0])[:, :, None, None, None, None] ** 2
    dy = (g[1] - centre_mm[1])[None, None, :, :, None, None] ** 2
    dz = (g[2] - centre_mm[2])[None, None, None, None, :, :] ** 2
    inside = (dx + dy + dz) <= radius_mm**2
    frac[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = inside.mean(axis=(1, 3, 5))
    return frac


def _ellipse_cylinder_fraction(shape, voxel_mm, centre_mm, semi_axes_mm, length_mm):
    ax = _axes(shape, voxel_mm)
    off = (np.arange(SUB) + 0.5) / SUB - 0.5
    gx = (ax[0][:, None] + off * voxel_mm[0] - centre_mm[0]) / semi_axes_mm[0]
    gy = (ax[1][:, None] + off * voxel_mm[1] - centre_mm[1]) / semi_axes_mm[1]
    inxy = (gx[:, :, None, None] ** 2 + gy[None, None] ** 2) <= 1
    fxy = inxy.mean(axis=(1, 3))
    gz = ax[2][:, None] + off * voxel_mm[2] - centre_mm[2]
    fz = (np.abs(gz) <= length_mm / 2).mean(axis=1)
    return (fxy[:, :, None] * fz[None, None]).astype("f4")


def build_phantom(spec):
    import cassoulet_pet as cp

    shape, voxel = cp.fov_grid(spec["scanner"], spec["grid"]["matrix"], spec["grid"].get("slices"))
    b = spec["body"]
    body = _ellipse_cylinder_fraction(shape, voxel, (0, 0, 0), b["semi_axes_mm"], b["length_mm"])
    act = body * b["activity_kbq_ml"]
    mu = body * b["mu_per_mm"]
    labels = (body > 0.5).astype("i4")
    truth = {1: dict(name="background", kind="background", activity_kbq_ml=b["activity_kbq_ml"])}
    for k, s in enumerate(spec.get("inserts") or [], start=2):
        if s["shape"] == "sphere":
            f = _sphere_fraction(shape, voxel, s["centre_mm"], s["diameter_mm"] / 2)
        else:
            f = _ellipse_cylinder_fraction(
                shape, voxel, s["centre_mm"], [s["diameter_mm"] / 2] * 2, s["length_mm"]
            )
        f = np.minimum(f, body)
        act = act * (1 - f) + f * s["activity_kbq_ml"]
        mu = mu * (1 - f) + f * s.get("mu_per_mm", b["mu_per_mm"])
        labels[f > 0.5] = k
        truth[k] = dict(
            name=s["name"],
            kind=s["shape"],
            activity_kbq_ml=s["activity_kbq_ml"],
            diameter_mm=s["diameter_mm"],
            centre_mm=s["centre_mm"],
        )
    origin = [-(n - 1) / 2 * v for n, v in zip(shape, voxel)]
    return dict(
        activity=act.astype("f4"),
        mu=mu.astype("f4"),
        labels=labels,
        voxel_mm=np.array(voxel, "f8"),
        origin_mm=np.array(origin, "f8"),
    ), truth


# ---------------------------------------------------------------- patient


def _load_case(case_dir):
    import nibabel as nib

    case_dir = Path(case_dir)
    pet = nib.load(case_dir / "pet/PT.nii.gz")
    lab = nib.load(next((case_dir / "labels").glob("*/qc_labels_petgrid.nii.gz")))
    ct = nib.load(case_dir / "reference/ct_reference.nii.gz")
    stats = json.load(open(next((case_dir / "labels").glob("*/label_pet_statistics.json"))))
    names = json.load(open(case_dir / "segmentation/totalsegmentator/label_dictionary.json"))
    return pet, lab, ct, stats, {int(k): v for k, v in names.items()}


def _ct_on_grid(ct, ref):
    """Resample CT (HU) onto the PET grid with trilinear interpolation (air outside)."""
    from scipy.ndimage import map_coordinates

    m = np.linalg.inv(ct.affine) @ ref.affine
    ijk = np.indices(ref.shape, dtype="f4").reshape(3, -1)
    src = m[:3, :3] @ ijk + m[:3, 3:4]
    out = map_coordinates(np.asarray(ct.dataobj, "f4"), src, order=1, cval=-1000.0)
    return out.reshape(ref.shape)


def build_patient(spec, case_dir):
    import cassoulet_pet as cp
    from scipy.ndimage import distance_transform_edt

    pet, lab, ct, stats, names = _load_case(case_dir)
    voxel = [float(v) for v in pet.header.get_zooms()[:3]]
    L = np.asarray(lab.dataobj).astype("i4")
    P = np.asarray(pet.dataobj, "f4") / 1000.0  # Bq/mL -> kBq/mL
    hu = _ct_on_grid(ct, pet)
    name_to_id = {v: k for k, v in names.items()}
    bed = spec["bed_centre"]["label"]
    if bed not in name_to_id:
        raise ValueError(f"unknown organ {bed!r}; known: {sorted(name_to_id)[:12]}...")
    zc = int(round(np.nonzero(L == name_to_id[bed])[2].mean()))
    zc += int(round(spec["bed_centre"].get("z_offset_mm", 0) / voxel[2]))
    afov = {"dmi_5r": 250.0, "omni_legend_32": 320.0}[spec["scanner"]]
    nz = int(afov // voxel[2])
    z0 = int(np.clip(zc - nz // 2, 0, L.shape[2] - nz))
    sl = np.s_[:, :, z0 : z0 + nz]
    L, P, hu = L[sl], P[sl], hu[sl]

    body = hu > -400
    act = np.zeros(L.shape, "f4")
    truth = {}
    excluded = {s["id"] for s in stats if s.get("synthetic_exclude_from_activity")}
    means = {s["id"]: s["mean_native_pet"] / 1000.0 for s in stats}
    bg_mask = body & ((L == 0) | np.isin(L, list(excluded)))
    bg = float(P[bg_mask].mean())
    act[body] = bg
    truth[0] = dict(name="body_background", kind="background", activity_kbq_ml=bg)
    for i in np.unique(L):
        if i == 0 or i in excluded or i not in means:
            continue
        act[L == i] = means[i]
        truth[int(i)] = dict(name=names.get(int(i), f"label_{i}"), kind="organ", activity_kbq_ml=means[i])
    labels = L.copy()
    for k, les in enumerate(spec.get("lesions") or []):
        oid = name_to_id.get(les["organ"])
        if oid is None or oid not in truth:
            raise ValueError(f"lesion organ {les['organ']!r} not present in this bed")
        organ = labels == oid
        if les.get("centre_vox"):
            c = np.array(les["centre_vox"], "f8") - [0, 0, z0]
        else:
            d = distance_transform_edt(organ, sampling=voxel)
            c = np.array(np.unravel_index(np.argmax(d), d.shape), "f8")
        centre_mm = [(c[a] - (L.shape[a] - 1) / 2) * voxel[a] for a in range(3)]
        f = _sphere_fraction(L.shape, voxel, centre_mm, les["diameter_mm"] / 2)
        val = les["ratio_to_organ"] * truth[oid]["activity_kbq_ml"]
        act = act * (1 - f) + f * val
        lid = 1000 + k
        labels[f > 0.5] = lid
        truth[lid] = dict(
            name=les["name"],
            kind="lesion",
            organ=les["organ"],
            organ_id=int(oid),
            activity_kbq_ml=val,
            diameter_mm=les["diameter_mm"],
            centre_mm=centre_mm,
            centre_vox=[int(c[0]), int(c[1]), int(c[2]) + z0],
            fraction_inside_organ=float((f * organ).sum() / max(f.sum(), 1e-9)),
        )
    mu = cp.ct_to_mu511(hu) * body
    origin = [-(n - 1) / 2 * v for n, v in zip(L.shape, voxel)]
    meta = dict(bed_slices=[z0, z0 + nz], ct_resampled_to="pet grid")
    return dict(
        activity=act,
        mu=mu.astype("f4"),
        labels=labels,
        voxel_mm=np.array(voxel),
        origin_mm=np.array(origin),
    ), dict(truth, _meta=meta)


def build(spec, out_dir, case_dir=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if spec["kind"] == "phantom":
        arrays, truth = build_phantom(spec)
    else:
        arrays, truth = build_patient(spec, case_dir)
    np.savez_compressed(out / "inputs.npz", **arrays)
    (out / "truth.json").write_text(json.dumps({str(k): v for k, v in truth.items()}, indent=1))
    return arrays, truth
