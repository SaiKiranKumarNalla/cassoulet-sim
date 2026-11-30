"""Image metrics against the known truth, computed identically for every study.

Definitions (activity concentration, any unit; the truth gives the true value of each region):
  RCmean   = mean(VOI) / true                 RCmax = max(VOI) / true
  CRC      = (C_h / C_b - 1) / (a_h / a_b - 1)  (NEMA NU 2 hot contrast; cold: 1 - C_c / C_b over 1 - a_c / a_b)
  COV_bg   = SD / mean over the background VOI within one image (spatial)
  COV_ens  = mean over background voxels of SD across noise realisations / mean (needs >= 2 realisations)
  bias_bg  = mean(background VOI) / true - 1
VOIs: region voxels with > 50 % fractional occupancy. Phantom background: body voxels >= 15 mm from every
insert and from the body edge. Patient organ VOIs: organ eroded by 1 voxel, excluding a 5 mm margin around
lesions.
"""

import json
from pathlib import Path

import numpy as np
from scipy import ndimage


def _images(res):
    z = np.load(Path(res) / "images.npz")
    out = {}
    for k in z.files:
        tag, r = k.rsplit("__r", 1)
        out.setdefault(tag, {})[int(r)] = z[k]
    return {t: [v[i] for i in sorted(v)] for t, v in out.items()}


def _stat(vals):
    a = np.asarray(vals, "f8")
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if len(a) > 1 else 0.0, n=len(a))


def _bg_mask_phantom(labels, voxel):
    d_ins = ndimage.distance_transform_edt(labels == 1, sampling=voxel)
    return (labels == 1) & (d_ins >= 15.0)


def _region_metrics(imgs, mask, true):
    vals = [float(im[mask].mean()) for im in imgs]
    mx = [float(im[mask].max()) for im in imgs]
    return dict(
        voxels=int(mask.sum()),
        true=true,
        mean=_stat(vals),
        RCmean=_stat([v / true for v in vals]) if true > 0 else None,
        RCmax=_stat([v / true for v in mx]) if true > 0 else None,
    )


def _background(imgs, mask, true):
    cov = [float(im[mask].std() / im[mask].mean()) for im in imgs]
    out = dict(
        voxels=int(mask.sum()),
        true=true,
        COV_spatial=_stat(cov),
        bias=_stat([float(im[mask].mean() / true - 1) for im in imgs]),
    )
    if len(imgs) > 1:
        st = np.stack([im[mask] for im in imgs])
        out["COV_ensemble"] = float((st.std(0, ddof=1) / st.mean(0)).mean())
    return out


def analyze_phantom(imgs_by_tag, labels, truth, voxel):
    bg = _bg_mask_phantom(labels, voxel)
    a_b = truth["1"]["activity_kbq_ml"]
    out = {}
    for tag, imgs in imgs_by_tag.items():
        res = dict(background=_background(imgs, bg, a_b), regions={})
        cb = [float(im[bg].mean()) for im in imgs]
        for k, t in truth.items():
            if k in ("1",) or k.startswith("_"):
                continue
            m = labels == int(k)
            if not m.any():
                res["regions"][t["name"]] = dict(error="VOI empty on this grid")
                continue
            r = _region_metrics(imgs, m, t["activity_kbq_ml"])
            ch = [float(im[m].mean()) for im in imgs]
            ratio = t["activity_kbq_ml"] / a_b
            if ratio > 1:
                r["CRC"] = _stat([(h / b - 1) / (ratio - 1) for h, b in zip(ch, cb)])
            elif ratio < 1:
                r["CRC"] = _stat([(1 - h / b) / (1 - ratio) for h, b in zip(ch, cb)])
            r["diameter_mm"] = t.get("diameter_mm")
            res["regions"][t["name"]] = r
        out[tag] = res
    return out


def analyze_patient(imgs_by_tag, labels, truth, voxel):
    lesion_ids = [int(k) for k, t in truth.items() if not k.startswith("_") and t["kind"] == "lesion"]
    near_lesion = np.zeros(labels.shape, bool)
    for lid in lesion_ids:
        d = ndimage.distance_transform_edt(labels != lid, sampling=voxel)
        near_lesion |= d <= 5.0
    out = {}
    for tag, imgs in imgs_by_tag.items():
        res = dict(organs={}, lesions={})
        for k, t in truth.items():
            if k.startswith("_") or t["kind"] != "organ":
                continue
            m = ndimage.binary_erosion(labels == int(k)) & ~near_lesion
            vol_ml = m.sum() * np.prod(voxel) / 1000
            if vol_ml < 20:
                continue
            r = _region_metrics(imgs, m, t["activity_kbq_ml"])
            r["volume_ml"] = float(vol_ml)
            r["COV_spatial"] = _stat([float(im[m].std() / im[m].mean()) for im in imgs])
            res["organs"][t["name"]] = r
        for lid in lesion_ids:
            t = truth[str(lid)]
            m = labels == lid
            r = _region_metrics(imgs, m, t["activity_kbq_ml"])
            om = ndimage.binary_erosion(labels == t["organ_id"]) & ~near_lesion
            org = [float(im[om].mean()) for im in imgs]
            les = [float(im[m].mean()) for im in imgs]
            r["TBR"] = _stat([a / b for a, b in zip(les, org)])
            r["TBR_true"] = t["activity_kbq_ml"] / truth[str(t["organ_id"])]["activity_kbq_ml"]
            r["diameter_mm"] = t["diameter_mm"]
            r["organ"] = t["organ"]
            res["lesions"][t["name"]] = r
        out[tag] = res
    return out


def figures(run_dir, arrays, imgs_by_tag, truth):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    act, labels = arrays["activity"], arrays["labels"]
    focus = [t for k, t in truth.items() if not k.startswith("_") and t.get("kind") in ("sphere", "lesion")]
    z = int(np.argmax([np.isin(labels[:, :, k], [1000, 2]).sum() for k in range(labels.shape[2])]))
    if focus:
        c = focus[0].get("centre_mm")
        z = int(round(c[2] / arrays["voxel_mm"][2] + (labels.shape[2] - 1) / 2))
    tags = list(imgs_by_tag)
    vmax = float(np.percentile(act[act > 0], 99.5)) if (act > 0).any() else 1
    fig, ax = plt.subplots(1, 1 + len(tags), figsize=(3.2 * (1 + len(tags)), 3.4))
    panels = [("truth", act)] + [(t, imgs_by_tag[t][0]) for t in tags]
    for a, (name, im) in zip(np.atleast_1d(ax), panels):
        a.imshow(im[:, :, z].T, cmap="Greys", vmin=0, vmax=vmax, origin="lower")
        a.set_title(name, fontsize=9)
        a.axis("off")
    fig.suptitle(f"transaxial slice {z}, inverted grey 0-{vmax:.1f} kBq/mL", fontsize=9)
    fig.tight_layout()
    p = Path(run_dir) / "figures"
    p.mkdir(exist_ok=True)
    fig.savefig(p / "slices.png", dpi=130)
    plt.close(fig)
    return [str(p / "slices.png")]


def analyze(run_dir):
    run_dir = Path(run_dir)
    spec = json.loads((run_dir / "spec.json").read_text())
    truth = json.loads((run_dir / "truth.json").read_text())
    z = np.load(run_dir / "inputs.npz")
    arrays = {k: z[k] for k in z.files}
    imgs = _images(run_dir / "results")
    voxel = [float(v) for v in arrays["voxel_mm"]]
    fn = analyze_phantom if spec["kind"] == "phantom" else analyze_patient
    m = dict(kind=spec["kind"], study_id=spec["study_id"], settings=fn(imgs, arrays["labels"], truth, voxel))
    m["figures"] = figures(run_dir, arrays, imgs, truth)
    (run_dir / "metrics.json").write_text(json.dumps(m, indent=1))
    return m
