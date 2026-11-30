"""Study specifications written by the agent, and their validation.

Units: mm, kBq/mL, s, 1/mm. Coordinates are scanner coordinates with the origin at the centre of the
image grid (x left-right, y anterior-posterior, z axial).
"""

import json

SCANNERS = {"dmi_5r": dict(afov_mm=250.0, tof=True), "omni_legend_32": dict(afov_mm=320.0, tof=False)}
VALIDATED_RECON = {
    "dmi_5r": dict(beta=40.0, psf_fwhm_mm=[3.6125, 3.6125, 3.825], step0=0.8),
    "omni_legend_32": dict(beta=17.5, psf_fwhm_mm=[3.73, 3.89, 3.61], step0=0.4),
}
LIMITS = dict(
    n_lors=(2e5, 6e6),
    prompts=(1e6, 2e9),
    realisations=(1, 8),
    matrix=(64, 384),
    activity=(0.0, 1e4),
    iterations=(1, 60),
)

ACQ = {
    "mode": "3d | 2.5d | 2d",
    "n_lors": "number of sampled crystal pairs, 2e5-6e6 (3e6 = validated)",
    "prompts": "total prompts of the frame",
    "delays": "total delays (randoms estimate)",
    "scatter_fraction": "scatter / (prompts - delays), 0-0.7",
    "realisations": "independent Poisson noise realisations, 1-8",
    "seed": "first noise seed (int)",
}
RECON = [
    {
        "tag": "short name",
        "method": "osem | bsrem",
        "iterations": "OSEM iterations or BSREM passes after warm-up (validated BSREM: 35)",
        "subsets": "10",
        "beta": "BSREM only, CASSOULET scale (validated: DMI 40, OMNI 17.5)",
        "psf_fwhm_mm": "[x, y, z] reconstruction PSF",
    }
]

SCHEMAS = {
    "phantom": {
        "study_id": "str",
        "kind": "phantom",
        "scanner": "dmi_5r | omni_legend_32",
        "grid": {"matrix": "128 | 192 | 256 | 384 (70 cm transaxial FOV)", "slices": "optional int"},
        "body": {
            "semi_axes_mm": "[a, b] ellipse half-axes (transaxial)",
            "length_mm": "axial length",
            "activity_kbq_ml": "background activity concentration",
            "mu_per_mm": "511 keV attenuation (water 0.0096)",
        },
        "inserts": [
            {
                "name": "unique str",
                "shape": "sphere | cylinder",
                "centre_mm": "[x, y, z]",
                "diameter_mm": "sphere/cylinder diameter",
                "length_mm": "cylinder only",
                "activity_kbq_ml": "activity concentration (0 = cold)",
                "mu_per_mm": "optional, default = body mu (lung insert 0.0029)",
            }
        ],
        "acquisition": ACQ,
        "reconstruction": RECON,
    },
    "replication": {
        "study_id": "str",
        "kind": "replication",
        "frame": "frame id of the archived reference (e.g. F1)",
        "scanner": "dmi_5r | omni_legend_32",
        "n_lors": "number of archived LOR codes to use",
        "noise_seed": "Poisson seed",
        "bsrem": {
            "beta": "CASSOULET-scale beta",
            "beta_scale": "cassoulet | effective",
            "psf_fwhm_mm": "[x, y, z]",
            "subsets": "int",
            "warmup_passes": "int",
            "passes": "penalised passes",
            "step0": "initial relaxation",
        },
    },
    "patient": {
        "study_id": "str",
        "kind": "patient",
        "case": "case id given in the brief",
        "scanner": "dmi_5r | omni_legend_32",
        "bed_centre": {"label": "organ name to centre the bed on (e.g. liver)", "z_offset_mm": "optional"},
        "activity_source": "measured_label_means",
        "lesions": [
            {
                "name": "unique str",
                "organ": "organ name; lesion placed at the deepest point of the organ unless centre_vox given",
                "centre_vox": "optional [i, j, k] on the case PET grid",
                "diameter_mm": "lesion diameter",
                "ratio_to_organ": "lesion / organ activity concentration",
            }
        ],
        "acquisition": ACQ,
        "reconstruction": RECON,
    },
}


class SpecError(ValueError):
    pass


def _num(errs, d, key, lo=None, hi=None, where=""):
    v = d.get(key)
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        errs.append(f"{where}{key}: number required")
        return None
    if lo is not None and not lo <= v <= hi:
        errs.append(f"{where}{key}={v} outside [{lo}, {hi}]")
    return v


def _vec(errs, d, key, n, where=""):
    v = d.get(key)
    if not (isinstance(v, list) and len(v) == n and all(isinstance(t, (int, float)) for t in v)):
        errs.append(f"{where}{key}: list of {n} numbers required")
        return None
    return v


def check_common(spec, errs):
    if spec.get("scanner") not in SCANNERS:
        errs.append(f"scanner must be one of {list(SCANNERS)}")
    a = spec.get("acquisition") or {}
    if a.get("mode", "3d") not in ("3d", "2.5d", "2d"):
        errs.append("acquisition.mode: 3d | 2.5d | 2d")
    _num(errs, a, "n_lors", *LIMITS["n_lors"], where="acquisition.")
    p = _num(errs, a, "prompts", *LIMITS["prompts"], where="acquisition.")
    d = _num(errs, a, "delays", 0, 2e9, where="acquisition.")
    _num(errs, a, "scatter_fraction", 0.0, 0.7, where="acquisition.")
    _num(errs, a, "realisations", *LIMITS["realisations"], where="acquisition.")
    if p and d is not None and d >= p:
        errs.append("acquisition.delays must be < prompts")
    rs = spec.get("reconstruction")
    if not isinstance(rs, list) or not rs:
        errs.append("reconstruction: non-empty list required")
        rs = []
    tags = set()
    for i, r in enumerate(rs):
        w = f"reconstruction[{i}]."
        if r.get("method") not in ("osem", "bsrem"):
            errs.append(w + "method: osem | bsrem")
        if r.get("tag") in tags or not r.get("tag"):
            errs.append(w + "tag: unique non-empty str")
        tags.add(r.get("tag"))
        _num(errs, r, "iterations", *LIMITS["iterations"], where=w)
        _num(errs, r, "subsets", 1, 40, where=w)
        _vec(errs, r, "psf_fwhm_mm", 3, where=w)
        if r.get("method") == "bsrem":
            _num(errs, r, "beta", 0.0, 1e4, where=w)


def check_phantom(spec, errs):
    g = spec.get("grid") or {}
    _num(errs, g, "matrix", *LIMITS["matrix"], where="grid.")
    b = spec.get("body") or {}
    ax = _vec(errs, b, "semi_axes_mm", 2, "body.")
    _num(errs, b, "length_mm", 10, 400, "body.")
    _num(errs, b, "activity_kbq_ml", *LIMITS["activity"], "body.")
    _num(errs, b, "mu_per_mm", 0, 0.03, "body.")
    if ax and max(ax) > 340:
        errs.append("body larger than the 70 cm transaxial FOV")
    names = set()
    for i, s in enumerate(spec.get("inserts") or []):
        w = f"inserts[{i}]."
        if s.get("shape") not in ("sphere", "cylinder"):
            errs.append(w + "shape: sphere | cylinder")
        if not s.get("name") or s.get("name") in names:
            errs.append(w + "name: unique non-empty str")
        names.add(s.get("name"))
        c = _vec(errs, s, "centre_mm", 3, w)
        dm = _num(errs, s, "diameter_mm", 1, 300, w)
        _num(errs, s, "activity_kbq_ml", *LIMITS["activity"], w)
        if s.get("shape") == "cylinder":
            _num(errs, s, "length_mm", 1, 400, w)
        if c and dm and ax:
            if (c[0] / ax[0]) ** 2 + (c[1] / ax[1]) ** 2 > 1:
                errs.append(w + "centre outside the body")


def check_patient(spec, errs):
    bc = spec.get("bed_centre") or {}
    if not isinstance(bc.get("label"), str):
        errs.append("bed_centre.label: organ name required")
    if spec.get("activity_source", "measured_label_means") != "measured_label_means":
        errs.append("activity_source: measured_label_means")
    names = set()
    for i, l in enumerate(spec.get("lesions") or []):
        w = f"lesions[{i}]."
        if not l.get("name") or l.get("name") in names:
            errs.append(w + "name: unique non-empty str")
        names.add(l.get("name"))
        if not isinstance(l.get("organ"), str):
            errs.append(w + "organ: str required")
        _num(errs, l, "diameter_mm", 3, 60, w)
        _num(errs, l, "ratio_to_organ", 0.0, 50.0, w)


def validate(spec):
    """Return a list of errors (empty when the spec is valid)."""
    errs = []
    kind = spec.get("kind")
    if kind not in SCHEMAS:
        return ["kind: phantom | patient"]
    if not isinstance(spec.get("study_id"), str):
        errs.append("study_id: str required")
    if kind == "replication":
        b = spec.get("bsrem") or {}
        for k, lo, hi in [("beta", 0, 1e4), ("subsets", 1, 40), ("warmup_passes", 0, 20), ("passes", 1, 100), ("step0", 0.01, 2)]:
            _num(errs, b, k, lo, hi, "bsrem.")
        _vec(errs, b, "psf_fwhm_mm", 3, "bsrem.")
        if b.get("beta_scale") not in ("cassoulet", "effective"):
            errs.append("bsrem.beta_scale: cassoulet | effective")
        _num(errs, spec, "n_lors", 1e5, 6e6)
        _num(errs, spec, "noise_seed", 0, 2**32)
        if spec.get("scanner") not in SCANNERS:
            errs.append("scanner unknown")
        return errs
    check_common(spec, errs)
    (check_phantom if kind == "phantom" else check_patient)(spec, errs)
    return errs


def load(path):
    with open(path) as f:
        spec = json.load(f)
    errs = validate(spec)
    if errs:
        raise SpecError("; ".join(errs))
    return spec
