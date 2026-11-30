"""Reference tissue materials for the generalized (population) CT simulator.

Elemental mass fractions (%) and densities (g/cm^3) of adult reference tissues, following
ICRP Publication 110 / ICRU Report 44 / ICRU 46 tabulations. Values here are transcribed
approximately and MUST be checked against the publications before any formal use; they are
priors, not patient measurements. CT numbers are NOT stored: they result from the simulated
spectrum x composition x density.

`material_for(name, group)` maps phantom structure names (TotalSegmentator + derived
compartments) to a material key. Unknown soft structures fall back to 'soft_tissue'.
"""

import re

MATERIALS = {
    # key: (density, {element: mass %})
    "adipose": (0.95, dict(H=11.4, C=59.8, N=0.7, O=27.8, Na=0.1, S=0.1, Cl=0.1)),
    "muscle": (1.05, dict(H=10.2, C=14.3, N=3.4, O=71.0, Na=0.1, P=0.2, S=0.3, Cl=0.1, K=0.4)),
    "liver": (1.06, dict(H=10.2, C=13.9, N=3.0, O=71.6, Na=0.2, P=0.3, S=0.3, Cl=0.2, K=0.3)),
    "spleen": (1.06, dict(H=10.3, C=11.3, N=3.2, O=74.1, Na=0.1, P=0.3, S=0.2, Cl=0.2, K=0.3)),
    "kidney": (
        1.05,
        dict(H=10.3, C=13.2, N=3.0, O=72.4, Na=0.2, P=0.2, S=0.2, Cl=0.2, K=0.2, Ca=0.1),
    ),
    "blood": (
        1.06,
        dict(H=10.2, C=11.0, N=3.3, O=74.5, Na=0.1, P=0.1, S=0.2, Cl=0.3, K=0.2, Fe=0.1),
    ),
    "heart_wall": (1.05, dict(H=10.4, C=13.9, N=2.9, O=71.8, Na=0.1, P=0.2, S=0.2, Cl=0.2, K=0.3)),
    "lung_parenchyma": (
        0.26,
        dict(H=10.3, C=10.5, N=3.1, O=74.9, Na=0.2, P=0.2, S=0.3, Cl=0.3, K=0.2),
    ),
    "skin": (1.09, dict(H=10.0, C=20.4, N=4.2, O=64.5, Na=0.2, P=0.1, S=0.2, Cl=0.3, K=0.1)),
    "cortical_bone": (
        1.92,
        dict(H=3.4, C=15.5, N=4.2, O=43.5, Na=0.1, Mg=0.2, P=10.3, S=0.3, Ca=22.5),
    ),
    "spongiosa": (
        1.18,
        dict(
            H=8.5,
            C=40.4,
            N=2.8,
            O=36.7,
            Na=0.1,
            Mg=0.1,
            P=3.4,
            S=0.2,
            Cl=0.2,
            K=0.1,
            Ca=7.4,
            Fe=0.1,
        ),
    ),
    "cartilage": (1.10, dict(H=9.6, C=9.9, N=2.2, O=74.4, Na=0.5, P=2.2, S=0.9, Cl=0.3)),
    "soft_tissue": (1.03, dict(H=10.1, C=11.1, N=2.6, O=76.2)),
    "gi_wall": (1.04, dict(H=10.6, C=11.5, N=2.2, O=75.1, Na=0.1, P=0.1, S=0.1, Cl=0.2, K=0.1)),
    "water_urine": (1.02, dict(H=11.2, O=88.8)),
    "fluid_dense_lung": (
        1.02,
        dict(H=10.8, C=4.0, N=1.0, O=83.4, Na=0.3, Cl=0.4, K=0.1),
    ),  # effusion / consolidation
    "air": (0.0012, dict(C=0.01, N=75.5, O=23.2, Ar=1.3)),
}

BONE = re.compile(r"vertebra|rib_|sacrum|hip_|femur|humerus|scapula|clavicula|sternum")


def material_for(name, group):
    n = name
    if n in ("outside_air",):
        return "air"
    if n == "gas_in_body" or n == "lung_airways" or n in ("trachea",):
        return "air"
    if n == "fat_remainder" or n == "body_remainder":
        return "adipose"
    if n == "skin":
        return "skin"
    if n == "unsegmented_soft_tissue":
        return "muscle"
    if n.startswith("lung_") and n.endswith("_dense"):
        return "fluid_dense_lung"
    if n.startswith("lung_") and "lobe" in n:
        return "lung_parenchyma"
    if n in ("lung_arteries", "lung_veins"):
        return "blood"
    if n == "lung_airways_wall":
        return "soft_tissue"
    if n.startswith("liver"):
        return "liver"  # liver, liver_segment_*, liver_tumor, liver_vessels (approx.)
    if n == "spleen":
        return "spleen"
    if n.startswith("kidney"):
        return "kidney"
    if n == "heart":
        return "heart_wall"  # whole heart incl. blood pool ~ blood/muscle
    if (
        group == "Vessels"
        or n
        in (
            "aorta",
            "inferior_vena_cava",
            "superior_vena_cava",
            "portal_vein_and_splenic_vein",
            "pulmonary_vein",
            "atrial_appendage_left",
        )
        or "artery" in n
        or "vein" in n
    ):
        return "blood"
    if n == "costal_cartilages":
        return "cartilage"
    if group == "Bones" or BONE.search(n):
        return "spongiosa"  # interior; cortex mask -> cortical_bone
    if group == "Muscles":
        return "muscle"
    if group == "Urinary" or n == "urinary_bladder":
        return "water_urine"
    if n in ("colon", "small_bowel", "stomach", "duodenum", "esophagus"):
        return "gi_wall"
    return "soft_tissue"


def materials_json(names=None):
    """Materials in the simulator's {name: {"density", "composition"}} format."""
    keys = MATERIALS if names is None else names
    return {k: dict(density=MATERIALS[k][0], composition=MATERIALS[k][1]) for k in keys}


def label_table_from_names(names_by_label, groups_by_label=None):
    """Build a material-mode label table {label: {name, group, material}} from structure names."""
    groups_by_label = groups_by_label or {}
    out = {}
    for k, n in names_by_label.items():
        g = groups_by_label.get(k, "")
        out[int(k)] = dict(name=n, group=g, material=material_for(n, g))
    return out
