# Added 2026-10-14: shared DMI-compatible implementation, Omni parameters supplied by JSON.
"""Explicit axial block geometry; NumPy/CuPy compatible point endpoints.

Block dimensions are from a different publicly released DMI header. Equal
within-block cell spacing is a research assumption, not a vendor calibration.
Crystal depth is recorded but no DOI or finite-crystal integration is modeled.
"""

import math


def axial_centres(g):
    nb, nr = g["axial_blocks"], g["rows_per_block"]
    height, gap = g["axial_block_extent_mm"], g["axial_block_gap_mm"]
    if nb < 1 or nr < 1 or height <= 0 or gap < 0:
        raise ValueError("Invalid block layout")
    if nb * nr != g["crystal_rows"]:
        raise ValueError("Block layout does not match crystal row count")
    extent = nb * height + (nb - 1) * gap
    if not math.isclose(extent, g["detector_axial_extent_mm"], abs_tol=1e-4):
        raise ValueError("Detector extent inconsistent with axial block layout")
    pitch = height / nr
    if g["axial_crystal_size_mm"] > pitch:
        raise ValueError("Crystal width exceeds within-block cell pitch")
    if g["doi_model"] not in ("none_point_endpoints", "interval_depth_quadrature_in_physics"):
        raise ValueError("Unsupported geometry/physics DOI contract")
    return [
        (b - (nb - 1) / 2) * (height + gap) + (r - (nr - 1) / 2) * pitch
        for b in range(nb)
        for r in range(nr)
    ]


def detector_endpoints(xp, ids, g):
    z = xp.asarray(axial_centres(g), dtype="f4")
    row, crystal = ids // g["crystals_per_row"], ids % g["crystals_per_row"]
    # UPDATED 2026-10-13: explicit tested planar module layout.
    if g.get("transaxial_model") == "polygon_modules":
        t = g["transaxial"]
        per_module = t["blocks_per_module"] * t["crystals_per_block"]
        if t["modules"] * per_module != g["crystals_per_row"]:
            raise ValueError("Transaxial hierarchy does not match detector count")
        module, local = crystal // per_module, crystal % per_module
        block, within = local // t["crystals_per_block"], local % t["crystals_per_block"]
        pitch = t["crystal_width_mm"] + t["crystal_gap_mm"]
        block_pitch = (
            t["crystals_per_block"] * t["crystal_width_mm"]
            + (t["crystals_per_block"] - 1) * t["crystal_gap_mm"]
            + t["block_gap_mm"]
        )
        tangent = (block - (t["blocks_per_module"] - 1) / 2) * block_pitch + (
            within - (t["crystals_per_block"] - 1) / 2
        ) * pitch
        phase = (module * per_module + (per_module - 1) / 2) * 2 * xp.pi / g["crystals_per_row"]
        radius = t["face_apothem_mm"]
        return xp.stack(
            [
                radius * xp.cos(phase) - tangent * xp.sin(phase),
                radius * xp.sin(phase) + tangent * xp.cos(phase),
                z[row],
            ],
            axis=1,
        ).astype("f4")
    if g.get("transaxial_model") != "uniform_cylinder":
        raise ValueError("Unsupported transaxial model")
    # OLD model retained as an explicit selectable baseline, not the study default.
    phi = crystal * (2 * xp.pi / g["crystals_per_row"])
    radius = g["radius_mm"]
    return xp.stack([radius * xp.cos(phi), radius * xp.sin(phi), z[row]], axis=1).astype("f4")


def geometry_receipt(g, origin, vox, shape):
    z = axial_centres(g)
    return dict(
        model=g["model"],
        transaxial_model=g["transaxial_model"],
        transaxial_parameters=g.get("transaxial"),
        row_centres_mm=z,
        detector_cell_extent_mm=g["detector_axial_extent_mm"],
        row_centre_span_mm=z[-1] - z[0],
        active_crystal_envelope_mm=z[-1] - z[0] + g["axial_crystal_size_mm"],
        image_axial_edges_mm=[
            float(origin[2]) - float(vox[2]) / 2,
            float(origin[2]) + (shape[2] - 0.5) * float(vox[2]),
        ],
        image_shape=list(shape),
        cropped=False,
        doi_model=g["doi_model"],
        provenance=g["provenance"],
    )
