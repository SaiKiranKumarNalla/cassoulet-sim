import math

import numpy as np
import pytest

import cassoulet_pet as cp3
from cassoulet_pet.physics import detector as physics, geometry
from cassoulet_pet.recon import prior


@pytest.mark.parametrize("name", ["dmi_5r", "omni_legend_32"])
def test_scanner_geometry(name):
    sc = cp3.load_scanner(name)
    ids = np.arange(sc.n_crystals)
    p = geometry.detector_endpoints(np, ids, sc.geometry)
    assert p.shape == (sc.n_crystals, 3)
    r = np.hypot(p[:, 0], p[:, 1])
    apothem = sc.geometry["transaxial"]["face_apothem_mm"]
    assert r.min() >= apothem - 1e-3
    assert r.max() < apothem + sc.geometry["transaxial"]["module_width_mm"]
    z = p[:, 2]
    assert z.max() - z.min() < sc.geometry["detector_axial_extent_mm"]


def test_doi_efficiency_bounded():
    sc = cp3.load_scanner("dmi_5r")
    a, b = cp3.sample_lors(sc, 2000, seed=3)
    nc = sc.geometry["crystals_per_row"]
    fa, fb = geometry.detector_endpoints(np, a, sc.geometry), geometry.detector_endpoints(
        np, b, sc.geometry
    )
    na, nb = physics.face_normals(np, a % nc, sc.geometry), physics.face_normals(
        np, b % nc, sc.geometry
    )
    xa, xb, w = physics.doi_sub_lors(np, fa, fb, na, nb, sc.physics)
    eff = w.sum(0)
    assert xa.shape == (9, 2000, 3) and np.all(eff > 0) and np.all(eff <= 1 + 1e-5)


def test_positron_kernel_normalised():
    sc = cp3.load_scanner("dmi_5r")
    k = physics.positron_kernel_1d(np, 2.0, sc.physics)
    assert abs(k.sum() - 1) < 1e-6 and k.argmax() == len(k) // 2


def test_sample_lors_distinct():
    sc = cp3.load_scanner("omni_legend_32")
    a, b = cp3.sample_lors(sc, 10000, seed=1)
    assert np.all(a != b) and a.max() < sc.n_crystals
    a2, b2 = cp3.lors_from_codes(sc, a * sc.n_crystals + b)
    assert np.array_equal(a, a2) and np.array_equal(b, b2)


def test_rdp_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.5, 2.0, (6, 5, 4))
    q = rng.uniform(0.5, 1.5, 4)
    vv = [2.0, 2.0, 2.8]
    v0, g = prior.penalty_gradient(np, x, vv, q)
    i = (2, 3, 1)
    h = 1e-6
    xp_ = x.copy()
    xp_[i] += h
    xm = x.copy()
    xm[i] -= h
    fd = (prior.penalty_gradient(np, xp_, vv, q)[0] - prior.penalty_gradient(np, xm, vv, q)[0]) / (
        2 * h
    )
    assert abs(fd - g[i]) < 1e-6 * max(1, abs(fd))


def test_axial_weights_central_slice_is_one():
    s = np.ones((4, 4, 7)) * np.array([1, 2, 3, 4, 3, 2, 1.0])
    q = prior.axial_weights(np, s)
    assert q[3] == 1 and q[0] == pytest.approx(0.25)


def test_ct_to_mu511():
    mu = cp3.ct_to_mu511(np.array([-1000, -100, 0, 90, 1090]))
    assert mu == pytest.approx([0, 0.0086, 0.0096, 0.0100, 0.0100 + 5.9e-3], rel=1e-4)


def test_analytic_sphere_volume_and_modes():
    img = np.ones((80, 80, 60), "f4")
    les = cp3.analytic_lesion(
        (40, 40, 30),
        (2.0, 2.0, 2.0),
        background=1.0,
        diameter_mm=20,
        contrast=4.0,
        cube_mm=40,
        dilution=0.4,
    )
    assert les.stats["sphere_volume_error_pct"] < 2
    out = cp3.insert_analytic(img, les, "lesion")
    assert out[40, 40, 30] == pytest.approx(4.0)
    assert out[5, 5, 5] == 1.0
    excess = (out - 1).sum() * 8
    assert excess == pytest.approx(3 * 4 / 3 * math.pi * 10**3, rel=0.03)
    both = cp3.insert_analytic(img, les, "both")
    assert both[40, 40 + 7, 30] == pytest.approx(0.4)  # inside cube, outside sphere
    bg = cp3.insert_analytic(img, les, "background")
    assert bg[40, 40, 30] == pytest.approx(1.0)  # sphere left as background


def test_core_and_crescent_have_cold_voxels():
    for shape in ("core", "crescent"):
        les = cp3.analytic_lesion(
            (30, 30, 30),
            (1.0, 1.0, 1.0),
            1.0,
            diameter_mm=22,
            shape=shape,
            contrast=5.0,
            cold_contrast=0.0,
            cube_mm=0,
        )
        assert (les.values == 0).any() and (les.values == 5).any()


def _ball(n, r):
    g = np.arange(n) - (n - 1) / 2
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    return (X**2 + Y**2 + Z**2 <= r * r).astype("u1")


def test_mask_lesion_volume_preserved():
    hr = _ball(61, 25)  # 0.5 mm voxels -> 25 mm diameter
    vol = hr.sum() * 0.125
    p = cp3.prepare_lesion_from_mask(
        hr, (0.5, 0.5, 0.5), (50, 50, 40), (2.0, 2.0, 2.0), background=2.0, contrast=3.0
    )
    assert p.stats["volume_pet_mm3"] == pytest.approx(vol, rel=0.03)
    img = np.full((100, 100, 80), 2.0, "f4")
    out = cp3.insert_lesion(img, p)
    assert out.max() == pytest.approx(6.0)
    assert ((out - 2).sum() * 8) == pytest.approx(4.0 * vol, rel=0.03)


@pytest.mark.parametrize("kind", ["necrotic", "crescent", "textured"])
def test_mask_lesion_kinds(kind):
    hr = _ball(41, 18)
    p = cp3.prepare_lesion_from_mask(
        hr,
        (0.5, 0.5, 0.5),
        (20, 20, 20),
        (1.0, 1.0, 1.0),
        background=1.0,
        contrast=4.0,
        kind=kind,
        necrosis_fraction=0.3,
        texture_contrast=(1.0, 5.0),
        texture_clusters=4,
        seed=7,
    )
    inside = p.values[p.mask >= 0.5]
    if kind == "textured":
        assert inside.min() >= 1.0 - 1e-5 and inside.max() <= 5.0 + 1e-5 and inside.std() > 0.3
    else:
        frac_cold = (inside == 0).mean()
        assert 0.2 < frac_cold < 0.4


def test_local_background():
    img = np.ones((40, 40, 40))
    img[20, 20, 20] = 9
    s = cp3.local_background(img, (20, 20, 20), (2.0, 2.0, 2.0))
    assert s["max"] == 9 and s["median"] == 1


def test_nifti_roundtrip(tmp_path):
    a = np.random.default_rng(1).random((5, 6, 7)).astype("f4")
    cp3.save_nifti(tmp_path / "a.nii.gz", a, (-10, -12, 3), (2, 2, 2.8))
    b, o, v = cp3.load_nifti(tmp_path / "a.nii.gz")
    assert np.allclose(a, b) and np.allclose(o, [-10, -12, 3]) and np.allclose(v, [2, 2, 2.8])


@pytest.mark.parametrize("mode,mrd", [("2d", 0), ("2.5d", 3)])
def test_acquisition_modes(mode, mrd):
    sc = cp3.load_scanner("dmi_5r")
    nc = sc.geometry["crystals_per_row"]
    a, b = cp3.sample_lors(sc, 20000, seed=1, mode=mode, max_ring_difference=mrd)
    assert np.abs(a // nc - b // nc).max() == mrd and np.all(a != b)


def test_single_row_2d():
    sc = cp3.load_scanner("dmi_5r")
    nc = sc.geometry["crystals_per_row"]
    a, b = cp3.sample_lors(sc, 5000, seed=1, mode="2d", rows=[22])
    assert set(np.unique(a // nc)) == {22} and set(np.unique(b // nc)) == {22}


def test_count_budget_scaling():
    b = cp3.CountBudget.from_rates(1e6, 120, randoms_fraction=0.25, scatter_fraction=0.3)
    assert b.prompts == 1.2e8 and b.delays == 3e7
    h = b.scaled(0.5)
    assert h.prompts == 6e7 and h.delays == 1.5e7 and h.scatter_fraction == 0.3


def test_fov_grid():
    shape, vox = cp3.fov_grid("dmi_5r", 256)
    assert shape == (256, 256, 89) and vox[0] == pytest.approx(700 / 256)
    shape, vox = cp3.fov_grid("omni_legend_32", 384)
    assert shape[:2] == (384, 384) and vox[0] == pytest.approx(700 / 384)
