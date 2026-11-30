import numpy as np
import pytest

import cassoulet_pet as cp


def test_quadratic_gradient_matches_finite_difference():
    rng = np.random.default_rng(0)
    x = rng.random((6, 5, 4)).astype("f8")
    q = cp.Quadratic(1.0)
    q.prepare(np, np.ones_like(x), x > -1, x > -1, (1, 1, 1))
    R = lambda v: 0.5 * sum((np.diff(v, axis=a) ** 2).sum() for a in range(3))
    e = np.zeros_like(x); e[2, 3, 1] = 1e-6
    assert abs((R(x + e) - R(x - e)) / 2e-6 - q.gradient(x)[2, 3, 1]) < 1e-6


def test_rdp_scale_and_axial_weights():
    S = np.ones((8, 8, 5), "f4"); S[:, :, 0] = 0.5
    mask = np.ones_like(S, bool)
    r = cp.RDP(40)
    beta_eff = r.prepare(np, S, mask, mask, (2, 2, 2))
    assert np.isclose(beta_eff, 40 * 1.5e-4 * S.mean())
    assert np.isclose(r.q.mean(), 1.0, atol=1e-6)


def test_physics_overrides_copy_scanner():
    sc = cp.load_scanner("dmi_5r")
    sc2 = cp.Physics(positron_range=False, doi_points=1, residual_blur_mm=0).apply(sc)
    assert sc.physics["positron_range"]["enabled"] and not sc2.physics["positron_range"]["enabled"]
    assert sc2.physics["doi_points"] == 1 and sc2.physics["residual_intrinsic_fwhm_mm"] == [0.0] * 3


def test_presets():
    assert cp.presets.beta("dmi_5r") == 40 and cp.presets.recon("omni_legend_32")["step0"] == 0.4


def test_grid_fov():
    g = cp.ImageGrid.fov(cp.load_scanner("dmi_5r"), 256)
    assert g.shape == (256, 256, 89) and np.isclose(g.origin_mm[0], -127.5 * g.voxel_mm[0])


def test_object_api_matches_functions():
    pytest.importorskip("parallelproj")
    sc = cp.load_scanner("dmi_5r")
    grid = cp.ImageGrid((64, 64, 20), (8.0, 8.0, 8.0))  # TOF-sign probe needs > 41 voxels across
    sm = cp.SystemMatrix(sc, grid, n_lors=20_000, lor_seed=3, device="auto")
    act = np.zeros(grid.shape, "f4"); act[20:44, 20:44, 5:15] = 1
    mu = act * 0.0096
    budget = cp.CountBudget(2e6, 4e5, 0.3)
    s1 = sm.simulate(cp.Object(act, mu), budget, seed=1)
    s2 = cp.simulate_scan(sm.system, act, mu, mu, budget, seed=1)
    assert s1.qc["counts_sha256"] == s2.qc["counts_sha256"]
    a, _ = cp.BSREM(sm, prior=cp.RDP(40), psf_fwhm_mm=(6, 6, 6), subsets=2)(s1, passes=2, warmup_passes=1)
    b, _ = cp.bsrem(sm.system, s1, beta=40, psf_fwhm_mm=(6, 6, 6), subsets=2, passes=2, warmup_passes=1)
    # Counts are bit-identical; reconstructions are not, because CUDA back-projection accumulates with atomic adds
    # (the same function run twice differs by ~1e-6 of the image maximum).
    b = sm.to_numpy(b)
    m = b > 0.01 * b.max()
    assert np.abs(a - b)[m].max() / np.abs(b[m]).max() < 1e-5


def test_quadra_geometry():
    from cassoulet_pet.physics.geometry import axial_centres, detector_endpoints

    sc = cp.load_scanner("quadra")
    z = np.array(axial_centres(sc.geometry))
    assert len(z) == 320 and abs(z.max() - z.min() - 1058.4) < 1
    e = detector_endpoints(np, np.arange(760), sc.geometry)
    assert np.all(np.abs(np.hypot(e[:, 0], e[:, 1]) - 410.6) < 1)
    a, b = cp.sample_lors(sc, 20000, seed=1, mode="2.5d", max_ring_difference=85)
    assert np.abs(a // 760 - b // 760).max() <= 85
