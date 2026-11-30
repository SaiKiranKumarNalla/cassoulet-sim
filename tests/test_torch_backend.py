"""The torch namespace must reproduce the NumPy results of the deterministic physics (no projector needed)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import cassoulet_pet as cp3  # noqa: E402
from cassoulet_pet.physics import detector as physics, geometry, scatter  # noqa: E402
from cassoulet_pet.recon import prior  # noqa: E402
from cassoulet_pet.backends.torch_xp import make_namespace  # noqa: E402

tx, tnd = make_namespace("cpu")


def close(t, a, rtol=1e-5, atol=1e-6):
    return np.allclose(t.detach().cpu().numpy(), a, rtol=rtol, atol=atol)


@pytest.mark.parametrize("name", ["dmi_5r", "omni_legend_32"])
def test_geometry_and_doi(name):
    sc = cp3.load_scanner(name)
    a, b = cp3.sample_lors(sc, 3000, seed=4)
    nc = sc.geometry["crystals_per_row"]
    res = {}
    for xp in (np, tx):
        A, B = xp.asarray(a), xp.asarray(b)
        fa, fb = geometry.detector_endpoints(xp, A, sc.geometry), geometry.detector_endpoints(
            xp, B, sc.geometry
        )
        na, nb = physics.face_normals(xp, A % nc, sc.geometry), physics.face_normals(
            xp, B % nc, sc.geometry
        )
        xa, xb, w = physics.doi_sub_lors(xp, fa, fb, na, nb, sc.physics)
        res[xp is np] = (fa, xa, w)
    for t, n in zip(res[False], res[True]):
        assert close(t, n, rtol=1e-4, atol=1e-3)


def test_filters_match_scipy():
    from scipy import ndimage

    x = np.random.default_rng(0).random((20, 18, 15)).astype("f4")
    s = [1.3, 0.8, 2.1]
    assert close(
        tnd.gaussian_filter(tx.asarray(x), s, mode="constant", truncate=4),
        ndimage.gaussian_filter(x, s, mode="constant", truncate=4),
    )
    k = np.array([0.1, 0.2, 0.4, 0.2, 0.1], "f4")
    for ax in range(3):
        assert close(
            tnd.convolve1d(tx.asarray(x), tx.asarray(k), axis=ax, mode="constant"),
            ndimage.convolve1d(x, k, axis=ax, mode="constant"),
        )
    sc = cp3.load_scanner("dmi_5r")
    assert close(
        physics.acquisition_blur(tx, tnd, tx.asarray(x), [2.0, 2.0, 2.8], sc.physics),
        physics.acquisition_blur(np, ndimage, x, [2.0, 2.0, 2.8], sc.physics),
    )


def test_prior_matches():
    x = np.random.default_rng(1).uniform(0.5, 2, (8, 7, 6)).astype("f4")
    q = np.linspace(0.5, 1.2, 6).astype("f4")
    v1, g1 = prior.penalty_gradient(np, x, [2.0, 2.0, 2.8], q)
    v2, g2 = prior.penalty_gradient(tx, tx.asarray(x), [2.0, 2.0, 2.8], tx.asarray(q))
    assert float(v2) == pytest.approx(float(v1), rel=1e-5) and close(g2, g1, rtol=1e-4, atol=1e-6)


def test_scatter_grid_interpolation():
    sc = cp3.load_scanner("dmi_5r")
    P = sc.physics["sss"]
    a, b = cp3.sample_lors(sc, 500, seed=9)
    nc = sc.geometry["crystals_per_row"]
    out = []
    for xp in (np, tx):
        grid = scatter.CoarseGrid(xp, sc.geometry, P["coarse_transaxial"], P["coarse_axial"])
        table = xp.asarray(np.random.default_rng(2).random((grid.nd, grid.nd, 3)).astype("f4"))
        A, B = xp.asarray(a), xp.asarray(b)
        out.append(scatter.interpolate(xp, grid, table, A % nc, A // nc, B % nc, B // nc))
    assert close(out[1], out[0], rtol=1e-4, atol=1e-5)


def test_poisson_and_scatter_add():
    rs = tx.random.RandomState(3)
    y = rs.poisson(tx.full((100000,), 50.0, dtype="f4"))
    assert float(y.mean()) == pytest.approx(50, rel=0.01) and float(y.var()) == pytest.approx(
        50, rel=0.05
    )
    h = tx.zeros(5, "f4")
    tx.scatter_add(
        h, tx.asarray(np.array([0, 1, 1, 4])), tx.asarray(np.array([1.0, 2, 3, 4], "f4"))
    )
    assert close(h, [1, 5, 0, 0, 4])
