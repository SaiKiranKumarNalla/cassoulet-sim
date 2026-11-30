"""End-to-end tests on a small grid. Skipped when parallelproj (with its compiled library) is not installed."""

import numpy as np
import pytest

import cassoulet_pet as cp3


def _backend():
    try:
        bk = cp3.get_backend("cpu")
        bk.pp.joseph3d_fwd(
            np.zeros((1, 3), "f4"),
            np.ones((1, 3), "f4"),
            np.zeros((2, 2, 2), "f4"),
            np.zeros(3, "f4"),
            np.ones(3, "f4"),
        )
        return bk
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"parallelproj not available: {e}")


@pytest.fixture(scope="module")
def small():
    bk = _backend()
    sc = cp3.load_scanner("dmi_5r")
    shape, vox = (48, 48, 24), (4.0, 4.0, 5.0)
    origin = [-(n - 1) / 2 * v for n, v in zip(shape, vox)]
    a, b = cp3.sample_lors(sc, 60000, seed=2)
    system = cp3.PETSystem(bk, sc, a, b, origin, vox, shape, chunk=20000)
    g = [np.arange(n) * v + o for n, v, o in zip(shape, vox, origin)]
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    body = (X**2 + Y**2 < 80**2) & (np.abs(Z) < 50)
    act = body.astype("f4")
    les = cp3.analytic_lesion(
        ((shape[0] - 1) / 2 + 5, (shape[1] - 1) / 2, (shape[2] - 1) / 2),
        vox,
        1.0,
        diameter_mm=24,
        contrast=4.0,
        cube_mm=0,
    )
    act = cp3.insert_analytic(act, les)
    mu = cp3.uniform_mu(body)
    return bk, system, act, mu


def test_adjoint(small):
    assert small[1].adjoint_check(n=5000) < 1e-4


def test_simulate_and_reconstruct(small):
    bk, system, act, mu = small
    scan = cp3.simulate_scan(system, act, mu, mu, cp3.CountBudget(5e6, 1e6, 0.3), seed=5)
    assert scan.qc["realized_prompts"] == pytest.approx(5e6, rel=0.01)
    x, info = cp3.bsrem(
        system, scan, beta=0.05, psf_fwhm_mm=(6, 6, 6), subsets=4, warmup_passes=2, passes=4
    )
    x = bk.asnumpy(x)
    c = [s // 2 for s in x.shape]
    assert x[c[0] + 1, c[1], c[2]] > 2 * x[c[0] - 12, c[1], c[2]] > 0


def test_project_shape(small):
    bk, system, act, mu = small
    p = cp3.project(system, act, mu)
    assert p.shape == (system.n_lors, system.nb)
