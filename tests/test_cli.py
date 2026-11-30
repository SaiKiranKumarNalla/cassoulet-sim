"""CLI tests: argument parsing and dispatch. Anything needing parallelproj or a GPU is mocked out."""

import importlib
import json
import types

import numpy as np
import pytest

import cassoulet_pet as cp

cli = importlib.import_module("cassoulet_pet.cli.main")  # the module, not the re-exported main()


def test_help_lists_all_commands(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
    out = capsys.readouterr().out
    for cmd in ("info", "simulate", "scan", "reconstruct"):
        assert cmd in out


@pytest.mark.parametrize("cmd", ["info", "simulate", "scan", "reconstruct"])
def test_subcommand_help(cmd, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main([cmd, "--help"])
    assert e.value.code == 0
    assert capsys.readouterr().out


def test_scan_requires_activity_and_mu():
    with pytest.raises(SystemExit) as e:
        cli.main(["scan"])
    assert e.value.code != 0


def test_dispatch_simulate(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "_simulate", lambda args: seen.update(vars(args)))
    cli.main(["simulate", "--phantom", "cylinder", "--save-scan", "--scanner", "omni_legend_32"])
    assert seen["phantom"] == "cylinder" and seen["save_scan"]
    assert seen["scanner"] == "omni_legend_32" and seen["recon"] == "bsrem" and seen["out"] == "cassoulet_out"


def test_dispatch_scan(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "_scan", lambda args: seen.update(vars(args)))
    cli.main(["scan", "--activity", "a.nii.gz", "--mu", "m.nii.gz", "--labels", "l.nii.gz"])
    assert seen["activity"] == "a.nii.gz" and seen["mu"] == "m.nii.gz" and seen["labels"] == "l.nii.gz"
    assert seen["mu_recon"] is None and seen["lors"] == 1_000_000 and seen["save_scan"] is False


def test_dispatch_reconstruct(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "_reconstruct", lambda args: seen.update(vars(args)))
    cli.main(["reconstruct", "--run", "somewhere", "--recon", "osem"])
    assert seen["run"] == "somewhere" and seen["recon"] == "osem"
    assert seen["beta"] is None and seen["out"] is None  # inherit from the run


def test_budget_helper():
    a = types.SimpleNamespace(duration=0, prompts=1e8, randoms_fraction=0.2, scatter_fraction=0.3)
    b = cli._budget(a)
    assert b.prompts == 1e8 and b.delays == pytest.approx(2e7) and b.scatter_fraction == 0.3
    a.duration = 120  # --prompts is then a rate per minute
    assert cli._budget(a).prompts == pytest.approx(1e8 / 60.0 * 120)


def _fake_backend():
    return types.SimpleNamespace(xp=np, asnumpy=np.asarray, name="cpu")


def _fake_setup(shape):
    return types.SimpleNamespace(
        system=types.SimpleNamespace(bk=_fake_backend()),
        scanner="dmi_5r",
        origin_mm=[0.0, 0.0, 0.0],
        voxel_mm=[1.0, 1.0, 1.0],
        shape=shape,
        info={},
    )


def _fake_scan(n_lors=5, nb=2):
    return cp.ScanData(
        np.ones((n_lors, nb), "f4"), np.zeros((n_lors, nb), "f4"), np.ones(n_lors, "f4"),
        {"realized_prompts": float(n_lors)},
    )


def test_scan_npz_roundtrip(tmp_path):
    scan = _fake_scan()
    p = tmp_path / "scan.npz"
    cli._save_scan(p, scan, _fake_backend())
    back = cli._load_scan(p, _fake_backend())
    assert np.array_equal(back.counts, scan.counts)
    assert np.array_equal(back.background, scan.background)
    assert np.array_equal(back.weights, scan.weights)


def _patch_object(monkeypatch, act, mu, labels=None):
    obj = types.SimpleNamespace(activity=act, mu=mu, mu_recon=None, labels=labels, meta={})

    class FakeObject:
        @staticmethod
        def from_nifti(activity_path, mu_path, labels_path=None):
            return obj

    monkeypatch.setattr(cli, "Object", FakeObject)
    return obj


def test_scan_flow_mocked(tmp_path, monkeypatch):
    act = np.ones((4, 4, 3), "f4")
    mu = np.full((4, 4, 3), 0.0096, "f4")
    _patch_object(monkeypatch, act, mu)
    monkeypatch.setattr(cli, "load_nifti", lambda p: (act, [-3.0, -3.0, -2.0], [2.0, 2.0, 2.0]))
    monkeypatch.setattr(cli, "build_system", lambda *a, **k: _fake_setup(act.shape))
    monkeypatch.setattr(cli, "simulate_scan", lambda *a, **k: _fake_scan())
    rec = {}
    monkeypatch.setattr(
        cli, "reconstruct", lambda setup, scan, **kw: rec.update(kw) or np.zeros(act.shape, "f4")
    )
    out = tmp_path / "out"
    cli.main(["scan", "--activity", "a.nii.gz", "--mu", "m.nii.gz", "--out", str(out), "--save-scan"])
    assert rec["method"] == "bsrem" and rec["beta"] == 20.0
    for f in ("activity.nii.gz", "mu.nii.gz", "bsrem.nii.gz", "scan.npz", "report.json"):
        assert (out / f).exists(), f
    report = json.loads((out / "report.json").read_text())
    assert report["grid"]["shape"] == [4, 4, 3] and report["grid"]["voxel_mm"] == [2.0] * 3
    assert report["qc"]["realized_prompts"] == 5.0


def test_scan_shape_mismatch_exits(monkeypatch):
    _patch_object(monkeypatch, np.ones((4, 4, 3), "f4"), np.zeros((5, 5, 3), "f4"))
    with pytest.raises(SystemExit):
        cli.main(["scan", "--activity", "a.nii.gz", "--mu", "m.nii.gz"])


def test_simulate_flow_mocked(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "build_system", lambda *a, **k: _fake_setup((16, 16, 8)))
    monkeypatch.setattr(cli, "simulate_scan", lambda *a, **k: _fake_scan())
    monkeypatch.setattr(cli, "reconstruct", lambda setup, scan, **kw: np.ones((16, 16, 8), "f4"))
    out = tmp_path / "o"
    cli.main(["simulate", "--matrix", "16", "--slices", "8", "--voxel", "8",
              "--out", str(out), "--save-scan"])
    report = json.loads((out / "report.json").read_text())
    assert report["grid"]["shape"] == [16, 16, 8] and "recovery" in report
    assert (out / "scan.npz").exists() and (out / "truth.nii.gz").exists() and (out / "bsrem.nii.gz").exists()


def test_reconstruct_from_saved_run(tmp_path, monkeypatch):
    shape = (4, 4, 3)
    run = tmp_path / "run"
    run.mkdir()
    saved_args = dict(
        scanner="dmi_5r", lors=1000, mode="3d", max_ring_difference=None, seed=7,
        recon="bsrem", psf=4.5, beta=20.0, subsets=10, iterations=10,
    )
    grid = dict(shape=list(shape), voxel_mm=[2.0] * 3, origin_mm=[-3.0, -3.0, -2.0])
    (run / "report.json").write_text(json.dumps(dict(args=saved_args, grid=grid, qc={})))
    np.savez_compressed(
        str(run / "scan.npz"), counts=np.ones((5, 2), "f4"),
        background=np.zeros((5, 2), "f4"), weights=np.ones(5, "f4"),
    )
    calls = {}
    monkeypatch.setattr(cli, "build_system", lambda *a, **k: _fake_setup(shape))

    def fake_reconstruct(setup, scan, **kw):
        calls["kw"] = kw
        calls["counts_shape"] = np.asarray(scan.counts).shape
        return np.zeros(shape, "f4")

    monkeypatch.setattr(cli, "reconstruct", fake_reconstruct)
    out = tmp_path / "o"
    cli.main(["reconstruct", "--run", str(run), "--recon", "osem", "--iterations", "4", "--out", str(out)])
    assert calls["kw"]["method"] == "osem" and calls["kw"]["iterations"] == 4
    # not overridden: inherited from the saved run
    assert calls["kw"]["beta"] == 20.0 and calls["kw"]["psf_fwhm_mm"] == 4.5 and calls["kw"]["subsets"] == 10
    assert calls["counts_shape"] == (5, 2)
    assert (out / "osem.nii.gz").exists()


def test_reconstruct_missing_files(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["reconstruct", "--run", str(tmp_path / "nope")])
