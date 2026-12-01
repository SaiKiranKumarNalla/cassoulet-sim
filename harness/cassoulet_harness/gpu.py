"""GPU backends. A backend runs ``worker.py`` on a job directory and returns its results/ folder.

Selected with the environment variable CASSOULET_GPU:
  local[:device]          this machine (device: auto, cuda, torch-cuda, ...)
  colab:<session>         a running Google Colab session via the `colab` CLI (COLAB_BIN, COLAB_PYTHON,
                          COLAB_CUDA_PATH override the defaults)
  modal[:<gpu>]           Modal serverless GPU (default T4); deploy modal_app.py first
Any other GPU service can be added by implementing submit / poll / fetch.
"""

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repo root: src/ and harness/
PKG_DIRS = [("src/cassoulet_pet", "src/cassoulet_pet"), ("harness/cassoulet_harness", "cassoulet_harness")]


def _code_tar():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for src, arc in PKG_DIRS:
            for p in sorted((ROOT / src).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    t.add(p, arcname=f"{arc}/{p.relative_to(ROOT / src)}")
    return buf.getvalue()


class LocalBackend:
    def __init__(self, device="auto"):
        self.device = device

    def submit(self, job):
        env = dict(os.environ, PYTHONPATH=f"{ROOT/'src'}:{ROOT/'harness'}")
        log = open(Path(job) / "worker.log", "w")
        p = subprocess.Popen(
            [sys.executable, "-m", "cassoulet_harness.worker", str(job), "--device", self.device],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return dict(backend="local", pid=p.pid)

    def poll(self, job, handle):
        f = Path(job) / "results/status.json"
        return json.loads(f.read_text()) if f.exists() else dict(state="queued")

    def fetch(self, job, handle):
        return Path(job) / "results"


class ColabBackend:
    def __init__(self, session):
        self.s = session
        self.bin = os.environ.get("COLAB_BIN", "colab")
        self.py = os.environ.get("COLAB_PYTHON", "/content/mm/env/bin/python")
        self.cuda = os.environ.get("COLAB_CUDA_PATH", "/content/mm/env")
        self.ref = os.environ.get("CPH_REMOTE_REFERENCE_DIR", "/content/cpet/b/ref")

    def _cli(self, *args, timeout=600):
        r = subprocess.run([self.bin, *args, "-s", self.s], capture_output=True, text=True, timeout=timeout)
        out = "\n".join(l for l in (r.stdout + r.stderr).splitlines() if not l.startswith("[colab]"))
        if r.returncode:
            raise RuntimeError(f"colab {args[0]} failed: {out[-800:]}")
        return out

    def _exec(self, code, timeout=120):
        f = Path(os.environ.get("TMPDIR", "/tmp")) / f"cph_{os.getpid()}_{time.time_ns()}.py"
        f.write_text(code)
        try:
            return self._cli("exec", "-f", str(f), "--timeout", str(timeout), timeout=timeout + 60)
        finally:
            f.unlink(missing_ok=True)

    def submit(self, job):
        job = Path(job)
        jid = job.name
        code = _code_tar()
        sha = hashlib.sha256(code).hexdigest()[:16]
        tmp = job / "_upload"
        tmp.mkdir(exist_ok=True)
        (tmp / "code.tar").write_bytes(code)
        with tarfile.open(tmp / "job.tar", "w") as t:
            t.add(job / "spec.json", arcname="spec.json")
            if (job / "inputs.npz").exists():
                t.add(job / "inputs.npz", arcname="inputs.npz")
        rdir = f"/content/cph/{jid}"
        self._exec(f"import os;os.makedirs('{rdir}',exist_ok=True)")
        self._cli("upload", str(tmp / "code.tar"), f"/content/cph/code_{sha}.tar")
        self._cli("upload", str(tmp / "job.tar"), f"{rdir}/job.tar")
        launch = f"""
import tarfile, subprocess, os
c = '/content/cph/code_{sha}'
if not os.path.isdir(c):
    with tarfile.open(c + '.tar') as t: t.extractall(c, filter='data')
with tarfile.open('{rdir}/job.tar') as t: t.extractall('{rdir}', filter='data')
env = dict(os.environ, PYTHONPATH=c + '/src:' + c, CUDA_PATH='{self.cuda}', MPLBACKEND='Agg', CPH_REFERENCE_DIR='{self.ref}')
p = subprocess.Popen('nohup {self.py} -m cassoulet_harness.worker {rdir} --device cuda > {rdir}/worker.log 2>&1 &',
                     shell=True, env=env, start_new_session=True)
print('launched')
"""
        self._exec(launch)
        for f in tmp.iterdir():
            f.unlink()
        tmp.rmdir()
        return dict(backend="colab", session=self.s, remote_dir=rdir)

    def poll(self, job, handle):
        rdir = handle["remote_dir"]
        out = self._exec(
            "import json,os\n"
            f"f='{rdir}/results/status.json'\n"
            "print('STATUS'+(open(f).read() if os.path.exists(f) else json.dumps(dict(state='queued'))))\n"
            f"e='{rdir}/results/error.txt'\n"
            "print('ERR'+open(e).read()[-1500:] if os.path.exists(e) else '')\n"
        )
        st = json.loads(next(l[6:] for l in out.splitlines() if l.startswith("STATUS")))
        if st.get("state") == "failed":
            st["error"] = out.split("ERR", 1)[-1][-1500:]
        return st

    def fetch(self, job, handle):
        rdir = handle["remote_dir"]
        self._exec(f"import tarfile\nwith tarfile.open('{rdir}/results.tar','w') as t: t.add('{rdir}/results', arcname='results')")
        try:
            self._cli("download", f"{rdir}/worker.log", str(Path(job) / "worker.log"), timeout=300)
        except RuntimeError:
            pass
        local = Path(job) / "results.tar"
        self._cli("download", f"{rdir}/results.tar", str(local), timeout=1800)
        with tarfile.open(local) as t:
            t.extractall(job, filter="data")
        local.unlink()
        return Path(job) / "results"


class ModalBackend:
    """Modal serverless GPU. Deploy ``modal_app.py`` once; hidden references live in the ``cassoulet-refs``
    volume under CPH_MODAL_REF (default ``abs36_dmi_F1/ref``)."""

    def __init__(self, gpu="T4"):
        import modal

        fn = modal.Function.from_name("cassoulet-harness", "run_job")
        self.fn = fn.with_options(gpu=gpu) if gpu and gpu != "T4" else fn
        self.ref = os.environ.get("CPH_MODAL_REF", "abs36_dmi_F1/ref")

    def submit(self, job):
        job = Path(job)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as t:
            t.add(job / "spec.json", arcname="spec.json")
            if (job / "inputs.npz").exists():
                t.add(job / "inputs.npz", arcname="inputs.npz")
        call = self.fn.spawn(_code_tar(), buf.getvalue(), self.ref)
        return dict(backend="modal", call_id=call.object_id)

    def _call(self, handle):
        import modal

        return modal.FunctionCall.from_id(handle["call_id"])

    def poll(self, job, handle):
        try:
            blob = self._call(handle).get(timeout=0)
        except TimeoutError:
            return dict(state="running")
        except Exception as e:  # the Modal function itself failed
            return dict(state="failed", error=str(e)[-1500:])
        with tarfile.open(fileobj=io.BytesIO(blob)) as t:
            t.extractall(job, filter="data")
        f = Path(job) / "results/status.json"
        return json.loads(f.read_text()) if f.exists() else dict(state="failed", error="no status.json")

    def fetch(self, job, handle):
        if not (Path(job) / "results/status.json").exists():
            self.poll(job, handle)
        return Path(job) / "results"


def get_backend():
    spec = os.environ.get("CASSOULET_GPU", "local:auto")
    kind, _, arg = spec.partition(":")
    if kind == "local":
        return LocalBackend(arg or "auto")
    if kind == "colab":
        if not arg:
            raise ValueError("CASSOULET_GPU=colab:<session>")
        return ColabBackend(arg)
    if kind == "modal":
        return ModalBackend(arg or "T4")
    raise ValueError(f"unknown GPU backend {spec!r}")
