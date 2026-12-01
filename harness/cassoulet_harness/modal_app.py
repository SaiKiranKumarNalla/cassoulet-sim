"""Modal GPU app for the harness: runs ``cassoulet_harness.worker`` on one job and returns its results.

One-time setup (from the repository root):
    pip install modal && modal setup
    modal volume create cassoulet-refs
    modal volume put cassoulet-refs <local reference dir> /abs36_dmi_F1/ref   # hidden references, per task
    modal deploy harness/cassoulet_harness/modal_app.py

Then select it with CASSOULET_GPU=modal[:<gpu>] (default T4). The agent never sees this app or the volume:
it only calls ``cph``, which submits through ``gpu.ModalBackend``.
"""

import modal

APP = "cassoulet-harness"
GPU = "T4"

image = (
    modal.Image.micromamba(python_version="3.11")
    .env({"CONDA_OVERRIDE_CUDA": "12.4"})  # libparallelproj cuda build needs the __cuda virtual package
    .micromamba_install(
        "cuda-version=12",
        "libparallelproj=1.10.2=cuda*",
        "parallelproj=1.10.2",
        "cupy=13.6",
        "numpy<2",
        "scipy",
        "nibabel",
        "matplotlib",
        channels=["conda-forge"],
    )
    .env({"MPLBACKEND": "Agg"})
)

app = modal.App(APP, image=image)
refs = modal.Volume.from_name("cassoulet-refs", create_if_missing=True)


@app.function(gpu=GPU, timeout=3600, volumes={"/refs": refs})
def run_job(code_tar: bytes, job_tar: bytes, ref: str = "") -> bytes:
    import io
    import os
    import subprocess
    import sys
    import tarfile

    code, job = "/tmp/code", "/tmp/job"
    for blob, dest in ((code_tar, code), (job_tar, job)):
        with tarfile.open(fileobj=io.BytesIO(blob)) as t:
            t.extractall(dest, filter="data")
    env = dict(os.environ, PYTHONPATH=f"{code}/src:{code}")
    if ref:
        env["CPH_REFERENCE_DIR"] = f"/refs/{ref}"
    with open(f"{job}/worker.log", "w") as log:
        subprocess.run([sys.executable, "-m", "cassoulet_harness.worker", job, "--device", "cuda"],
                       env=env, stdout=log, stderr=subprocess.STDOUT)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        t.add(f"{job}/results", arcname="results")
        t.add(f"{job}/worker.log", arcname="worker.log")
    return buf.getvalue()
