# Installation

A CUDA GPU is recommended. A 3-million-LOR DMI scan (256 × 256 × 89 grid, BSREM 5 + 35 passes) takes about 5 min
on an NVIDIA T4. The CPU backend works for small grids.

| Variant | Command | Backends |
|---|---|---|
| CuPy (reference) | `conda env create -f environment.yml` | `cuda`, `cpu` |
| PyTorch | `conda env create -f environment-torch.yml` | `torch-cuda`, `torch-cpu`, `cpu` |
| CPU only | `conda env create -f environment-cpu.yml` | `cpu` |

Then `pip install -e .` in the repository. Check the install:

```bash
cassoulet-pet info
python -m pytest tests
```

`get_backend("auto")` picks CuPy on a CUDA GPU, then PyTorch CUDA, then CPU. The CuPy backend is the one that
reproduces the archived validation scans bit for bit; PyTorch gives statistically equivalent results (different
random-number generator).

## CPU only / GitHub Codespaces

`conda env create -f environment-cpu.yml` installs the NumPy backend only; no GPU is needed. A CPU run of a 2D
study or a small grid runs, but slowly: the 2D quickstart takes about 50 minutes on a 4-core
Codespace. The CPU path is experimental and not yet optimised; use a GPU for real studies.

The repository contains a `.devcontainer`, so in VS Code on GitHub: **Code → Codespaces → Create** builds the CPU
environment automatically. Then, from the repository root:

```bash
python examples/12_quickstart_2d_cpu.py
```
