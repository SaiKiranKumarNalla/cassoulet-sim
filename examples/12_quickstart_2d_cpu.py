"""2D quickstart on a CPU (laptop or GitHub Codespaces, no GPU): IEC-like phantom, direct planes only.

    python examples/12_quickstart_2d_cpu.py            # experimental: about 50 min on a 4-core Codespace

The CPU path is correct but not yet optimised; use a GPU for real studies.
"""

import time

import cassoulet_pet as cp
from _common import parser, save_json

args = parser(__doc__, "out_2d_cpu").parse_args()
t0 = time.time()
shape, vox = (64, 64, 16), (6.0, 6.0, 6.0)
act, mu, origin, spheres = cp.iec_like(shape, vox, sphere_to_background=4.0)
sc = cp.load_scanner(args.scanner)
setup = cp.build_system(sc, shape, vox, origin, n_lors=150_000, mode="2d", max_ring_difference=0,
                        device="cpu" if args.device == "auto" else args.device)
img, scan = cp.simulate_and_reconstruct(setup, act, mu, cp.CountBudget(2e7, 4e6, 0.3), method="osem", iterations=3)
cp.save_nifti(f"{args.out}/osem_2d.nii.gz", img, origin, vox)
rec = cp.recovery(img, spheres, vox, true_value=4.0)
for s in rec:
    print(f"sphere {s['diameter_mm']:5.1f} mm   recovery {s['recovery']:.2f}")
save_json(args.out, "summary.json", dict(prompts=scan.qc["realized_prompts"], seconds=round(time.time() - t0, 1),
                                         recovery=[(s["diameter_mm"], s["recovery"]) for s in rec]))
print(f"done in {time.time() - t0:.0f} s on cpu")
