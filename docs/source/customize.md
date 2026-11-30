# Building and customising a study

A study is assembled from five parts. Each is an ordinary Python object, and each can be replaced.

| Part | Class | Replace it to… |
|---|---|---|
| Scanner | `load_scanner("dmi_5r")` or a JSON file | model another geometry |
| Image grid | `ImageGrid(shape, voxel_mm, origin_mm)`, `ImageGrid.fov(scanner, 256)` | change matrix or FOV |
| Physics | `Physics(positron_range=…, non_collinearity=…, residual_blur_mm=…, doi_points=…, scatter=…, randoms=…)` | isolate one effect |
| System | `SystemMatrix(scanner, grid, n_lors=…, physics=…)` | change LOR sampling or acquisition mode |
| Object | `Object(activity, mu, mu_recon=None, labels=None)`, `Object.from_nifti(...)` | scan your own phantom or anatomy |
| Reconstruction | `BSREM(system, prior=…, psf_fwhm_mm=…)`, `OSEM(system, …)` | change algorithm or penalty |

```python
import cassoulet_pet as cp

scanner = "dmi_5r"
grid    = cp.ImageGrid.fov(cp.load_scanner(scanner), 256)
system  = cp.SystemMatrix(scanner, grid, n_lors=3_000_000)
obj     = cp.Object.from_nifti("activity_Bq_mL.nii.gz", "mu_511.nii.gz")
scan    = system.simulate(obj, cp.CountBudget(2.0e8, 4.0e7, 0.30), seed=1)
image, info = cp.BSREM(system, prior=cp.RDP(cp.presets.beta(scanner)), **cp.presets.recon(scanner))(scan)
```

`cp.presets` holds the validated settings (DMI 5R: β 40; Omni Legend 32: β 17.5, step 0.4, with their PSFs).

## Switching physics off

Each switch removes one effect, which shows its contribution to resolution, recovery or bias.

```python
ideal = cp.SystemMatrix(scanner, grid, n_lors=3_000_000,
                        physics=cp.Physics(positron_range=False, non_collinearity=False,
                                           residual_blur_mm=0, doi_points=1, scatter=False, randoms=False))
```

Defaults reproduce the validated simulation exactly. `scatter=False` or `randoms=False` drops that component's
share of the count budget; trues keep their budgeted count.

## Writing a penalty

Subclass `cp.Prior` and implement two methods. `prepare` runs once with the sensitivity image and returns the
strength applied to the gradient; `gradient` returns ∂R/∂x for the current image.

```python
class TotalVariation(cp.Prior):
    def __init__(self, beta, eps=1e-3):
        self.beta, self.eps = beta, eps

    def prepare(self, xp, sensitivity, support, beta_mask, voxel_mm):
        self.xp = xp
        return self.beta * 1.5e-4 * float(sensitivity[beta_mask].mean())   # CASSOULET scale

    def gradient(self, x):
        # R(x) = sum sqrt(|D x|^2 + eps^2), D = forward differences (zero at the far edge); grad = -div(D x / n)
        xp = self.xp
        d = [xp.diff(x, axis=a, append=x.take([-1], axis=a)) for a in range(3)]
        n = xp.sqrt(sum(v * v for v in d) + self.eps ** 2)
        g = xp.zeros_like(x)
        for a, v in enumerate(d):
            p = v / n
            p[(slice(None),) * a + (slice(-1, None),)] = 0
            g -= xp.diff(p, axis=a, prepend=xp.zeros_like(p.take([0], axis=a)))
        return g

image, info = cp.BSREM(system, prior=TotalVariation(5), **cp.presets.recon(scanner))(scan)
```

`cp.Quadratic` in `cassoulet_pet/priors.py` is a complete 20-line example; `cp.RDP` is the validated penalty.

## Watching iterations

```python
frames = []
recon = cp.BSREM(system, prior=cp.RDP(40), **cp.presets.recon(scanner))
image, info = recon(scan, callback=lambda phase, k, x: frames.append(system.to_numpy(x)) if k % 5 == 0 else None)
```

## Adding a scanner

Copy `src/cassoulet_pet/scanners/dmi_5r.json`, change the geometry, TOF and physics blocks, and load it with
`cp.load_scanner("my_scanner.json")`. Each field and its source for the bundled scanners is listed in
[Scanner models](scanners.md). Fit the residual blur to the scanner's published NEMA resolution before
comparing with measurements.

## Lower level

`PETSystem`, `simulate_scan`, `bsrem` and `osem` remain public for full control over chunking, attenuation used
for correction (`mu_recon`) or the update itself.
