# Data model

This page defines the expected PET data that CASSOULET generates, term by term. Units: lengths in mm,
attenuation in mm⁻¹, energies in keV, times in ps or ns as stated, activity in any unit (the reconstruction
returns the same unit).

## Lines of response

A scanner has $N_d$ crystals indexed $a = r\,N_c + c$ (row $r$, crystal $c$ in the row). The data are
defined on a set $\mathcal{L}$ of crystal pairs $i = (a_i, b_i)$, drawn uniformly at random
(`sample_lors`). The bundled studies use $|\mathcal{L}| = 3\times10^{6}$ (about 0.2 % of the
$\sim\!1.2\times10^{9}$ DMI pairs). Counts are imposed as totals (see below), so $|\mathcal{L}|$ sets the
sampling density of the data, not the count level. Each pair carries $n_t$ TOF bins ($n_t = 1$ without TOF).

Acquisition modes restrict the ring difference $\Delta r = |r_{a} - r_{b}|$:
3D, all $\Delta r$; 2.5D, $\Delta r \le \Delta r_{\max}$; 2D, $\Delta r = 0$.

## Expected prompts

For pair $i$ and TOF bin $t$:

$$
\bar y_{i t} \;=\; c_T\, \varepsilon_i\, A_i \sum_{k=1}^{9} w_{ik}\, \big[\,P_{ikt}\,(\mathcal{B} x)\,\big]
\;+\; c_S\, s_{i t} \;+\; c_R\, r_i / n_t ,
\qquad y_{it} \sim \mathrm{Poisson}(\bar y_{it}).
$$

| Symbol | Meaning | Implementation |
|---|---|---|
| $x$ | Activity map on the image grid | input |
| $\mathcal{B}$ | Shift-invariant blur: positron range, then non-collinearity and residual detector blur | `physics.detector.acquisition_blur` |
| $P_{ikt}$ | Joseph line integral along DOI sub-LOR $k$, weighted by the TOF kernel of bin $t$ | parallelproj `joseph3d_fwd(_tof_sino)` |
| $w_{ik}$ | DOI weight of sub-LOR $k$ (3 × 3 depth quadrature) | `physics.detector.doi_sub_lors` |
| $A_i$ | Attenuation factor $\exp(-\int_i \mu\,\mathrm{d}\ell)$ at 511 keV | `PETSystem.fwd(mu)` |
| $\varepsilon_i$ | Pair efficiency (detector response pattern) | `physics.normalization.pair_efficiency` |
| $s_{it}$ | Single scatter, TOF-resolved for TOF scanners | `physics.scatter.sss_coarse` |
| $r_i$ | Randoms shape, product of crystal singles | `physics.scatter.singles_per_crystal` |
| $c_T, c_S, c_R$ | Count scales fixed by the acquisition budget | `simulation.scan.simulate_scan` |

### Detector blur $\mathcal{B}$

- **Positron range.** F-18 in water, Levin and Hoffman amplitude form
  $p(x) \propto C e^{-k_1|x|} + (1-C) e^{-k_2|x|}$ with $C = 0.516$, $k_1 = 37.9$ mm⁻¹, $k_2 = 3.10$ mm⁻¹.
  It is applied separably and integrated over each voxel so the narrow core is not aliased. It gives FWHM 0.10 mm
  and FWTM 1.02 mm (published FWTM 1.0 mm).
- **Non-collinearity.** 0.5° FWHM, i.e. $0.0022\,D$ at the centre ($D$ = ring diameter): 1.67 mm for the DMI
  and 1.63 mm for the Omni Legend.
- **Residual detector blur.** A Gaussian added in quadrature. It is fitted so that the full model reproduces
  published NEMA NU 2 resolution at 1 cm (DMI: 3.0, 3.0, 3.13 mm). For the Omni Legend it is a provisional
  effective value (3.35, 3.53, 3.22 mm) from published on-axis widths minus non-collinearity.

$\mathcal{B}$ is applied in image space before projection, so it is shift invariant. The model under-predicts
the measured off-axis degradation of the DMI at 10 cm (radial −0.42, tangential −0.30, axial −1.5 mm).

### Depth of interaction

Each crystal pair is split into $3 \times 3$ sub-LORs at Gauss–Legendre depths in the two crystals. The
interaction probability at depth $d$ along the photon direction is $\mu_c e^{-\mu_c d / \cos\theta}$ (crystal
attenuation $\mu_c$, incidence angle $\theta$). Each sub-LOR weight $w_{ik}$ is the exact interval integral of
that density, and the weights are renormalised to the nominal pair efficiency. This produces the parallax
broadening at large radius. Reconstruction uses a single LOR per pair, at the mean depth $\bar d$ of each
crystal (DMI: 8.29 mm), so the data model and the reconstruction model differ.

### Time of flight

Gaussian TOF kernel, FWHM $\Delta t$; bins of width $\delta t$, spatial width $c\,\delta t/2$.
DMI: 29 bins of 169.26 ps (25.37 mm), $\Delta t = 385$ ps (published 382 ps), window 4.909 ns. Omni
Legend 32: non-TOF, window 6.93 ns.

### Scatter

Single-scatter simulation (Watson 2000), with the TOF extension (Watson 2007) for TOF scanners.
- **Scatter points:** stratified over voxels with $\mu > 0.004$ mm⁻¹, one per 20 mm cell.
- **Detector grid:** a coarse grid of 68 × 9 detectors (DMI) or 66 × 9 (Omni) per detector ring, interpolated to the sampled LORs.
- **Cross-section:** Klein–Nishina, with the detection probability inside the energy window for the given energy resolution:

| | Energy window | Energy resolution (FWHM) |
|---|---|---|
| DMI | 425–650 keV | 9.4 % |
| Omni Legend | 435–580 keV | 9.8 % |

Only single scatter is modelled. Multiple scatter enters through the total scatter count only.

### Randoms

$r_i = S_{a_i} S_{b_i}\,\varepsilon_i$, where $S_a$ is the singles rate of crystal $a$ estimated from the
activity and attenuation maps. Randoms are uniform over the coincidence window, hence $r_i/n_t$ per TOF bin.

### Count budget

Given prompts $N_P$, delays $N_D$ and scatter fraction $\mathrm{SF}$ (from DICOM headers, e.g. GE
`0009,1071`, `0009,1072`, `0054,1323`), the scales are fixed so that

$$
\sum_{i,t} c_S s_{it} = \mathrm{SF}\,(N_P - N_D),\qquad
\sum_i c_R r_i = N_D,\qquad
\sum_{i,t} c_T(\dots) = (1-\mathrm{SF})(N_P - N_D).
$$

Dead time and pile-up are not simulated separately, because measured totals already include them.
`CountBudget.from_rates(rate, duration)` builds a budget from a rate and a frame time.

## Reconstruction model

The reconstruction uses a simpler system than the one that generated the data:

$$
\bar y_{it} = \varepsilon_i A_i\, [P_{it}\, H x] + b_{it},\qquad b_{it} = c_S s_{it} + c_R r_i/n_t ,
$$

with point endpoints at mean depth, and $H$ a Gaussian image-space PSF of user-chosen FWHM. The additive term
$b$ is the expected scatter + randoms from the simulation. A clinical system has to estimate it, so this
choice is optimistic.

**BSREM** (Ahn and Fessler 2003). The update for subset $m$ of $M$, with sensitivity $S = \sum_m H^T P_m^T \varepsilon A$, is:

$$
x \leftarrow \Big[x + \alpha_n \tfrac{x}{S}\Big(M\,H^T P_m^T \tfrac{y_m}{\bar y_m} - H^T P_m^T\varepsilon A - \beta_{\mathrm{eff}} \nabla R(x)\Big)\Big]_{+}
$$

- **Step size:** $\alpha_n = \alpha_0 / (1 + 0.02\,n)^{0.7}$.
- **Warm-up:** 5 OSEM passes before the penalty is switched on.
- **Prior $R$:** the relative difference prior (Nuyts 2002) over 26 neighbours, with $\gamma = 2$ and $\epsilon = 10^{-5}$.
- **Axial pair weight:** $q_z$, proportional to the slice-mean sensitivity and normalised to a voxel-weighted mean of 1 inside the β mask.

**β scale.** $\beta_{\mathrm{eff}} = \beta \times 1.5\times10^{-4} \times \overline{S}_{\text{mask}}$. This is an
internal empirical scale, not a vendor parameter. Validation values: DMI β = 40, Omni Legend β = 17.5.

**OSEM** uses the same system model with $\beta = 0$.

## What is not modelled

- Multiple scatter as a separate distribution; scatter from outside the field of view.
- Dead time, pile-up and randoms variance reduction.
- Detector block structure in the singles. The pair-efficiency pattern is a smooth periodic model, not a
  measured normalisation.
- Crystal penetration beyond the 3 × 3 DOI quadrature, and inter-crystal scatter.
- Listmode event timing. Data are binned per sampled LOR.

## References

- Levin CS, Hoffman EJ. *Phys Med Biol* 1999;44:781–799.
- Moses WW. *Nucl Instrum Methods A* 2011;648:S236–S240.
- Watson CC. *IEEE Trans Nucl Sci* 2000;47:1587–1594; 2007;54:1679–1686.
- Joseph PM. *IEEE Trans Med Imaging* 1982;1:192–196. Schramm G, Thielemans K. *Front Nucl Med* 2024;3:1324562.
- Ahn S, Fessler JA. *IEEE Trans Med Imaging* 2003;22:613–626.
- Nuyts J et al. *IEEE Trans Nucl Sci* 2002;49:56–60.
- Hsu DFC et al. *J Nucl Med* 2017;58:1511–1518. Pan T et al. *Med Phys* 2019;46:3025–3033.
- Yamagishi S et al. *J Nucl Med* 2023;64:1990–1997.
