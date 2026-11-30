"""Count-conditioned PET acquisition: trues (with DOI/parallax and acquisition blur), single scatter, randoms
and Poisson noise on a sampled set of crystal pairs.

Count totals are imposed from a budget (prompts, delays, scatter fraction), typically taken from a measured
acquisition header. The simulator therefore does not predict absolute sensitivity; quantitation is relative to
the known activity map.
"""

import hashlib
from dataclasses import dataclass, field
from types import SimpleNamespace

from ..physics import scatter as st


@dataclass
class CountBudget:
    prompts: float
    delays: float
    scatter_fraction: float  # scatter / (prompts - delays)

    @classmethod
    def from_rates(cls, prompt_rate_cps, duration_s, randoms_fraction=0.2, scatter_fraction=0.3):
        """Budget for an acquisition of ``duration_s`` seconds at a constant prompt rate.

        Counts scale linearly with time, so relative noise scales as 1 / sqrt(duration_s).
        """
        prompts = float(prompt_rate_cps) * float(duration_s)
        return cls(prompts, prompts * randoms_fraction, scatter_fraction)

    def scaled(self, factor):
        """Same scan with all counts multiplied by ``factor`` (e.g. a shorter frame or lower dose)."""
        return CountBudget(self.prompts * factor, self.delays * factor, self.scatter_fraction)

    def check(self):
        if not (0 <= self.delays < self.prompts and 0 <= self.scatter_fraction < 1):
            raise ValueError("invalid count budget")


@dataclass
class ScanData:
    """Simulated measurement on the system's sampled LORs (backend arrays)."""

    counts: object  # (n_lors, n_tof_bins) Poisson prompts
    background: object  # (n_lors, n_tof_bins) expected scatter + randoms
    weights: (
        object  # (n_lors,) attenuation x normalisation x count scale (counts per unit activity)
    )
    qc: dict = field(default_factory=dict)


def tof_sign(system):
    """Projector TOF axis convention (+1 or -1) needed by the TOF scatter model."""
    pp, o, v = system.pp, system.origin, system.vox
    fwd_tof = lambda a, b, x: pp.joseph3d_fwd_tof_sino(
        a, b, x, o, v, system.width, system.sig, system.offset, 4.0, system.nb
    )
    return st.tof_sign_probe(system.xp, fwd_tof, o, v, system.shape, system.width, system.nb)


def expected_trues(system, activity, mu):
    """Noise-free trues shape on every LOR: acquisition blur, DOI sub-LORs, attenuation, detector response."""
    xp = system.xp
    act = system.acquisition_blur(activity)
    y = xp.empty((system.n_lors, system.nb), "f4")
    for sl in system.chunks():
        y[sl] = system.forward_data(act, mu, sl) * system.response[sl, None]
    return y


def scatter_and_randoms(system, activity, mu, sign=None, log=None):
    """Unscaled single-scatter (Watson SSS, TOF-resolved when the scanner has TOF) and singles-product randoms."""
    xp, P, G = system.xp, system.P["sss"], system.g
    log = log or (lambda *_: None)
    grid = st.CoarseGrid(xp, G, P["coarse_transaxial"], P["coarse_axial"])
    fwd = lambda a, b, x: system.pp.joseph3d_fwd(a, b, x, system.origin, system.vox)
    nc = G["crystals_per_row"]
    ca, ra = system.ids_a % nc, system.ids_a // nc
    cb, rb = system.ids_b % nc, system.ids_b // nc
    if system.tof:
        tofb = st.TOFBins(
            system.nb, system.width, float(system.sig[0]), P["fine_tau_mm"], half_range_mm=800.0
        )
        sign = tof_sign(system) if sign is None else sign
        res = st.sss_coarse(
            xp, fwd, grid, activity, mu, system.origin, system.vox, P, tofb, sign=sign, log=log
        )
        table = st.full_table(xp, grid, res)
    else:
        res = st.sss_coarse(
            xp,
            fwd,
            grid,
            activity,
            mu,
            system.origin,
            system.vox,
            P,
            SimpleNamespace(nf=1, n_bins=1),
            with_tof=False,
            log=log,
        )
        table = xp.zeros((grid.nd, grid.nd, 1), dtype="f4")
        pa, pb = res["pairs"]
        table[pa, pb, 0] = res["nontof_all"]
        table[pb, pa, 0] = res["nontof_all"]
    sc = (
        st.interpolate(xp, grid, table, ca, ra, cb, rb).reshape(system.n_lors, -1)
        * system.efficiency[:, None]
    )
    s_coarse = st.singles_coarse(xp, fwd, grid, activity, mu, system.origin, system.vox, P)
    rd = (
        st.singles_per_crystal(xp, grid, s_coarse, ca, ra)
        * st.singles_per_crystal(xp, grid, s_coarse, cb, rb)
        * system.efficiency
    )
    return sc, rd, res["audit"]


def simulate_scan(system, activity, mu_data, mu_recon, budget, seed, log=None, scatter=True, randoms=True):
    """Simulate one static acquisition.

    Parameters
    ----------
    activity : activity map on the system grid (any unit; images are reconstructed in the same unit)
    mu_data : 511 keV attenuation map (1/mm) used to generate the data
    mu_recon : attenuation map (1/mm) used for attenuation correction and scatter estimation (e.g. from CT)
    budget : CountBudget with the prompts, delays and scatter fraction to impose
    seed : Poisson noise seed
    scatter, randoms : set False to omit that component (its share of the budget is then dropped, and the
        trues keep their budgeted count); defaults reproduce the validated simulation exactly
    """
    budget.check()
    xp = system.xp
    activity = xp.asarray(activity, dtype="f4")
    mu_data = xp.asarray(mu_data, dtype="f4")
    mu_recon = xp.asarray(mu_recon, dtype="f4")
    sign = tof_sign(system) if system.tof else None

    y_true = expected_trues(system, activity, mu_data)
    atten = xp.empty(system.n_lors, "f4")
    for sl in system.chunks():
        atten[sl] = xp.exp(-system.fwd(mu_recon, sl, tof=False).reshape(-1))

    sc, rd, audit = scatter_and_randoms(system, activity, mu_recon, sign=sign, log=log)
    prompts, delays, sf = budget.prompts, budget.delays, budget.scatter_fraction
    scatter_cts = sf * (prompts - delays)
    true_cts = prompts - delays - scatter_cts
    sum_t = float(xp.sum(y_true, dtype="f8"))
    sum_s = float(xp.sum(sc, dtype="f8"))
    sum_r = float(xp.sum(rd, dtype="f8"))
    c_t, c_s, c_r = true_cts / sum_t, scatter_cts / sum_s, delays / sum_r
    if not scatter:
        c_s = 0.0
    if not randoms:
        c_r = 0.0
    y_true *= c_t
    sc *= c_s
    bg = sc
    bg += (rd * c_r / system.nb)[:, None]
    del sc
    weights = (atten * system.efficiency * c_t).astype("f4")

    rng = xp.random.RandomState(seed)
    y = xp.empty((system.n_lors, system.nb), "f4")
    for sl in system.chunks():
        y[sl] = rng.poisson(y_true[sl] + bg[sl]).astype("f4")
    del y_true
    qc = dict(
        seed=seed,
        tof_sign=sign,
        scatter=scatter,
        randoms=randoms,
        realized_prompts=float(xp.sum(y, dtype="f8")),
        expected_prompts=prompts,
        absolute_single_scatter_fraction=sum_s / (sum_s + audit["eps511"] ** 2 * sum_t),
        counts_sha256=hashlib.sha256(system.bk.asnumpy(y).tobytes()).hexdigest(),
    )
    return ScanData(y, bg, weights, qc)


def project(system, image, mu=None, tof=None):
    """Noise-free forward projection of an image on the reconstruction LORs (optionally attenuated).

    Returns (n_lors, n_tof_bins), or (n_lors,) for tof=False on a TOF scanner.
    """
    xp = system.xp
    image = xp.asarray(image, dtype="f4")
    out = None
    for sl in system.chunks():
        p = system.fwd(image, sl, tof=tof)
        if mu is not None:
            a = xp.exp(-system.fwd(xp.asarray(mu, dtype="f4"), sl, tof=False).reshape(-1))
            p = p * (a[:, None] if p.ndim == 2 else a)
        out = p if out is None else xp.concatenate([out, p])
    return out
