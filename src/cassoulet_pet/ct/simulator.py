"""DMI-like CT simulator (slice-by-slice fan beam, polychromatic, GPU).

Requires: CuPy with a CUDA GPU, ASTRA Toolbox (CUDA build), SpekPy and xraylib
(``pip install cassoulet-pet[ct]``; ASTRA from conda-forge ``astra-toolbox``).

Model:
  * Geometry: fan beam, source-isocentre 541 mm, source-detector 949.147 mm, 888 channels over a 500 mm FOV,
    984 views/rotation (layout assumed), as an equivalent flat ``fanflat`` detector; slice-by-slice 2D.
  * Spectrum: SpekPy 120 kVp, 12 deg anode, Al filtration solved to a target central HVL; body bowtie as an
    Al-equivalent thickness profile (assumed shape).
  * Materials: either prescribed HU per label (3 basis materials scaled to the target HU at E_eff) or
    "material mode" where every label names a reference tissue (``materials.py``) and CT numbers follow from
    composition x density x spectrum.
  * Physics: polychromatic Beer-Lambert per energy bin, energy-integrating detector, quantum noise from the
    per-slice tube current, electronic noise, channel blur; optional Gaussian-random-field tissue texture.
  * Lesions: optional projection-domain spherical lesion (anti-aliased, energy-resolved contrast).
  * Recon: per-channel water beam-hardening correction, FBP (ASTRA FBP_CUDA), optional ASiR-like PWLS blend;
    HU = 1000 (mu / mu_water(E_eff) - 1). No scatter, no vendor kernel.
"""

import time

import numpy as np
from scipy import ndimage

from .materials import materials_json


def simulate_ct(
    labels, cortex, affine, label_table, acq, params=None, texture=None, materials=None
):
    """Simulate a CT acquisition of a labelled phantom and reconstruct it.

    labels : int array (x, y, z) of structure labels; 0 = outside air
    cortex : bool array, cortical shell of bones (bone labels use ``target_hu_cortex`` / cortical bone there)
    affine : 4x4 voxel-to-mm affine (axis-aligned)
    label_table : {label: {"name", "group", "target_hu" [, "target_hu_cortex"]}} or, in material mode,
                  {label: {"name", "group", "material"}} for every label > 0
    acq : {"per_slice": [{"z": mm, "mA": tube current}, ...]}
    params : simulation options (n_channels, n_views, E_eff_keV, hvl_mm_al, bowtie_R_mm, bowtie_beta_mm_al,
             photons_per_mAs_ray, electronic_noise_quanta, channel_blur_sigma, rotation_s, upsample, filter,
             recon_mode ("fbp_blend" | "asir_pwls"), asir_alpha, pwls_iters, seed, slices, lesion, ...)
    texture : optional {"corr_mm", "classes"|"structures"} texture statistics
    materials : optional {name: {"density", "composition"}}; default: bundled reference tissues

    Returns (sim_hu int16, truth_hu int16, report dict).
    """
    import astra
    import cupy as cp
    import spekpy
    import xraylib

    prm = dict(params or {})
    SOD, SDD = 541.0, 949.147
    NDET, NVIEW = prm.get("n_channels", 888), prm.get("n_views", 984)
    E_EFF = prm.get("E_eff_keV", 68.0)
    rng = np.random.default_rng(prm.get("seed", 20261014))

    # ---------------- spectrum ----------------
    E = np.arange(15, 121, 2.0)

    def spectrum(al_mm):
        s = spekpy.Spek(kvp=120, th=12, dk=2.0)
        s.filter("Al", al_mm)
        k, phi = s.get_spectrum(edges=False)
        return np.interp(E, k, phi, left=0, right=0), s

    def mu_rho(name, e):  # cm^2/g
        if name == "Al":
            return np.array([xraylib.CS_Total(13, x) for x in e])
        return np.array([xraylib.CS_Total_CP(name, x) for x in e])

    NIST = xraylib.GetCompoundDataNISTList()

    def nist(*keys):
        for n in NIST:
            if all(k.lower() in n.lower() for k in keys):
                return n
        raise KeyError(keys)

    MAT = {
        "adipose": nist("adipose"),
        "soft": nist("tissue", "soft", "icrp"),
        "bone": nist("bone", "cortical"),
        "water": nist("water", "liquid"),
    }
    RHO0 = {k: xraylib.GetCompoundDataNISTByName(v)["density"] for k, v in MAT.items()}
    MU = {k: mu_rho(v, E) for k, v in MAT.items()}  # mass attenuation per bin
    MUE = {k: float(mu_rho(v, [E_EFF])[0]) for k, v in MAT.items()}  # at E_eff
    MU_AL = mu_rho("Al", E)
    mu_w_eff = MUE["water"] * 1.0 / 10.0  # 1/mm

    # solve Al filtration for target HVL (central ray, before bowtie)
    target_hvl = prm.get("hvl_mm_al", 7.0)
    lo, hi = 0.5, 15.0
    for _ in range(30):
        mid = (lo + hi) / 2
        _, s = spectrum(mid)
        h = s.get_hvl1()
        lo, hi = (mid, hi) if h < target_hvl else (lo, mid)
    AL = (lo + hi) / 2
    S, s = spectrum(AL)
    S = S / S.sum()  # photon fraction per bin

    # ---------------- geometry ----------------
    gmax = np.arcsin(250.0 / SOD)
    pitch = 2 * SDD * np.tan(gmax) / NDET
    u = (np.arange(NDET) - (NDET - 1) / 2) * pitch  # flat detector coordinate
    gam = np.arctan(u / SDD)
    xiso = SOD * np.sin(gam)  # ray distance from iso
    R, beta = prm.get("bowtie_R_mm", 180.0), prm.get("bowtie_beta_mm_al", 20.0)
    bowtie = beta * (
        1 - np.sqrt(np.clip(1 - (np.minimum(np.abs(xiso), R) / R) ** 2, 0, 1))
    )  # mm Al
    angles = np.linspace(0, 2 * np.pi, NVIEW, endpoint=False)
    pg = astra.create_proj_geom("fanflat", pitch, NDET, angles, SOD, SDD - SOD)

    # air signal and water BHC tables (per channel)
    att_bt = np.exp(-np.outer(bowtie / 10.0, MU_AL * 2.70))  # (NDET, nE)
    S0 = (att_bt * S * E).sum(1)  # energy-integrated air signal
    Lw = np.linspace(0, 600, 601)  # mm water
    pw = -np.log(
        (
            att_bt[:, None, :]
            * S
            * E
            * np.exp(-np.outer(Lw / 10.0, MU["water"] * RHO0["water"]))[None]
        ).sum(2)
        / S0[:, None]
    )

    def bhc(p):  # p (views, NDET) -> water-equivalent mu*L at E_eff (unitless)
        out = np.empty_like(p)
        for c in range(NDET):
            out[:, c] = np.interp(p[:, c], pw[c], Lw) * mu_w_eff
        return out

    # ---------------- phantom materials ----------------
    lab = np.asarray(labels, dtype=np.int32)
    cor = np.asarray(cortex, dtype=bool)
    # Tissue texture: Gaussian random field (corr_mm) scaled per structure to the SD in texture.json
    # (statistics from the real CT, made locally by make_texture.py). Generated here on the GPU.
    TEX = texture is not None and prm.get("texture", True)
    tex = None
    if TEX:
        import cupyx.scipy.ndimage as cnd

        tj = texture
        sp_ = [abs(float(x)) for x in np.diag(affine)[:3]]
        g = cp.random.RandomState(prm.get("texture_seed", 20261014)).standard_normal(
            cor.shape, dtype=cp.float32
        )
        g = cnd.gaussian_filter(g, [tj["corr_mm"] / s for s in sp_])
        g /= g.std()
        sdv = np.zeros(int(lab.max()) + 1, np.float32)
        for k_, v_ in label_table.items():
            if "classes" in tj and v_.get("material") in tj["classes"]:
                sdv[int(k_)] = tj["classes"][v_["material"]]
            elif v_["name"] in tj.get("structures", {}):
                sdv[int(k_)] = tj["structures"][v_["name"]]["texture_sd"]
        labg = cp.asarray(lab)
        tex = cp.asnumpy(g * cp.asarray(sdv)[labg])
        del g, labg
    tab = {int(k): v for k, v in label_table.items()}
    aff = np.asarray(affine, dtype=float)
    nz = lab.shape[2]
    zs = aff[2, 3] + aff[2, 2] * np.arange(nz)
    mA = np.interp(zs, [r["z"] for r in acq["per_slice"]], [r["mA"] for r in acq["per_slice"]])

    def comp(hu, base):
        """Densities (g/cc) of basis materials giving `hu` at E_eff. base: adipose|soft|bone_mix."""
        mu_t = (1 + hu / 1000.0) * MUE["water"] * RHO0["water"]  # 1/cm
        if base == "adipose":
            return {"adipose": mu_t / MUE["adipose"]}
        if base == "soft":
            return {"soft": max(mu_t, 0) / MUE["soft"]}
        # bone mixture: soft tissue at nominal density + cortical bone fraction f
        ms, mb = MUE["soft"] * RHO0["soft"], MUE["bone"] * RHO0["bone"]
        f = np.clip((mu_t - ms) / (mb - ms), 0, 1)
        return {"soft": (1 - f) * RHO0["soft"], "bone": f * RHO0["bone"]}

    NLAB = lab.max() + 1
    dens = {b: np.zeros(NLAB, np.float32) for b in ("adipose", "soft", "bone")}
    dens_cx = {b: np.zeros(NLAB, np.float32) for b in ("adipose", "soft", "bone")}
    truth = np.zeros(NLAB, np.float32)
    truth_cx = np.zeros(NLAB, np.float32)
    for k, t in tab.items():
        if k == 0:
            truth[k] = -1000
            continue
        if "material" in t:
            continue  # material mode handled below
        hu = t["target_hu"]
        g = t["group"]
        base = (
            "adipose"
            if t["name"] in ("fat_remainder", "body_remainder")
            else ("bone_mix" if g == "Bones" else "soft")
        )
        for b, rho in comp(hu, base).items():
            dens[b][k] = rho
        truth[k] = hu
        if g == "Bones":
            hc = t.get("target_hu_cortex", 800.0)
            truth_cx[k] = hc
            for b, rho in comp(hc, "bone_mix").items():
                dens_cx[b][k] = rho

    # ---------------- material mode (generalized / population simulator) ----------------
    # If every label carries "material" (materials_db.py: reference composition + density), CT numbers
    # are NOT prescribed: each material is projected separately and its energy-dependent attenuation
    # comes from its elemental composition (xraylib). Bone labels use the cortex mask -> cortical_bone.
    MATMODE = all("material" in t for k, t in tab.items() if k > 0)
    BASES = ("adipose", "soft", "bone")
    if MATMODE:
        MDB = materials if materials is not None else materials_json()

        def mass_atten(comp, e):
            return np.array(
                [
                    sum(
                        w / 100.0 * xraylib.CS_Total(xraylib.SymbolToAtomicNumber(el), x)
                        for el, w in comp.items()
                    )
                    for x in e
                ]
            )

        used = sorted({t["material"] for k, t in tab.items() if k > 0} | {"cortical_bone"})
        BASES = tuple(used)
        MU = {**MU, **{m: mass_atten(MDB[m]["composition"], E) for m in used}}
        MUE = {**MUE, **{m: float(mass_atten(MDB[m]["composition"], [E_EFF])[0]) for m in used}}
        RHO0 = {**RHO0, **{m: MDB[m]["density"] for m in used}}
        HUm = {
            m: 1000 * (RHO0[m] * MUE[m] / (MUE["water"] * RHO0["water"]) - 1) for m in used
        }  # nominal HU at E_eff
        dens = {m: np.zeros(NLAB, np.float32) for m in used}
        dens_cx = {m: np.zeros(NLAB, np.float32) for m in used}
        texscale = {m: np.zeros(NLAB, np.float32) for m in used}
        for k, t in tab.items():
            if k == 0:
                truth[k] = -1000
                continue
            m = t["material"]
            dens[m][k] = RHO0[m]
            truth[k] = HUm[m]
            texscale[m][k] = RHO0[m] / (1000 + HUm[m])
            if t["group"] == "Bones":
                dens_cx["cortical_bone"][k] = RHO0["cortical_bone"]
                truth_cx[k] = HUm["cortical_bone"]
            else:
                dens_cx[m][k] = RHO0[m]
                truth_cx[k] = HUm[m]
        print(
            "MATERIAL MODE nominal HU at E_eff:", {m: round(v) for m, v in HUm.items()}, flush=True
        )

    # ---------------- simulate ----------------
    UP = prm.get("upsample", 2)
    n0 = lab.shape[0]
    fov = float(
        n0 * abs(aff[0, 0])
    )  # reconstruction FOV from the phantom grid (500 mm for DMI DICOM grids)
    vg_hi = astra.create_vol_geom(n0 * UP, n0 * UP, -fov / 2, fov / 2, -fov / 2, fov / 2)
    vg = astra.create_vol_geom(n0, n0, -fov / 2, fov / 2, -fov / 2, fov / 2)
    pid_hi = astra.create_projector("cuda", pg, vg_hi)
    pid_lo = astra.create_projector("cuda", pg, vg)
    RECON = prm.get("recon_mode", "fbp_blend")
    if RECON == "asir_pwls":
        # ASiR-like statistical IR: PWLS with edge-preserving Huber penalty, initialised from FBP, then
        # blended with FBP by the ASiR percentage (GE ASiR-V % = IR fraction). Weights = 1/var(log signal).
        NIT = prm.get("pwls_iters", 8)
        BREL = prm.get("pwls_beta_rel", 0.3)
        DELTA = prm.get("pwls_delta_hu", 20.0) / 1000 * mu_w_eff
        fovmask = (
            np.hypot(
                *np.meshgrid(
                    (np.arange(n0) - (n0 - 1) / 2) * fov / n0,
                    (np.arange(n0) - (n0 - 1) / 2) * fov / n0,
                    indexing="ij",
                )
            )
            < fov / 2
        ).astype(np.float32)

        def Afw(x):
            i, s = astra.create_sino(np.ascontiguousarray(x.T, dtype=np.float32), pid_lo)
            astra.data2d.delete(i)
            return s

        def Abk(y):
            i, v = astra.create_backprojection(np.ascontiguousarray(y, dtype=np.float32), pid_lo)
            astra.data2d.delete(i)
            return v.T

        A1 = Afw(fovmask)

        def huber_grad(x):
            g = np.zeros_like(x)
            for ax in (0, 1):
                d = np.diff(x, axis=ax)
                psi = np.clip(d, -DELTA, DELTA)
                pad = [(0, 0), (0, 0)]
                pad[ax] = (1, 0)
                g += np.pad(psi, pad)
                pad[ax] = (0, 1)
                g -= np.pad(psi, pad)  # d/dx_{i+1} = +psi, d/dx_i = -psi
            return g

        def pwls(x0, p, w):
            D = Abk(w * A1)
            bet = BREL * float(D[fovmask > 0].mean())
            x = x0.copy()
            for _ in range(NIT):
                r = Afw(x) - p
                x = x - (Abk(w * r) + bet * huber_grad(x)) / (D + bet * 8 + 1e-12)
                x = np.maximum(x, 0) * fovmask
            return x

    k_ph = prm.get("photons_per_mAs_ray", 2.1e7)  # calibrated against real noise
    sig_e = prm.get("electronic_noise_quanta", 10.0)
    blur = prm.get("channel_blur_sigma", 0.6)
    t_view = (
        prm.get("rotation_s", 0.6) / NVIEW
    )  # rotation time from protocol (DMI 0.6 s, Omni Legend 0.5 s)
    sim = np.zeros(lab.shape, np.int16)
    tru = np.zeros(lab.shape, np.int16)
    MUg = {b: cp.asarray(MU[b], dtype=cp.float32) for b in BASES}
    att_bt_g = cp.asarray(att_bt, dtype=cp.float32)
    SEg = cp.asarray(S * E, dtype=cp.float32)
    SE2g = cp.asarray(S * E**2, dtype=cp.float32)
    t0 = time.time()
    ZS = prm.get("slices") or list(range(nz))  # subset for tuning sweeps
    LES = prm.get("lesion")
    if LES:
        # Projection-domain lesion insertion: anti-aliased sphere (4x4 in-plane sub-samples, 5 sub-slices over the
        # slice thickness) projected separately; energy-resolved attenuation difference (lesion - organ) added to tau.
        ci, cj, ck = LES["centre_index"]
        RL = LES["diameter_mm"] / 2
        om = LES["organ_material"]
        hu_org = HUm[om] if MATMODE else 0.0
        dmu_E = (
            RHO0[om] * MU[om] * (LES["contrast_hu"] / (1000.0 + hu_org))
        )  # 1/cm per unit chord (cm), per energy
        dmu_g = cp.asarray(dmu_E, dtype=cp.float32)
        dx = abs(float(aff[0, 0]))
        dzs = abs(float(aff[2, 2]))
        zc_mm = ck * dzs
        SS = 4

        def lesion_frac(z, up):
            n = n0 * up
            h = dx / up
            g = (np.arange(n * SS) + 0.5) / SS * h  # sub-sample centres (mm), index space
            X, Y = np.meshgrid(g, g, indexing="ij")
            cx, cy = (ci + 0.5) * dx, (cj + 0.5) * dx
            acc = np.zeros((n, n), np.float32)
            for s in np.linspace(-0.4, 0.4, 5):
                dz = (z + 0.5 + s) * dzs - (zc_mm + 0.5 * dzs)
                if abs(dz) >= RL:
                    continue
                r = np.sqrt(RL**2 - dz**2)
                inside = ((X - cx) ** 2 + (Y - cy) ** 2 <= r**2).astype(np.float32)
                acc += inside.reshape(n, SS, n, SS).mean((1, 3)) / 5
            return acc

        print("LESION", LES, "nominal organ HU", round(hu_org, 1), flush=True)
    D_TEX = MUE["water"] * RHO0["water"] / 1000.0 / MUE["soft"]  # g/cc of soft tissue per +1 HU
    for z in ZS:
        L = lab[:, :, z]
        X = cor[:, :, z]
        th = np.where(X, truth_cx[L], truth[L])
        if TEX:
            th = th + tex[:, :, z]
        tru[:, :, z] = th
        if (L == 0).all():
            sim[:, :, z] = -1000
            continue
        # line integrals (g/cm^2) per basis
        P = {}
        for b in BASES:
            img = np.where(X, dens_cx[b][L], dens[b][L]).astype(np.float32)
            if TEX and MATMODE:
                img = img + (tex[:, :, z] * texscale[b][L]).astype(np.float32) * (img > 0)
            elif TEX and b == "soft":
                img = img + (tex[:, :, z] * D_TEX).astype(np.float32) * (L > 0)
            if not img.any():
                P[b] = 0.0
                continue
            img = np.kron(img, np.ones((UP, UP), np.float32))
            sid, sino = astra.create_sino(img.T.copy(), pid_hi)  # ASTRA: rows=y, cols=x
            astra.data2d.delete(sid)
            P[b] = sino / 10.0  # mm*g/cc -> g/cm^2
        # polychromatic transmission on the GPU (CuPy): (views, NDET, nE)
        tau = 0
        for b in P:
            if not np.isscalar(P[b]):
                tau = tau + cp.asarray(P[b], dtype=cp.float32)[:, :, None] * MUg[b][None, None, :]
        if LES and abs(z - ck) * abs(float(aff[2, 2])) <= RL + abs(float(aff[2, 2])):
            fr = lesion_frac(z, UP)
            if fr.any():
                sid_l, sino_l = astra.create_sino(np.ascontiguousarray(fr.T), pid_hi)
                astra.data2d.delete(sid_l)
                tau = (
                    tau
                    + cp.asarray(sino_l / 10.0, dtype=cp.float32)[:, :, None] * dmu_g[None, None, :]
                )  # chord mm -> cm
                frn = lesion_frac(z, 1)
                tru[:, :, z] = np.where(frn > 0.5, tru[:, :, z] + LES["contrast_hu"], tru[:, :, z])
        tr = cp.exp(-tau) * att_bt_g[None]  # include bowtie
        N = k_ph * mA[z] * t_view  # photons per ray (air, centre)
        sig = cp.asnumpy((tr * SEg).sum(2)).astype(
            np.float64
        )  # mean energy-integrated (per photon)
        var = (
            cp.asnumpy((tr * SE2g).sum(2)).astype(np.float64) / N + (sig_e * (E * S).sum() / N) ** 2
        )
        del tau, tr
        noisy = sig + np.sqrt(var) * rng.standard_normal(sig.shape)
        p = -np.log(np.clip(noisy, 1e-9, None) / S0[None])
        p = ndimage.gaussian_filter1d(p, blur, axis=1) if blur > 0 else p
        pc = bhc(p) / 1.0  # mu*L (unitless); L in mm units below
        sid = astra.data2d.create("-sino", pg, pc.astype(np.float32))
        rid = astra.data2d.create("-vol", vg)
        cfg = astra.astra_dict("FBP_CUDA")
        cfg.update(
            ProjectionDataId=sid,
            ReconstructionDataId=rid,
            option={
                "FilterType": prm.get("filter", "shepp-logan"),
                **({"FilterD": prm["filter_d"]} if "filter_d" in prm else {}),
            },
        )
        aid = astra.algorithm.create(cfg)
        astra.algorithm.run(aid)
        mu = astra.data2d.get(rid).T  # 1/mm
        a, sg = prm.get("asir_alpha", 0.0), prm.get(
            "asir_sigma_px", 0.0
        )  # ASiR-like blend: coarser grain
        if RECON == "asir_pwls" and a > 0:
            w = sig**2 / np.maximum(var, 1e-30)
            w = (w / w.mean()).astype(np.float32)  # inverse variance of log data
            ir = pwls(mu.astype(np.float32), pc.astype(np.float32), w)
            mu = (1 - a) * mu + a * ir
        elif a > 0 and sg > 0:
            mu = (1 - a) * mu + a * ndimage.gaussian_filter(mu, sg)
        astra.algorithm.delete(aid)
        astra.data2d.delete([sid, rid])
        sim[:, :, z] = np.clip(1000 * (mu / mu_w_eff - 1), -1024, 3071).astype(np.int16)
        if z % 25 == 0:
            print(f"slice {z}/{nz}  {time.time()-t0:.0f}s", flush=True)

    rep = dict(
        model="CASSOULET DMI-like CT simulator",
        astra=astra.__version__,
        spekpy=getattr(spekpy, "__version__", "?"),
        params=prm,
        al_filtration_mm=AL,
        hvl_central_mm_al=s.get_hvl1(),
        mean_energy_keV=float((S * E).sum()),
        channels=NDET,
        views=NVIEW,
        detector_pitch_flat_mm=pitch,
        fan_angle_deg=float(np.degrees(2 * gmax)),
        E_eff_keV=E_EFF,
        material_mode=MATMODE,
        nominal_hu=(HUm if MATMODE else None),
        mu_water_eff_per_mm=mu_w_eff,
        basis_materials=MAT,
        seconds=time.time() - t0,
        slices=nz,
        mA_range=[float(mA.min()), float(mA.max())],
    )
    return sim, tru, rep
