#!/usr/bin/env python3
"""Multi-phase Peled-mosaic battery SEI radiolysis physics, dual-regime fluence, and ELNES metrics.

MIT License — original PACE-SEI physics bridge for coupling DTMicroscope (empirical replay)
with unmodified TEM-view (forward physics and cryo-LN2 radiolysis twin).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

E_CHARGE = 1.602176634e-19  # C
M0_C2_KEV = 510.99895  # electron rest energy in keV

# Room-temperature 300 kV critical doses (e-/A^2) anchored to cryo-EM / EELS radiolysis literature:
# - organic alkyl carbonates / PEO-like binders: ~12 e-/A^2 (matches TEM-view UiO-66 conservative bound)
# - Li2CO3 inorganic-carbonate crust: ~35 e-/A^2
# - Li2O inner mosaic nanocrystals: ~180 e-/A^2
# - LiF rocksalt mosaic nanocrystals: ~400 e-/A^2
PHASE_DC300_E_A2: dict[str, float] = {
    "organic": 12.0,
    "li2co3": 35.0,
    "li2o": 180.0,
    "lif": 400.0,
}
DEFAULT_CRYO_PROTECT = 3.0

# Core-loss K-edge windows (eV) for JEOL NEOARM STEM-Bank-26 cubes (234-745.75 eV)
K_EDGE_WINDOWS: dict[str, dict[str, tuple[float, float]]] = {
    "C_K": {"pre": (250.0, 278.0), "post": (283.0, 315.0)},
    "O_K": {"pre": (495.0, 524.0), "post": (530.0, 560.0)},
    "F_K": {"pre": (650.0, 678.0), "post": (684.0, 718.0)},
}


def beta_squared(kv: float) -> float:
    """Relativistic (v/c)^2 at accelerating voltage kv."""
    gamma = 1.0 + float(kv) / M0_C2_KEV
    return 1.0 - 1.0 / (gamma * gamma)


def radiolysis_factor(temp_k: float, cp: float = DEFAULT_CRYO_PROTECT) -> float:
    """Cryo radical-diffusion slowing factor matching TEM-view holder.js."""
    t = float(temp_k)
    s1 = 1.0 / (1.0 + np.exp((t - 170.0) / 22.0))
    s2 = 1.0 / (1.0 + np.exp((t - 35.0) / 8.0))
    f = 1.0 + (cp - 1.0) * s1 + 0.3 * (cp - 1.0) * s2
    if t > 293.0:
        f *= float(np.exp(-(t - 293.0) / 180.0))
    return float(f)


def critical_dose_by_phase(
    kv: float = 200.0,
    temp_k: float = 100.0,
    cp: float = DEFAULT_CRYO_PROTECT,
) -> dict[str, float]:
    """Compute critical dose Dc_p(V, T) in e-/A^2 using Bethe beta^2 and cryo scaling."""
    rel_beta = beta_squared(kv) / beta_squared(300.0)
    cryo = radiolysis_factor(temp_k, cp=cp)
    return {
        phase: round(dc300 * rel_beta * cryo, 4)
        for phase, dc300 in PHASE_DC300_E_A2.items()
    }


def evaluate_phase_ratios(
    dose_e_per_a2: float,
    kv: float = 200.0,
    temp_k: float = 100.0,
    cp: float = DEFAULT_CRYO_PROTECT,
) -> dict[str, Any]:
    """Evaluate D / Dc_p and exponential radiolysis damage fraction q_p = 1 - exp(-D / Dc_p)."""
    dc_map = critical_dose_by_phase(kv=kv, temp_k=temp_k, cp=cp)
    ratios = {p: round(float(dose_e_per_a2) / dc, 4) for p, dc in dc_map.items()}
    damage = {p: round(float(1.0 - np.exp(-float(dose_e_per_a2) / dc)), 4) for p, dc in dc_map.items()}
    return {
        "kV": float(kv),
        "temperature_K": float(temp_k),
        "dose_e_per_a2": round(float(dose_e_per_a2), 4),
        "critical_dose_by_phase_e_per_a2": dc_map,
        "dose_over_critical_by_phase": ratios,
        "damage_fraction_by_phase": damage,
        "limiting_phase": "organic",
        "limiting_dose_over_critical": ratios["organic"],
        "subcritical_organic": ratios["organic"] < 1.0,
    }


@dataclass(frozen=True)
class DoseRegimeReport:
    """Explicit separation of scan-averaged fluence vs. per-pixel local probe fluence."""

    current_pA: float
    dwell_us: float
    pixel_step_a: float
    probe_fwhm_a: float
    sampled_fraction: float
    dwell_fraction: float
    scan_averaged_dose_e_per_a2: float
    local_probe_dose_e_per_a2: float
    electrons_per_sampled_pixel: float

    def to_dict(self) -> dict[str, float]:
        return {
            "current_pA": round(self.current_pA, 4),
            "dwell_us": round(self.dwell_us, 4),
            "pixel_step_a": round(self.pixel_step_a, 4),
            "probe_fwhm_a": round(self.probe_fwhm_a, 4),
            "sampled_fraction": round(self.sampled_fraction, 6),
            "dwell_fraction": round(self.dwell_fraction, 6),
            "scan_averaged_dose_e_per_a2": round(self.scan_averaged_dose_e_per_a2, 4),
            "local_probe_dose_e_per_a2": round(self.local_probe_dose_e_per_a2, 4),
            "electrons_per_sampled_pixel": round(self.electrons_per_sampled_pixel, 2),
        }


def compute_dose_regimes(
    current_pA: float,
    dwell_us: float,
    fov_nm: float,
    scan_n: int,
    sampled_fraction: float = 1.0,
    dwell_fraction: float = 1.0,
    probe_fwhm_a: float = 2.0,
) -> DoseRegimeReport:
    """Compute both TEM-view scan-averaged fluence and single-pixel probe fluence."""
    tau_s = (float(dwell_us) * float(dwell_fraction)) * 1e-6
    current_a = float(current_pA) * 1e-12
    e_per_pos = (current_a * tau_s) / E_CHARGE

    dx_a = (float(fov_nm) * 10.0) / float(scan_n)
    area_pixel_a2 = dx_a * dx_a
    # TEM-view scan-averaged dose scales with sampled pixel fraction over the scanned area.
    scan_avg_dose = (e_per_pos / area_pixel_a2) * float(sampled_fraction)

    # Local probe dose inside the focused STEM probe footprint (1/e^2 or FWHM disk proxy).
    probe_area_a2 = np.pi * (0.5 * float(probe_fwhm_a)) ** 2
    local_probe_dose = e_per_pos / probe_area_a2

    return DoseRegimeReport(
        current_pA=float(current_pA),
        dwell_us=float(dwell_us),
        pixel_step_a=float(dx_a),
        probe_fwhm_a=float(probe_fwhm_a),
        sampled_fraction=float(sampled_fraction),
        dwell_fraction=float(dwell_fraction),
        scan_averaged_dose_e_per_a2=float(scan_avg_dose),
        local_probe_dose_e_per_a2=float(local_probe_dose),
        electrons_per_sampled_pixel=float(e_per_pos),
    )


def validate_acquisition_plan(
    plan_name: str,
    current_pA: float,
    dwell_us: float,
    fov_nm: float,
    scan_n: int,
    sampled_fraction: float = 1.0,
    dwell_fraction: float = 1.0,
    probe_fwhm_a: float = 2.0,
    kv: float = 200.0,
    temp_k: float = 100.0,
    safety_factor: float = 0.5,
    max_local_dose_e_per_a2: float | None = None,
) -> dict[str, Any]:
    """Pre-acquisition hard dose gate separating scan-averaged vs. local probe fluence."""
    reg = compute_dose_regimes(
        current_pA=current_pA,
        dwell_us=dwell_us,
        fov_nm=fov_nm,
        scan_n=scan_n,
        sampled_fraction=sampled_fraction,
        dwell_fraction=dwell_fraction,
        probe_fwhm_a=probe_fwhm_a,
    )
    dc_map = critical_dose_by_phase(kv=kv, temp_k=temp_k)
    dc_org = float(dc_map["organic"])
    limit = float(max_local_dose_e_per_a2) if max_local_dose_e_per_a2 is not None else float(safety_factor) * dc_org
    approved = bool(reg.local_probe_dose_e_per_a2 <= limit)
    status = "APPROVED" if approved else "REJECTED"
    full_dwell_local = reg.local_probe_dose_e_per_a2 / max(float(dwell_fraction), 1e-12)
    recommended_max_dwell_fraction = round(min(1.0, limit / max(full_dwell_local, 1e-12)), 6)
    pixel_area_dose = reg.electrons_per_sampled_pixel / max(reg.pixel_step_a**2, 1e-12)

    if approved:
        reason = (
            f"Local probe fluence {reg.local_probe_dose_e_per_a2:.2f} e-/A^2 <= safety limit "
            f"{limit:.2f} e-/A^2 ({reg.local_probe_dose_e_per_a2 / dc_org:.2f}x organic Dc)."
        )
    else:
        reason = (
            f"Local probe fluence {reg.local_probe_dose_e_per_a2:.2f} e-/A^2 exceeds safety limit "
            f"{limit:.2f} e-/A^2 ({reg.local_probe_dose_e_per_a2 / dc_org:.2f}x organic Dc), "
            f"even though scan-averaged dose is {reg.scan_averaged_dose_e_per_a2:.2f} e-/A^2. "
            f"Reduce dwell_fraction <= {recommended_max_dwell_fraction:.4f}."
        )

    return {
        "plan_name": plan_name,
        "status": status,
        "approved": approved,
        "reason": reason,
        "scan_averaged_dose_e_per_a2": round(reg.scan_averaged_dose_e_per_a2, 4),
        "local_probe_dose_e_per_a2": round(reg.local_probe_dose_e_per_a2, 4),
        "pixel_area_dose_e_per_a2": round(float(pixel_area_dose), 4),
        "limiting_phase": "organic",
        "dc_organic_e_per_a2": round(dc_org, 4),
        "safety_limit_e_per_a2": round(limit, 4),
        "local_over_dc_organic": round(reg.local_probe_dose_e_per_a2 / max(dc_org, 1e-12), 4),
        "recommended_max_dwell_fraction": recommended_max_dwell_fraction,
        "calibration_caveat": (
            "Model-based fluence bounds using nominal probe current, probe FWHM, and cryo holder "
            "temperature; experimental validation requires calibrated beam-current and spot-size measurements."
        ),
    }


def measure_k_edges(energy_ev: np.ndarray, spectrum: np.ndarray) -> dict[str, dict[str, float]]:
    """Quantify pre-edge power-law jump ratio, integrated edge net counts, peak E, and centroid E."""
    e = np.asarray(energy_ev, dtype=np.float64)
    y = np.asarray(spectrum, dtype=np.float64)
    out: dict[str, dict[str, float]] = {}

    for edge_name, win in K_EDGE_WINDOWS.items():
        pre_lo, pre_hi = win["pre"]
        post_lo, post_hi = win["post"]
        pre_mask = (e >= pre_lo) & (e <= pre_hi)
        post_mask = (e >= post_lo) & (e <= post_hi)
        if np.sum(pre_mask) < 4 or np.sum(post_mask) < 4:
            continue

        e_pre = e[pre_mask]
        y_pre = y[pre_mask]
        pos = y_pre > 0.0
        if np.sum(pos) >= 4:
            slope, intercept = np.polyfit(np.log(e_pre[pos]), np.log(y_pre[pos]), 1)
            bg_post = np.exp(intercept) * np.power(e[post_mask], slope)
            bg_pre_mean = float(np.mean(y_pre))
        else:
            # Handle zero-subtracted tails cleanly with linear baseline fallback.
            bg_level = float(np.median(y_pre))
            bg_post = np.full(int(np.sum(post_mask)), bg_level, dtype=np.float64)
            bg_pre_mean = max(bg_level, 1.0)

        y_post = y[post_mask]
        net_post = np.maximum(y_post - bg_post, 0.0)
        e_post = e[post_mask]

        pre_ref = max(float(np.mean(bg_post)), abs(bg_pre_mean), 1.0)
        jump_ratio = float(np.max(y_post)) / pre_ref

        net_sum = float(np.sum(net_post))
        if net_sum > 0.0:
            centroid_ev = float(np.sum(e_post * net_post) / net_sum)
            peak_ev = float(e_post[int(np.argmax(net_post))])
        else:
            centroid_ev = float(0.5 * (post_lo + post_hi))
            peak_ev = float(e_post[int(np.argmax(y_post))])

        out[edge_name] = {
            "jump_ratio": round(jump_ratio, 4),
            "net_counts": round(net_sum, 2),
            "peak_energy_ev": round(peak_ev, 3),
            "centroid_energy_ev": round(centroid_ev, 3),
            "channel_spacing_ev": round(float(np.median(np.diff(e_post))), 4),
        }
    return out


def generate_sei_mosaic_xyz(out_path: Path, seed: int = 2026) -> dict[str, Any]:
    """Generate a Peled-mosaic multi-phase SEI atomic structure (.xyz) for unmodified TEM-view."""
    rng = np.random.default_rng(seed)
    atoms: list[tuple[str, float, float, float]] = []

    # 1. Crystalline rocksalt LiF nanocrystal (a = 4.027 A), centered at (-9, -5, 0)
    a_lif = 4.027
    cx_lif, cy_lif, r_lif = -9.0, -5.0, 8.5
    lif_basis = [
        ("Li", 0.0, 0.0, 0.0), ("Li", 0.5, 0.5, 0.0), ("Li", 0.5, 0.0, 0.5), ("Li", 0.0, 0.5, 0.5),
        ("F", 0.5, 0.0, 0.0), ("F", 0.0, 0.5, 0.0), ("F", 0.0, 0.0, 0.5), ("F", 0.5, 0.5, 0.5),
    ]
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            for iz in range(-2, 3):
                for sym, fx, fy, fz in lif_basis:
                    x = cx_lif + (ix + fx) * a_lif
                    y = cy_lif + (iy + fy) * a_lif
                    z = (iz + fz) * a_lif
                    if (x - cx_lif) ** 2 + (y - cy_lif) ** 2 + z * z <= r_lif ** 2:
                        atoms.append((sym, x, y, z))

    # 2. Crystalline antifluorite Li2O nanocrystal (a = 4.619 A), centered at (+9, +5, 0)
    a_li2o = 4.619
    cx_o, cy_o, r_o = 9.0, 5.0, 8.5
    li2o_basis = [
        ("O", 0.0, 0.0, 0.0), ("O", 0.5, 0.5, 0.0), ("O", 0.5, 0.0, 0.5), ("O", 0.0, 0.5, 0.5),
        ("Li", 0.25, 0.25, 0.25), ("Li", 0.75, 0.75, 0.25), ("Li", 0.75, 0.25, 0.75), ("Li", 0.25, 0.75, 0.75),
        ("Li", 0.75, 0.75, 0.75), ("Li", 0.25, 0.25, 0.75), ("Li", 0.25, 0.75, 0.25), ("Li", 0.75, 0.25, 0.25),
    ]
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            for iz in range(-2, 3):
                for sym, fx, fy, fz in li2o_basis:
                    x = cx_o + (ix + fx) * a_li2o
                    y = cy_o + (iy + fy) * a_li2o
                    z = (iz + fz) * a_li2o
                    if (x - cx_o) ** 2 + (y - cy_o) ** 2 + z * z <= r_o ** 2:
                        atoms.append((sym, x, y, z))

    # 3. Amorphous organic carbonate / Li2CO3 / salt matrix filling remaining 40x40x16 A slab
    coords = np.array([[a[1], a[2], a[3]] for a in atoms], dtype=np.float64)
    species_pool = ["C", "C", "C", "O", "O", "O", "Li", "Li", "F", "N", "S"]
    probs = np.array([0.24, 0.08, 0.06, 0.22, 0.08, 0.06, 0.14, 0.04, 0.04, 0.02, 0.02])
    probs /= probs.sum()

    target_amorphous = 320
    attempts = 0
    added = 0
    while added < target_amorphous and attempts < 8000:
        attempts += 1
        cand = np.array([rng.uniform(-20.0, 20.0), rng.uniform(-20.0, 20.0), rng.uniform(-7.5, 7.5)])
        # Stay outside nanocrystal cores and maintain physical interatomic distance >= 1.35 A
        if np.hypot(cand[0] - cx_lif, cand[1] - cy_lif) < r_lif + 0.6 and abs(cand[2]) < r_lif:
            continue
        if np.hypot(cand[0] - cx_o, cand[1] - cy_o) < r_o + 0.6 and abs(cand[2]) < r_o:
            continue
        if len(coords) > 0:
            d2 = np.sum((coords - cand) ** 2, axis=1)
            if float(np.min(d2)) < 1.35 ** 2:
                continue
        sym = str(rng.choice(species_pool, p=probs))
        atoms.append((sym, float(cand[0]), float(cand[1]), float(cand[2])))
        coords = np.vstack([coords, cand[None, :]]) if len(coords) else cand[None, :]
        added += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{len(atoms)}",
        "Peled-mosaic cryo-SEI slab: LiF + Li2O nanocrystals in amorphous organic carbonate / Li2CO3 (A)",
    ]
    for sym, x, y, z in atoms:
        lines.append(f"{sym:2s} {x:10.4f} {y:10.4f} {z:10.4f}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    counts: dict[str, int] = {}
    for sym, _, _, _ in atoms:
        counts[sym] = counts.get(sym, 0) + 1
    return {"path": str(out_path), "total_atoms": len(atoms), "element_counts": counts}


def generate_synthetic_sei_cube(
    ny: int = 32,
    nx: int = 32,
    dose_e_per_a2: float = 20.0,
    kv: float = 200.0,
    temp_k: float = 100.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a dose-coupled multi-phase core-shell SEI EELS cube (240-752 eV, 0.5 eV/ch)."""
    energy = np.arange(240.0, 752.0, 0.5, dtype=np.float64)  # 1024 channels at 0.5 eV/ch
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.sqrt((yy - ny / 2.0) ** 2 + (xx - nx / 2.0) ** 2)

    w_lif = np.exp(-0.5 * (r / 4.2) ** 2)
    w_li2o = np.exp(-0.5 * ((r - 6.0) / 2.4) ** 2)
    w_li2co3 = np.exp(-0.5 * ((r - 9.2) / 2.6) ** 2)
    w_org = np.clip(1.0 - 0.65 * w_lif - 0.45 * w_li2o - 0.35 * w_li2co3, 0.15, 1.0)

    phase_dmg = evaluate_phase_ratios(dose_e_per_a2, kv=kv, temp_k=temp_k)["damage_fraction_by_phase"]
    q_org = phase_dmg["organic"]
    q_carb = phase_dmg["li2co3"]
    q_o = phase_dmg["li2o"]
    q_f = phase_dmg["lif"]

    bg = 120.0 * np.power(energy / 240.0, -3.1)

    def _edge(onset: float, width: float, amp: float) -> np.ndarray:
        step = 0.5 * (1.0 + np.tanh((energy - onset) / width))
        return amp * step * np.power(onset / np.maximum(energy, onset), 2.5)

    def _gauss(center: float, sigma: float, amp: float) -> np.ndarray:
        return amp * np.exp(-0.5 * ((energy - center) / sigma) ** 2)

    # Organic SEI: 285 eV C=C/amorphous + 290.3 eV carbonate pi* that decays with q_org
    spec_org = (
        bg
        + _edge(284.0, 1.5, 42.0)
        + _gauss(285.3, 1.2, 18.0 + 10.0 * q_org)
        + _gauss(290.3, 1.0, 26.0 * (1.0 - q_org))
        + _edge(532.0, 2.0, 18.0 * (1.0 - 0.4 * q_org))
    )
    # Li2CO3 shell: prominent 290.4 eV CO3^2- pi* and 534 eV O K
    spec_carb = (
        bg
        + _edge(284.5, 1.5, 34.0)
        + _gauss(290.4, 0.9, 44.0 * (1.0 - q_carb))
        + _edge(532.5, 1.8, 28.0)
        + _gauss(535.2, 1.6, 20.0 * (1.0 - 0.5 * q_carb))
    )
    # Li2O inner shell: strong O K at 535.5 eV
    spec_li2o = bg + _edge(532.0, 1.6, 48.0) + _gauss(536.0, 1.8, 32.0 * (1.0 - 0.3 * q_o))
    # LiF core: strong F K at 686 eV with 690.5 eV exciton peak
    spec_lif = bg + _edge(685.0, 1.6, 32.0) + _gauss(690.5, 1.5, 28.0 * (1.0 - 0.2 * q_f))

    cube = (
        w_org[..., None] * spec_org[None, None, :]
        + w_li2co3[..., None] * spec_carb[None, None, :]
        + w_li2o[..., None] * spec_li2o[None, None, :]
        + w_lif[..., None] * spec_lif[None, None, :]
    )
    rng = np.random.default_rng(seed)
    cube = rng.poisson(np.clip(cube, 0.0, None)).astype(np.float32) * 2.0
    haadf = (1.0 + 1.8 * w_lif + 1.5 * w_li2o + 0.9 * w_li2co3 + rng.normal(0.0, 0.04, (ny, nx))).astype(np.float32)
    return haadf, cube, energy
