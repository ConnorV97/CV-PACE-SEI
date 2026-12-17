"""Stateless pure-physics pilot-SNR regime selector for PACE-SEI.

Replaces specimen-blind / configuration-branched selectors with a physical
dimensionless read-to-shot variance ratio:

    R_noise = sigma_e^2 / mu_e
    f_read  = R_noise / (1 + R_noise) = sigma_e^2 / (mu_e + sigma_e^2)

where ``mu_e`` is the mean observed electrons per spectral channel at the
requested nominal dwell fraction ``budget`` and ``sigma_e`` is detector RMS
read noise in electrons per channel per readout.

No curve fitting, no damage-vs-static label dependence, and no held-out truth
peeking: when read noise exceeds 9x shot variance (``f_read > 0.90``), dense
low-dwell raster collapses under N*sigma_e^2 readout noise and concentrates dwell
onto a CumulativeDoseGuard-compliant blue-noise sparse subgrid (``poisson``);
otherwise bright read-noisy scans stay single-pass (``raster``), and zero read
noise uses multi-pass adaptive refinement (``scout``).
"""
from __future__ import annotations

import numpy as np


def estimate_pilot_read_noise_stats(mean_e_per_ch_at_budget: float, noise_e: float) -> dict[str, float]:
    """Compute dimensionless read-to-shot variance ratio ``r_noise`` and fraction ``f_read``."""
    noise = max(float(noise_e), 0.0)
    mu_e = max(float(mean_e_per_ch_at_budget), 1e-6)
    if noise <= 0.0:
        return {"mean_e_per_ch": mu_e, "r_noise": 0.0, "f_read": 0.0}
    r_noise = (noise * noise) / mu_e
    f_read = r_noise / (1.0 + r_noise)
    return {"mean_e_per_ch": float(mu_e), "r_noise": float(r_noise), "f_read": float(f_read)}


def estimate_pilot_mean_electrons(
    cube_id: str,
    budget: float,
    noise_e: float,
    seed: int,
    n_pilot: int = 8,
    load_cube_fn=None,
) -> float:
    """Estimate mean electrons per channel at nominal ``budget`` from a tiny spatial pilot.

    Uses ``n_pilot`` spatially distributed pixels drawn from the cube's raw ADU/gain
    counts (never held-out reference) with Poisson counting and Gaussian read noise
    on an isolated RNG stream so benchmark RNG streams remain untouched.
    """
    if load_cube_fn is None:
        import scan_coupling
        load_cube_fn = scan_coupling.load_cube

    d = load_cube_fn(cube_id)
    electrons = np.floor(np.maximum(d["cube"], 0.0) / float(d["gain"])).astype(np.int64)
    ny, nx, nch = electrons.shape
    flat = electrons.reshape(ny * nx, nch)

    # Stratified grid indices covering corners + interior without colliding with sequential scans
    count = max(1, min(int(n_pilot), ny * nx))
    pilot_idx = np.linspace(0, ny * nx - 1, num=count, dtype=np.int64)

    p = float(np.clip(budget, 1e-6, 1.0))
    rng = np.random.default_rng([int(seed), 901, count])
    counts = rng.binomial(flat[pilot_idx], p).astype(np.float64)
    if noise_e > 0.0:
        counts += rng.normal(0.0, float(noise_e), size=counts.shape)
    return max(float(np.mean(counts)), 1e-6)


def select_unified_arm(
    mean_e_per_ch_at_budget: float,
    noise_e: float,
    f_read_threshold: float = 0.90,
) -> dict[str, object]:
    """Select acquisition arm purely from dimensionless read-noise physics."""
    stats = estimate_pilot_read_noise_stats(mean_e_per_ch_at_budget, noise_e)
    noise = max(float(noise_e), 0.0)
    if noise <= 0.0:
        arm = "scout"
        regime = "shot_limited_adaptive"
    elif stats["f_read"] > float(f_read_threshold):
        arm = "poisson"
        regime = "read_noise_dominated_sparse"
    else:
        arm = "raster"
        regime = "bright_read_noise_single_pass"

    return {
        "arm": arm,
        "regime": regime,
        "mean_e_per_ch": stats["mean_e_per_ch"],
        "r_noise": stats["r_noise"],
        "f_read": stats["f_read"],
        "threshold": float(f_read_threshold),
    }
