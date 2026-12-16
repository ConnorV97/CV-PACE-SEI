#!/usr/bin/env python3
"""Fair, equal-dose comparison of 9 major STEM scanning schemes on real cryo-SEI EELS.

Compares standard low-dwell raster against non-raster trajectories and adaptive/event-driven
schemes under an identical total electron dose budget on ``STEM-Bank-26`` cryo-SEI data.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

IDEA_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = IDEA_ROOT / "scripts"
SRC_DIR = IDEA_ROOT / "src"
for _p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from benchmark_active_eels import CubeDataset, SEI_K_EDGES, _corner_points, _make_uniform_grid, load_dm4_cube  # noqa: E402
from sei_physics import compute_dose_regimes, evaluate_phase_ratios  # noqa: E402

DEFAULT_DM4 = (
    IDEA_ROOT
    / "data"
    / "train"
    / "id964_cryo_1M_LiTFSI_add_electrolyte_CKedge_EELS_HL.dm4"
)
DEFAULT_OUT_DIR = IDEA_ROOT / "results" / "non_raster_comparison"

SCHEME_ORDER: tuple[str, ...] = (
    "low_dwell_raster",
    "uniform_grid",
    "interlaced_leapfrog",
    "spiral_archimedes",
    "lissajous",
    "random_uniform",
    "poisson_disk",
    "gp_ucb_adaptive",
    "variable_dwell_event",
)

SCHEME_LABELS: dict[str, str] = {
    "low_dwell_raster": "Low-Dwell Raster",
    "uniform_grid": "Uniform Grid",
    "interlaced_leapfrog": "Interlaced Leapfrog",
    "spiral_archimedes": "Archimedes Spiral",
    "lissajous": "Lissajous Curve",
    "random_uniform": "Random Sub-Sample",
    "poisson_disk": "Poisson-Disk (Blue)",
    "gp_ucb_adaptive": "GP-UCB Adaptive",
    "variable_dwell_event": "Variable-Dwell Event",
}

SCHEME_COLORS: dict[str, str] = {
    "low_dwell_raster": "#475569",
    "uniform_grid": "#2563eb",
    "interlaced_leapfrog": "#0891b2",
    "spiral_archimedes": "#059669",
    "lissajous": "#65a30d",
    "random_uniform": "#94a3b8",
    "poisson_disk": "#7c3aed",
    "gp_ucb_adaptive": "#dc2626",
    "variable_dwell_event": "#ea580c",
}


def _estimate_gain_adu_per_e(
    cube: np.ndarray, energy: np.ndarray | None = None, units: str = ""
) -> tuple[float, str]:
    """Estimate detector conversion gain g (ADU / e-) via high-pass pre-edge differencing."""
    arr = np.asarray(cube, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] < 8:
        return 1.0, "fallback_unit_gain"

    n_ch = arr.shape[-1]
    pre_mask = None
    if energy is not None and energy.shape[0] == n_ch and units.strip().lower() == "ev":
        e_min, e_max = float(np.min(energy)), float(np.max(energy))
        if e_max > 270.0 and e_min < 270.0:
            candidate = energy < 270.0
            if int(np.sum(candidate)) >= 16:
                pre_mask = candidate

    if pre_mask is not None:
        region = arr[:, :, pre_mask]
        method = "pre_edge_var_over_mean(<270eV)"
    else:
        k = max(8, n_ch // 10)
        region = arr[:, :, :k]
        method = "low_loss_tail_var_over_mean(10%)"

    mean_val = float(np.mean(region))
    if not np.isfinite(mean_val) or mean_val <= 1.0:
        return 1.0, "fallback_low_signal"

    diffs = np.diff(region, axis=-1)
    shot_var = float(np.var(diffs)) / 2.0
    if not np.isfinite(shot_var) or shot_var <= 0.0:
        return 1.0, "fallback_zero_variance"

    g_raw = shot_var / mean_val
    return round(float(np.clip(g_raw, 0.05, 500.0)), 6), method


def _thin_spectrum(
    spec: np.ndarray,
    dwell_fraction: float,
    gain: float,
    rng: np.random.Generator,
    read_noise_e: float = 3.0,
) -> np.ndarray:
    """Thin a recorded spectrum to dwell_fraction in [0, 1] using gain-calibrated shot noise."""
    if dwell_fraction >= 1.0 - 1e-12:
        return np.asarray(spec, dtype=np.float64)
    g = max(float(gain), 1e-6)
    n_e = np.floor(np.maximum(np.asarray(spec, dtype=np.float64), 0.0) / g).astype(np.int64)
    if np.any(n_e > 1_000_000_000):
        k_e = rng.poisson(n_e.astype(np.float64) * dwell_fraction).astype(np.float64)
    else:
        k_e = rng.binomial(n_e, dwell_fraction).astype(np.float64)
    if read_noise_e > 0.0:
        k_e = k_e + rng.normal(
            0.0,
            read_noise_e * float(np.sqrt(max(0.0, 1.0 - dwell_fraction))),
            size=spec.shape,
        )
    return np.maximum(0.0, k_e * g).astype(np.float64)


def _thin_cube_pixelwise(
    cube: np.ndarray,
    dwell_map: np.ndarray,
    gain: float,
    rng: np.random.Generator,
    read_noise_e: float = 3.0,
) -> np.ndarray:
    """Vectorized gain-calibrated binomial thinning across a full 3D cube with per-pixel dwell."""
    g = max(float(gain), 1e-6)
    dwell_3d = np.clip(dwell_map[..., None], 1e-6, 1.0)
    n_e = np.floor(np.maximum(cube, 0.0) / g).astype(np.int64)
    if np.any(n_e > 1_000_000_000):
        k_e = rng.poisson(n_e.astype(np.float64) * dwell_3d).astype(np.float64)
    else:
        k_e = rng.binomial(n_e, dwell_3d).astype(np.float64)
    if read_noise_e > 0.0:
        sigma = read_noise_e * np.sqrt(np.maximum(0.0, 1.0 - dwell_3d))
        k_e = k_e + rng.normal(0.0, sigma, size=cube.shape)
    thinned = np.maximum(0.0, k_e * g)
    return thinned / dwell_3d


def _build_interlaced_leapfrog(nx: int, ny: int, budget: int) -> list[tuple[int, int]]:
    """Staggered (hex-offset) lattice ordered in a non-contiguous leapfrog sequence."""
    corners = _corner_points(nx, ny)
    if budget <= len(corners):
        return corners[:budget]

    aspect = nx / max(ny, 1)
    gy = max(2, int(np.floor(np.sqrt(budget / aspect))))
    gx = max(2, int(np.floor(budget / gy)))
    while gx * gy > budget and max(gx, gy) > 2:
        if gx >= gy:
            gx -= 1
        else:
            gy -= 1

    dx = (nx - 1) / max(gx - 1, 1)
    ys = np.unique(np.round(np.linspace(0, ny - 1, gy)).astype(int))
    pts: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for pt in corners:
        if pt not in seen:
            seen.add(pt)
            pts.append(pt)

    for row_i, y in enumerate(ys):
        offset = 0.5 * dx if (row_i % 2 == 1) else 0.0
        xs = np.round(np.linspace(0, nx - 1, gx) + offset).astype(int)
        for x in xs:
            pt = (max(0, min(nx - 1, int(x))), int(y))
            if pt not in seen and len(pts) < budget:
                seen.add(pt)
                pts.append(pt)

    if len(pts) < budget:
        all_pts = [(x, y) for y in range(ny) for x in range(nx) if (x, y) not in seen]
        step = max(1, len(all_pts) // max(1, budget - len(pts)))
        for pt in all_pts[::step]:
            if len(pts) >= budget:
                break
            seen.add(pt)
            pts.append(pt)

    corner_set = set(corners)
    remaining = list(pts)
    ordered = [remaining.pop(0)]
    while remaining:
        px, py = ordered[-1]
        best_idx = 0
        best_score = -1.0
        for idx, (cx, cy) in enumerate(remaining):
            d_prev = np.hypot(cx - px, cy - py)
            corner_bonus = 0.05 if (cx, cy) in corner_set else 0.0
            score = d_prev + corner_bonus
            if score > best_score:
                best_score = score
                best_idx = idx
        ordered.append(remaining.pop(best_idx))
    return ordered[:budget]


def _build_spiral_archimedes(nx: int, ny: int, budget: int) -> list[tuple[int, int]]:
    """Arc-length uniformly sampled multi-turn Archimedes spiral spanning the full FOV."""
    cx = 0.5 * (nx - 1)
    cy = 0.5 * (ny - 1)
    # Match spiral spacing to equivalent grid spacing sqrt(nx*ny / budget)
    spacing = np.sqrt((nx * ny) / max(budget, 1))
    r_outer = float(np.hypot(cx, cy))
    turns = max(3.5, min(20.0, r_outer / max(spacing, 1.0)))

    # Parameterize densely and re-sample uniformly in arc length along the clipped in-bounds curve
    thetas = np.linspace(0.0, 2.0 * np.pi * turns, 24000)
    rs = r_outer * (thetas / max(thetas[-1], 1e-9))
    xs = cx + rs * np.cos(thetas)
    ys = cy + rs * np.sin(thetas)
    in_bounds = (xs >= -0.49) & (xs <= nx - 0.51) & (ys >= -0.49) & (ys <= ny - 0.51)
    xs_in = xs[in_bounds]
    ys_in = ys[in_bounds]

    pts: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    # Oversample arc-length positions until unique pixel count reaches exact budget
    for mult in (1.0, 1.3, 1.7, 2.3, 3.2, 5.0, 8.0):
        n_pick = int(round(budget * mult))
        idx_pick = np.unique(np.round(np.linspace(0, len(xs_in) - 1, n_pick)).astype(int))
        pts = []
        seen = set()
        for i in idx_pick:
            pt = (max(0, min(nx - 1, int(round(xs_in[i])))), max(0, min(ny - 1, int(round(ys_in[i])))))
            if pt not in seen:
                seen.add(pt)
                pts.append(pt)
        if len(pts) >= budget:
            break

    if len(pts) > budget:
        keep_idx = np.round(np.linspace(0, len(pts) - 1, budget)).astype(int)
        pts = [pts[int(i)] for i in keep_idx]
    return pts[:budget]


def _build_lissajous(nx: int, ny: int, budget: int) -> list[tuple[int, int]]:
    """Full-period multi-lobe coprime Lissajous curve sampled uniformly in parameter t."""
    # Scale harmonic density smoothly with budget so lobes fill the FOV without over-clumping
    if budget <= 120:
        p, q = 5, 6
    elif budget <= 260:
        p, q = 7, 8
    elif budget <= 500:
        p, q = 9, 10
    else:
        p, q = 13, 14

    phi = np.pi / (2.0 * p)
    pts: list[tuple[int, int]] = []
    for mult in (1.0, 1.3, 1.7, 2.3, 3.2, 5.0, 8.0):
        n_pick = int(round(budget * mult))
        t = np.linspace(0.0, 2.0 * np.pi, n_pick, endpoint=False)
        xs = np.rint(0.5 * (nx - 1) * (1.0 + np.sin(p * t + phi))).astype(int)
        ys = np.rint(0.5 * (ny - 1) * (1.0 + np.sin(q * t))).astype(int)
        pts = []
        seen: set[tuple[int, int]] = set()
        for x, y in zip(xs, ys):
            pt = (max(0, min(nx - 1, int(x))), max(0, min(ny - 1, int(y))))
            if pt not in seen:
                seen.add(pt)
                pts.append(pt)
        if len(pts) >= budget:
            break

    if len(pts) > budget:
        keep_idx = np.round(np.linspace(0, len(pts) - 1, budget)).astype(int)
        pts = [pts[int(i)] for i in keep_idx]
    return pts[:budget]


def _build_random_uniform(nx: int, ny: int, budget: int, seed: int) -> list[tuple[int, int]]:
    corners = _corner_points(nx, ny)
    if budget <= len(corners):
        return corners[:budget]
    rng = np.random.default_rng(seed)
    corner_set = set(corners)
    pool = [(x, y) for y in range(ny) for x in range(nx) if (x, y) not in corner_set]
    idx = rng.choice(len(pool), size=min(budget - len(corners), len(pool)), replace=False)
    return corners + [pool[int(i)] for i in idx]


def _build_poisson_disk(nx: int, ny: int, budget: int, seed: int) -> list[tuple[int, int]]:
    """Blue-noise / Mitchell's best-candidate sub-sampling seeded at corners."""
    corners = _corner_points(nx, ny)
    if budget <= len(corners):
        return corners[:budget]
    rng = np.random.default_rng(seed + 101)
    selected = list(corners)
    selected_set = set(selected)
    pool = [(x, y) for y in range(ny) for x in range(nx) if (x, y) not in selected_set]

    all_pts = np.asarray(selected, dtype=np.float64)
    while len(selected) < budget and pool:
        k = min(40, len(pool))
        cand_indices = rng.choice(len(pool), size=k, replace=False)
        cand_coords = np.asarray([pool[int(i)] for i in cand_indices], dtype=np.float64)
        # Compute minimum squared distance from each candidate to already-selected points
        diff = cand_coords[:, None, :] - all_pts[None, :, :]
        min_d2 = np.min(np.sum(diff * diff, axis=-1), axis=1)
        best_local = int(np.argmax(min_d2))
        chosen_pool_idx = int(cand_indices[best_local])
        chosen_pt = pool.pop(chosen_pool_idx)
        selected.append(chosen_pt)
        all_pts = np.vstack([all_pts, np.asarray(chosen_pt, dtype=np.float64)[None, :]])
    return selected[:budget]


def _build_gp_ucb_adaptive(ds: CubeDataset, budget: int) -> list[tuple[int, int]]:
    """Closed-loop GP-UCB active-EELS acquisition (uncertainty + boundary gradient)."""
    ny, nx, _ = ds.cube.shape
    gt_map = ds.cube.sum(axis=-1)

    init_budget = max(8, int(round(0.25 * budget)))
    sampled = _make_uniform_grid(nx, ny, init_budget)
    sampled_set = set(sampled)
    y_obs = [float(gt_map[y, x]) for x, y in sampled]

    gx, gy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    grid_norm = np.column_stack([gx.ravel() / max(nx - 1, 1), gy.ravel() / max(ny - 1, 1)])

    batch_size = max(4, budget // 50)
    refit_every = max(20, budget // 8)
    last_fit_n = -1
    gp: GaussianProcessRegressor | None = None

    while len(sampled) < budget:
        pts_norm = np.asarray(
            [[x / max(nx - 1, 1), y / max(ny - 1, 1)] for x, y in sampled],
            dtype=np.float64,
        )
        y_arr = np.asarray(y_obs, dtype=np.float64)
        y_mean = float(np.mean(y_arr))
        y_std = max(float(np.std(y_arr)), 1e-6)
        y_scaled = (y_arr - y_mean) / y_std

        need_refit = gp is None or (len(sampled) - last_fit_n) >= refit_every
        if need_refit:
            kernel = ConstantKernel(1.0, (0.1, 10.0)) * Matern(
                length_scale=0.18, length_scale_bounds=(0.03, 0.8), nu=1.5
            ) + WhiteKernel(noise_level=0.05, noise_level_bounds=(1e-4, 0.5))
            gp = GaussianProcessRegressor(
                kernel=kernel,
                n_restarts_optimizer=1,
                random_state=42,
                normalize_y=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(pts_norm, y_scaled)
            last_fit_n = len(sampled)
        else:
            # Reuse fitted kernel hyperparameters for fast intermediate mini-batches
            gp_fast = GaussianProcessRegressor(
                kernel=gp.kernel_,
                optimizer=None,
                normalize_y=False,
            )
            gp_fast.fit(pts_norm, y_scaled)
            gp = gp_fast

        mu_flat, sigma_flat = gp.predict(grid_norm, return_std=True)
        mu_img = mu_flat.reshape(ny, nx)
        sigma_img = np.maximum(sigma_flat.reshape(ny, nx), 0.0)

        grad_y, grad_x = np.gradient(mu_img)
        grad_mag = np.hypot(grad_x, grad_y)
        g_max = float(np.max(grad_mag))
        norm_grad = (grad_mag / g_max) if g_max > 0 else np.zeros_like(grad_mag)

        acq = sigma_img * (1.0 + 1.5 * norm_grad)
        for sx, sy in sampled_set:
            acq[sy, sx] = -1.0

        take = min(batch_size, budget - len(sampled))
        for _ in range(take):
            flat_idx = int(np.argmax(acq))
            by, bx = divmod(flat_idx, nx)
            pt = (int(bx), int(by))
            if pt in sampled_set:
                break
            sampled.append(pt)
            sampled_set.add(pt)
            y_obs.append(float(gt_map[by, bx]))
            # Local suppression within mini-batch so points spread across distinct regions
            d2 = (gx - bx) ** 2 + (gy - by) ** 2
            acq *= 1.0 - np.exp(-0.5 * d2 / 4.0)
            acq[by, bx] = -1.0

    return sampled[:budget]


def _allocate_variable_dwell(
    ds: CubeDataset,
    budget_frac: float,
    gain: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Run noisy scout pass and allocate remaining variable dwell to signal + edges."""
    ny, nx, _ = ds.cube.shape
    total_pixels = ny * nx
    total_dose = float(budget_frac) * float(total_pixels)

    d_min = max(0.015, 0.30 * float(budget_frac))
    d_max = min(1.0, 4.0 * float(budget_frac))

    # Noisy scout pass using d_min uniformly
    scout_cube = _thin_cube_pixelwise(ds.cube, np.full((ny, nx), d_min), gain, rng)
    scout_map = scout_cube.sum(axis=-1)
    smoothed = gaussian_filter(scout_map, sigma=1.0)
    gy, gx = np.gradient(smoothed)
    grad = np.hypot(gx, gy)

    s_min, s_max = float(np.min(smoothed)), float(np.max(smoothed))
    norm_sig = (smoothed - s_min) / max(s_max - s_min, 1e-9)
    g_max = float(np.max(grad))
    norm_grad = grad / max(g_max, 1e-9)

    weights = np.maximum(0.35 * norm_sig + 0.65 * norm_grad, 1e-4)

    # Iteratively water-fill remaining dose respecting [d_min, d_max]
    dwell = np.full((ny, nx), d_min, dtype=np.float64)
    remaining = total_dose - float(np.sum(dwell))
    free = np.ones((ny, nx), dtype=bool)
    for _ in range(20):
        if remaining <= 1e-6 or not np.any(free):
            break
        w_free = weights * free
        w_sum = float(np.sum(w_free))
        if w_sum <= 0.0:
            break
        add = remaining * (w_free / w_sum)
        dwell_next = dwell + add
        over = dwell_next > d_max
        if not np.any(over):
            dwell = dwell_next
            remaining = 0.0
            break
        dwell[over] = d_max
        free[over] = False
        remaining = total_dose - float(np.sum(dwell))

    # Final proportional safeguard if tiny residual remains
    if abs(float(np.sum(dwell)) - total_dose) > 1e-4:
        headroom = np.maximum(d_max - dwell, 0.0)
        hr_sum = float(np.sum(headroom))
        if hr_sum > 0:
            dwell = np.clip(dwell + (total_dose - float(np.sum(dwell))) * (headroom / hr_sum), d_min, d_max)

    recon_cube = _thin_cube_pixelwise(ds.cube, dwell, gain, rng)
    return dwell, recon_cube


def _reconstruct_rbf_cube(
    pts: list[tuple[int, int]],
    cube: np.ndarray,
    nx: int,
    ny: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct full 3D EELS cube and integrated map via Thin-Plate Spline RBF."""
    pts_arr = np.asarray(pts, dtype=np.float64)
    pts_norm = np.column_stack(
        [pts_arr[:, 0] / max(nx - 1, 1), pts_arr[:, 1] / max(ny - 1, 1)]
    )
    vals_spec = np.asarray([cube[y, x, :] for x, y in pts], dtype=np.float64)

    gx, gy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    grid_norm = np.column_stack([gx.ravel() / max(nx - 1, 1), gy.ravel() / max(ny - 1, 1)])

    rbf = RBFInterpolator(pts_norm, vals_spec, kernel="thin_plate_spline", smoothing=1e-6)
    recon_flat = rbf(grid_norm)
    recon_cube = np.clip(recon_flat.reshape(ny, nx, cube.shape[2]), 0.0, None)
    recon_map = recon_cube.sum(axis=-1)
    return recon_map, recon_cube


def _metrics_pair(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    diff = pred - gt
    rmse = float(np.sqrt(np.mean(diff * diff)))
    gt_range = float(np.max(gt) - np.min(gt))
    nrmse = float(rmse / gt_range) if gt_range > 0 else 0.0
    if np.std(gt) > 0 and np.std(pred) > 0:
        r = float(np.corrcoef(gt.ravel(), pred.ravel())[0, 1])
    else:
        r = 0.0
    return {"rmse": rmse, "nrmse": nrmse, "pearson_r": r}


def _trajectory_stats(pts: list[tuple[int, int]]) -> dict[str, float]:
    if len(pts) < 2:
        return {"mean_step_px": 0.0, "max_step_px": 0.0, "adj_revisit_frac": 0.0}
    arr = np.asarray(pts, dtype=np.float64)
    steps = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
    return {
        "mean_step_px": round(float(np.mean(steps)), 3),
        "max_step_px": round(float(np.max(steps)), 3),
        "adj_revisit_frac": round(float(np.mean(steps <= 2.0)), 4),
    }


def evaluate_scheme(
    ds: CubeDataset,
    scheme: str,
    budget_frac: float,
    gain: float,
    seed: int,
) -> dict[str, Any]:
    """Run one scanning scheme at one dose budget and collect all accuracy, chemical, and motion metrics."""
    ny, nx, _ = ds.cube.shape
    total_pixels = ny * nx
    budget = max(4, min(total_pixels, int(round(budget_frac * total_pixels))))
    gt_map = ds.cube.sum(axis=-1)
    gt_gy, gt_gx = np.gradient(gt_map)
    gt_grad = np.hypot(gt_gx, gt_gy)
    boundary_mask = gt_grad >= np.percentile(gt_grad, 75.0)
    rng = np.random.default_rng(seed + sum(ord(c) for c in scheme) + int(round(budget_frac * 1000)))

    pts: list[tuple[int, int]]
    dwell_map: np.ndarray | None = None

    if scheme == "low_dwell_raster":
        pts = [(x, y) for y in range(ny) for x in range(nx)]
        dwell_map = np.full((ny, nx), float(budget_frac), dtype=np.float64)
        recon_cube = _thin_cube_pixelwise(ds.cube, dwell_map, gain, rng)
        recon_map = recon_cube.sum(axis=-1)
    elif scheme == "variable_dwell_event":
        pts = [(x, y) for y in range(ny) for x in range(nx)]
        dwell_map, recon_cube = _allocate_variable_dwell(ds, budget_frac, gain, rng)
        recon_map = recon_cube.sum(axis=-1)
    else:
        if scheme == "uniform_grid":
            pts = _make_uniform_grid(nx, ny, budget)
        elif scheme == "interlaced_leapfrog":
            pts = _build_interlaced_leapfrog(nx, ny, budget)
        elif scheme == "spiral_archimedes":
            pts = _build_spiral_archimedes(nx, ny, budget)
        elif scheme == "lissajous":
            pts = _build_lissajous(nx, ny, budget)
        elif scheme == "random_uniform":
            pts = _build_random_uniform(nx, ny, budget, seed)
        elif scheme == "poisson_disk":
            pts = _build_poisson_disk(nx, ny, budget, seed)
        elif scheme == "gp_ucb_adaptive":
            pts = _build_gp_ucb_adaptive(ds, budget)
        else:
            raise ValueError(f"Unknown scheme: {scheme}")

        recon_map, recon_cube = _reconstruct_rbf_cube(pts, ds.cube, nx, ny)

    map_m = _metrics_pair(gt_map, recon_map)
    b_diff = recon_map[boundary_mask] - gt_map[boundary_mask]
    b_rmse = float(np.sqrt(np.mean(b_diff * b_diff)))
    b_range = float(np.max(gt_map[boundary_mask]) - np.min(gt_map[boundary_mask]))
    boundary_nrmse = float(b_rmse / b_range) if b_range > 0 else 0.0

    gt_cube_range = float(np.max(ds.cube) - np.min(ds.cube))
    cube_rmse = float(np.sqrt(np.mean((recon_cube - ds.cube) ** 2)))
    cube_nrmse = float(cube_rmse / gt_cube_range) if gt_cube_range > 0 else 0.0

    k_metrics: dict[str, dict[str, float]] = {}
    k_rs: list[float] = []
    for edge_name, (lo, hi) in SEI_K_EDGES.items():
        mask = (ds.energy_axis >= lo) & (ds.energy_axis <= hi)
        if np.any(mask):
            em = _metrics_pair(ds.cube[:, :, mask].sum(axis=-1), recon_cube[:, :, mask].sum(axis=-1))
            k_metrics[edge_name] = {"nrmse": round(em["nrmse"], 6), "pearson_r": round(em["pearson_r"], 6)}
            if edge_name in ("C_K", "O_K", "F_K"):
                k_rs.append(em["pearson_r"])

    traj = _trajectory_stats(pts)
    if dwell_map is not None:
        eff_dose_frac = float(np.sum(dwell_map) / total_pixels)
        max_local_dwell = float(np.max(dwell_map))
        mean_local_dwell = float(np.mean(dwell_map))
        pixels_visited = total_pixels
    else:
        eff_dose_frac = float(len(pts) / total_pixels)
        max_local_dwell = 1.0
        mean_local_dwell = 1.0
        pixels_visited = len(pts)

    # Cryo-LN2 organic-SEI D/Dc physics context (200 kV, 100 K, 1 pA, 200 us nominal dwell, 100 nm FOV)
    dose_regime = compute_dose_regimes(
        current_pA=1.0,
        dwell_us=200.0,
        fov_nm=100.0,
        scan_n=max(nx, ny),
        sampled_fraction=(pixels_visited / total_pixels) if dwell_map is None else 1.0,
        dwell_fraction=mean_local_dwell,
    )
    phase_scan_avg = evaluate_phase_ratios(dose_regime.scan_averaged_dose_e_per_a2, kv=200.0, temp_k=100.0)

    row: dict[str, Any] = {
        "scheme": scheme,
        "label": SCHEME_LABELS[scheme],
        "target_budget_frac": round(budget_frac, 4),
        "effective_dose_frac": round(eff_dose_frac, 6),
        "dose_reduction_factor": round(1.0 / max(eff_dose_frac, 1e-9), 2),
        "pixels_visited": pixels_visited,
        "total_pixels": total_pixels,
        "map_nrmse": round(map_m["nrmse"], 6),
        "map_pearson_r": round(map_m["pearson_r"], 6),
        "boundary_nrmse": round(boundary_nrmse, 6),
        "cube_nrmse": round(cube_nrmse, 6),
        "mean_k_edge_r": round(float(np.mean(k_rs)) if k_rs else 0.0, 6),
        "mean_step_px": traj["mean_step_px"],
        "max_step_px": traj["max_step_px"],
        "adj_revisit_frac": traj["adj_revisit_frac"],
        "max_local_dwell_frac": round(max_local_dwell, 4),
        "mean_local_dwell_frac": round(mean_local_dwell, 4),
        "scan_avg_d_over_dc_organic": phase_scan_avg["limiting_dose_over_critical"],
        "k_edge_metrics": k_metrics,
    }
    return {
        "row": row,
        "pts": np.asarray(pts, dtype=np.int64),
        "dwell_map": dwell_map,
        "recon_map": recon_map,
    }


def _plot_trajectories_grid(
    gt_map: np.ndarray,
    vis_results: dict[str, dict[str, Any]],
    vis_budget: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(21.0, 9.2), dpi=300)
    axes_flat = axes.ravel()
    vmin, vmax = float(np.percentile(gt_map, 1)), float(np.percentile(gt_map, 99.5))

    ax0 = axes_flat[0]
    ax0.imshow(gt_map, cmap="gray", vmin=vmin, vmax=vmax)
    ax0.set_title(
        f"Ground Truth (100% Raster)\n{gt_map.shape[0]}x{gt_map.shape[1]} px | Ref Signal",
        fontsize=10,
        fontweight="bold",
    )
    ax0.set_xlabel("x (px)", fontsize=8.5)
    ax0.set_ylabel("y (px)", fontsize=8.5)

    for idx, scheme in enumerate(SCHEME_ORDER, start=1):
        ax = axes_flat[idx]
        res = vis_results[scheme]
        row = res["row"]
        dwell_map = res["dwell_map"]

        if dwell_map is not None:
            im = ax.imshow(dwell_map, cmap="magma", vmin=0.0, vmax=max(0.42, float(np.max(dwell_map))))
            if scheme == "low_dwell_raster":
                # Overlay subtle raster arrow indicators
                for ry in range(3, gt_map.shape[0], 7):
                    ax.annotate(
                        "",
                        xy=(gt_map.shape[1] - 4, ry),
                        xytext=(3, ry),
                        arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.1, "alpha": 0.75},
                    )
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cbar.ax.tick_params(labelsize=7)
            cbar.set_label("dwell", fontsize=7.5)
        else:
            ax.imshow(gt_map, cmap="gray", vmin=vmin, vmax=vmax, alpha=0.55)
            pts = res["pts"].astype(np.float64)
            segments = np.stack([pts[:-1], pts[1:]], axis=1)
            t_norm = np.linspace(0.0, 1.0, len(segments))
            lc = LineCollection(segments, cmap="turbo", norm=plt.Normalize(0, 1), linewidths=1.0, alpha=0.72)
            lc.set_array(t_norm)
            ax.add_collection(lc)
            sc = ax.scatter(
                pts[:, 0],
                pts[:, 1],
                c=np.linspace(0.0, 1.0, len(pts)),
                cmap="turbo",
                s=14,
                edgecolors="black",
                linewidths=0.3,
                zorder=4,
            )
            cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
            cbar.ax.tick_params(labelsize=7)
            cbar.set_label("step", fontsize=7.5)
            ax.set_xlim(-0.5, gt_map.shape[1] - 0.5)
            ax.set_ylim(gt_map.shape[0] - 0.5, -0.5)

        ax.set_title(
            f"{row['label']}\nStep={row['mean_step_px']:.1f}px | MaxDwell={row['max_local_dwell_frac']:.2f}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax.set_xlabel("x (px)", fontsize=8.5)
        if idx % 5 == 0:
            ax.set_ylabel("y (px)", fontsize=8.5)

    fig.suptitle(
        f"STEM Non-Raster vs. Raster Scanning Trajectories at {int(round(100 * vis_budget))}% Equal Dose (id964 Cryo-SEI)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_reconstructions_grid(
    gt_map: np.ndarray,
    vis_results: dict[str, dict[str, Any]],
    vis_budget: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 5, figsize=(21.5, 9.8), dpi=300)
    axes_flat = axes.ravel()
    vmin, vmax = float(np.min(gt_map)), float(np.max(gt_map))

    im0 = axes_flat[0].imshow(gt_map, cmap="viridis", vmin=vmin, vmax=vmax)
    axes_flat[0].set_title(
        f"Ground Truth (100% Dose)\n{gt_map.shape[0]}x{gt_map.shape[1]}x2048 EELS",
        fontsize=9.5,
        fontweight="bold",
    )
    axes_flat[0].set_xlabel("x (px)", fontsize=8.5)
    axes_flat[0].set_ylabel("y (px)", fontsize=8.5)
    c0 = fig.colorbar(im0, ax=axes_flat[0], fraction=0.046, pad=0.03)
    c0.ax.tick_params(labelsize=7)

    for idx, scheme in enumerate(SCHEME_ORDER, start=1):
        ax = axes_flat[idx]
        res = vis_results[scheme]
        row = res["row"]
        im = ax.imshow(res["recon_map"], cmap="viridis", vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.ax.tick_params(labelsize=7)
        ax.set_title(
            f"{row['label']}\nNRMSE={row['map_nrmse']:.3f} | r={row['map_pearson_r']:.3f} | K-r={row['mean_k_edge_r']:.3f}",
            fontsize=9.0,
            fontweight="bold",
        )
        ax.set_xlabel("x (px)", fontsize=8.5)
        if idx % 5 == 0:
            ax.set_ylabel("y (px)", fontsize=8.5)

    fig.suptitle(
        f"Reconstructed Integrated EELS Maps at {int(round(100 * vis_budget))}% Equal Dose (id964 Cryo-SEI)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955], h_pad=2.2)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_tradeoff_dashboard(
    all_rows: list[dict[str, Any]],
    vis_budget: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.5), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # Panel A: Map NRMSE vs Dose Budget
    for scheme in SCHEME_ORDER:
        s_rows = sorted(
            (r for r in all_rows if r["scheme"] == scheme),
            key=lambda r: r["effective_dose_frac"],
        )
        xs = [100.0 * r["effective_dose_frac"] for r in s_rows]
        ys = [r["map_nrmse"] for r in s_rows]
        ax_a.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.0,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
        )
    ax_a.set_title("A. Map NRMSE vs. Electron Dose Budget", fontsize=11.5, fontweight="bold")
    ax_a.set_xlabel("Total Electron Dose (% of Full Raster)", fontsize=10)
    ax_a.set_ylabel("Map NRMSE (lower is better)", fontsize=10)
    ax_a.grid(alpha=0.28)
    ax_a.legend(fontsize=8.2, ncol=2, loc="upper right", frameon=True)

    # Panel B: Chemical K-Edge Pearson r at vis_budget
    vis_rows = [r for r in all_rows if abs(r["target_budget_frac"] - vis_budget) < 1e-6]
    vis_by_scheme = {r["scheme"]: r for r in vis_rows}
    x_idx = np.arange(len(SCHEME_ORDER))
    width = 0.25
    edge_colors = {"C_K": "#1d4ed8", "O_K": "#059669", "F_K": "#d97706"}
    for offset, edge_name in zip((-width, 0.0, width), ("C_K", "O_K", "F_K")):
        vals = [vis_by_scheme[s]["k_edge_metrics"][edge_name]["pearson_r"] for s in SCHEME_ORDER]
        ax_b.bar(
            x_idx + offset,
            vals,
            width=width,
            color=edge_colors[edge_name],
            label=edge_name.replace("_", " "),
            alpha=0.9,
        )
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels([SCHEME_LABELS[s] for s in SCHEME_ORDER], rotation=28, ha="right", fontsize=8.2)
    ax_b.set_ylim(0.0, 1.05)
    ax_b.set_title(
        f"B. Chemical K-Edge Correlation at {int(round(100 * vis_budget))}% Equal Dose",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_b.set_ylabel("Spatial Pearson r (higher is better)", fontsize=10)
    ax_b.grid(axis="y", alpha=0.28)
    ax_b.legend(fontsize=9, loc="lower right", frameon=True)

    # Panel C: Hardware Motion vs Accuracy (with non-overlapping manual callouts)
    c_offsets: dict[str, tuple[int, int, str]] = {
        "low_dwell_raster": (12, 14, "left"),
        "variable_dwell_event": (12, -8, "left"),
        "spiral_archimedes": (10, -10, "left"),
        "lissajous": (12, 10, "left"),
        "uniform_grid": (-10, -14, "right"),
        "gp_ucb_adaptive": (-12, 16, "right"),
        "random_uniform": (10, 12, "left"),
        "poisson_disk": (10, -12, "left"),
        "interlaced_leapfrog": (8, 12, "left"),
    }
    for scheme in SCHEME_ORDER:
        r = vis_by_scheme[scheme]
        x_val = max(r["mean_step_px"], 0.8)
        y_val = r["map_nrmse"]
        ax_c.scatter(x_val, y_val, s=110, color=SCHEME_COLORS[scheme], edgecolors="black", linewidth=0.8, zorder=4)
        dx, dy, ha = c_offsets[scheme]
        ax_c.annotate(
            SCHEME_LABELS[scheme],
            xy=(x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.1,
            ha=ha,
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.75},
            color="#111827",
        )
    ax_c.set_xscale("log")
    x_steps = [max(r["mean_step_px"], 0.8) for r in vis_rows]
    ax_c.set_xlim(min(x_steps) * 0.58, max(x_steps) * 2.5)
    ax_c.set_ylim(-0.012, max(r["map_nrmse"] for r in vis_rows) * 1.24)
    ax_c.set_title(
        f"C. Hardware Motion vs. Map Error ({int(round(100 * vis_budget))}% Equal Dose)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_c.set_xlabel("Mean Probe Step Distance (px, log scale — lower = smoother coils)", fontsize=9.5)
    ax_c.set_ylabel("Map NRMSE (lower is better)", fontsize=10)
    ax_c.grid(True, which="both", alpha=0.25)

    # Panel D: Max Local Dwell vs Chemical Fidelity (clean staggered vertical callouts)
    d_low = [s for s in SCHEME_ORDER if vis_by_scheme[s]["max_local_dwell_frac"] < 0.99]
    for s in d_low:
        r = vis_by_scheme[s]
        x_val = r["max_local_dwell_frac"]
        y_val = r["mean_k_edge_r"]
        ax_d.scatter(x_val, y_val, s=110, color=SCHEME_COLORS[s], edgecolors="black", linewidth=0.8, zorder=4)
        dy = -14 if s == "low_dwell_raster" else 6
        dx = -8 if (s == "low_dwell_raster" and x_val >= 0.35) else 8
        ha = "right" if (s == "low_dwell_raster" and x_val >= 0.35) else "left"
        ax_d.annotate(
            SCHEME_LABELS[s],
            xy=(x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            ha=ha,
            color="#111827",
        )

    d_high = sorted(
        (s for s in SCHEME_ORDER if vis_by_scheme[s]["max_local_dwell_frac"] >= 0.99),
        key=lambda s: vis_by_scheme[s]["mean_k_edge_r"],
        reverse=True,
    )
    y_slots = np.linspace(0.95, 0.25, len(d_high))
    for slot_y, s in zip(y_slots, d_high):
        r = vis_by_scheme[s]
        x_val = r["max_local_dwell_frac"]
        y_val = r["mean_k_edge_r"]
        ax_d.scatter(x_val, y_val, s=110, color=SCHEME_COLORS[s], edgecolors="black", linewidth=0.8, zorder=4)
        ax_d.annotate(
            f"{SCHEME_LABELS[s]} ({y_val:.3f})",
            xy=(x_val, y_val),
            xytext=(0.74, float(slot_y)),
            textcoords="data",
            fontsize=8.1,
            ha="right",
            va="center",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.8},
            color="#111827",
        )

    ax_d.set_xlim(-0.02, 1.08)
    ax_d.set_ylim(0.0, 1.08)
    ax_d.set_title(
        f"D. Local Beam Dose vs. K-Edge Fidelity ({int(round(100 * vis_budget))}% Equal Dose)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_d.set_xlabel("Max Local Per-Pixel Dwell Fraction (lower = gentler peak radiolysis)", fontsize=9.5)
    ax_d.set_ylabel("Mean K-Edge Pearson r (C, O, F)", fontsize=10)
    ax_d.grid(alpha=0.28)

    fig.suptitle(
        "Multi-Axis STEM Scanning Scheme Benchmark — Equal-Dose Physical & Chemical Trade-offs",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    fieldnames = [
        "scheme",
        "label",
        "target_budget_frac",
        "effective_dose_frac",
        "dose_reduction_factor",
        "pixels_visited",
        "total_pixels",
        "map_nrmse",
        "map_pearson_r",
        "boundary_nrmse",
        "cube_nrmse",
        "C_K_nrmse",
        "C_K_r",
        "O_K_nrmse",
        "O_K_r",
        "F_K_nrmse",
        "F_K_r",
        "mean_k_edge_r",
        "mean_step_px",
        "max_step_px",
        "adj_revisit_frac",
        "max_local_dwell_frac",
        "mean_local_dwell_frac",
        "scan_avg_d_over_dc_organic",
    ]
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            flat = {k: v for k, v in r.items() if k != "k_edge_metrics"}
            for edge_name in ("C_K", "O_K", "F_K"):
                em = r.get("k_edge_metrics", {}).get(edge_name, {})
                flat[f"{edge_name}_nrmse"] = em.get("nrmse", "")
                flat[f"{edge_name}_r"] = em.get("pearson_r", "")
            writer.writerow(flat)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fair equal-dose comparison of 9 STEM scanning schemes.")
    parser.add_argument("--dm4", type=Path, default=DEFAULT_DM4)
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--vis-budget", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    t0 = time.perf_counter()
    ds = load_dm4_cube(args.dm4.expanduser().resolve())
    gain, gain_method = _estimate_gain_adu_per_e(ds.cube, ds.energy_axis, ds.energy_units)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Loaded {ds.name}: shape={ds.cube.shape}, E=[{ds.energy_axis[0]:.2f}, {ds.energy_axis[-1]:.2f}] {ds.energy_units}, "
        f"gain={gain:.4f} ADU/e- ({gain_method})"
    )

    all_rows: list[dict[str, Any]] = []
    vis_results: dict[str, dict[str, Any]] = {}
    gt_map = ds.cube.sum(axis=-1)

    for b_frac in args.budgets:
        for scheme in SCHEME_ORDER:
            res = evaluate_scheme(ds, scheme, b_frac, gain, args.seed)
            all_rows.append(res["row"])
            if abs(b_frac - args.vis_budget) < 1e-6:
                vis_results[scheme] = res

    csv_path = out_dir / "non_raster_summary.csv"
    json_path = out_dir / "non_raster_summary.json"
    _write_csv(all_rows, csv_path)
    json_path.write_text(
        json.dumps(
            {
                "dataset": ds.name,
                "source_path": ds.source_path,
                "shape": list(ds.cube.shape),
                "gain_adu_per_e": gain,
                "gain_method": gain_method,
                "rows": all_rows,
            },
            indent=2,
        )
        + "\n"
    )

    pct = int(round(100 * args.vis_budget))
    traj_png = out_dir / f"scan_trajectories_{pct}pct.png"
    recon_png = out_dir / f"reconstructions_{pct}pct.png"
    dash_png = out_dir / f"multiaxis_tradeoff_dashboard_{pct}pct.png"
    _plot_trajectories_grid(gt_map, vis_results, args.vis_budget, traj_png)
    _plot_reconstructions_grid(gt_map, vis_results, args.vis_budget, recon_png)
    _plot_tradeoff_dashboard(all_rows, args.vis_budget, dash_png)

    print(f"\n--- {pct}% Equal-Dose Summary ---")
    print(
        f"{'Scheme':<22} | {'Dose%':>6} | {'MapNRMSE':>8} | {'Map r':>6} | {'BndNRMSE':>8} | "
        f"{'MeanK_r':>7} | {'Step(px)':>8} | {'MaxDwell':>8}"
    )
    for scheme in SCHEME_ORDER:
        r = vis_results[scheme]["row"]
        print(
            f"{r['label']:<22} | {100*r['effective_dose_frac']:>5.2f}% | {r['map_nrmse']:>8.4f} | "
            f"{r['map_pearson_r']:>6.4f} | {r['boundary_nrmse']:>8.4f} | {r['mean_k_edge_r']:>7.4f} | "
            f"{r['mean_step_px']:>8.2f} | {r['max_local_dwell_frac']:>8.3f}"
        )

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.2f} s. Outputs saved to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
