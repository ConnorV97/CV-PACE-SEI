"""Chemistry-agnostic active STEM/EELS scanning policies (Layer 2).

Contains zero specimen-specific chemistry constants. Receives only:
  - ``dwell_cap`` (sub-critical per-visit dwell bound from Layer 1),
  - ``feature_fn(energy, spectra_rate)`` (from Layer 1 or unsupervised PCA),
  - async ``acquire_fn(x, y, dwell_fraction)`` and ``budget_check_fn()`` callbacks.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

AcquireFn = Callable[[int, int, float], Awaitable[tuple[np.ndarray, np.ndarray]]]
BudgetCheckFn = Callable[[], Awaitable[float]]
FeatureFn = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, list[str], str]]


@dataclass
class PolicyResult:
    """Acquired trajectories, rate-normalized spectra, and bookkeeping for one live run."""

    policy_name: str
    points: list[tuple[int, int]]
    dwells: list[float]
    energy_axis: np.ndarray
    spectra_rate: np.ndarray
    feature_mode: str
    feature_names: list[str]
    total_effective_dose_units: float
    max_dwell_used: float
    elapsed_s: float


def _corner_points(nx: int, ny: int) -> list[tuple[int, int]]:
    corners = [(0, 0), (nx - 1, 0), (0, ny - 1), (nx - 1, ny - 1)]
    seen: set[tuple[int, int]] = set()
    ordered: list[tuple[int, int]] = []
    for pt in corners:
        if pt not in seen:
            seen.add(pt)
            ordered.append(pt)
    return ordered


def _uniform_grid_points(nx: int, ny: int, n_pts: int) -> list[tuple[int, int]]:
    """Corner-seeded uniform spatial grid matching ``n_pts`` unique pixels."""
    corners = _corner_points(nx, ny)
    if n_pts <= len(corners):
        return corners[:n_pts]

    aspect = nx / max(ny, 1)
    gy = max(2, int(np.floor(np.sqrt(n_pts / aspect))))
    gx = max(2, int(np.floor(n_pts / gy)))
    while gx * gy > n_pts and max(gx, gy) > 2:
        if gx >= gy:
            gx -= 1
        else:
            gy -= 1

    xs = np.unique(np.round(np.linspace(0, nx - 1, gx)).astype(int))
    ys = np.unique(np.round(np.linspace(0, ny - 1, gy)).astype(int))

    seen: set[tuple[int, int]] = set()
    pts: list[tuple[int, int]] = []
    for pt in corners:
        if pt not in seen:
            seen.add(pt)
            pts.append(pt)
    for y in ys:
        for x in xs:
            pt = (int(x), int(y))
            if pt not in seen and len(pts) < n_pts:
                seen.add(pt)
                pts.append(pt)

    if len(pts) < n_pts:
        remaining = [(x, y) for y in range(ny) for x in range(nx) if (x, y) not in seen]
        step = max(1, len(remaining) // max(1, n_pts - len(pts)))
        for pt in remaining[::step]:
            if len(pts) >= n_pts:
                break
            seen.add(pt)
            pts.append(pt)
        if len(pts) < n_pts:
            for pt in remaining:
                if pt not in seen:
                    seen.add(pt)
                    pts.append(pt)
                if len(pts) >= n_pts:
                    break
    return pts[:n_pts]


def _scalar_target(features: np.ndarray) -> np.ndarray:
    """Project standardized (N, F) spectral features to a 1D surrogate target."""
    arr = np.asarray(features, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    mu = arr.mean(axis=0, keepdims=True)
    sd = arr.std(axis=0, keepdims=True)
    z = (arr - mu) / np.maximum(sd, 1e-12)
    if z.shape[1] == 1:
        return z[:, 0]
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    if s[0] > 1e-8:
        pc1 = u[:, 0] * s[0]
        # Orient consistently with mean standardized feature sum
        if float(np.dot(pc1, z.mean(axis=1))) < 0.0:
            pc1 = -pc1
        return pc1
    return z.mean(axis=1)


async def run_uniform_grid_policy(
    nx: int,
    ny: int,
    total_dose_units: float,
    dwell_per_visit: float,
    acquire_fn: AcquireFn,
    policy_name: str = "uniform_grid",
    budget_check_fn: BudgetCheckFn | None = None,
) -> PolicyResult:
    """Non-adaptive corner-seeded uniform grid under a fixed total dose budget."""
    t0 = time.perf_counter()
    total_pixels = int(nx * ny)
    n_pts = min(total_pixels, max(4, int(np.floor(total_dose_units / max(dwell_per_visit, 1e-6) + 1e-9))))
    d_visit = float(min(dwell_per_visit, (total_dose_units - 1e-4) / max(n_pts, 1)))
    d_visit = max(min(d_visit, 1.0), 1e-4)

    grid_pts = _uniform_grid_points(nx, ny, n_pts)
    points: list[tuple[int, int]] = []
    dwells: list[float] = []
    spectra_list: list[np.ndarray] = []
    energy_axis: np.ndarray | None = None

    for idx, (px, py) in enumerate(grid_pts):
        if budget_check_fn is not None and (idx % 32 == 0):
            remaining = await budget_check_fn()
            if remaining < d_visit - 1e-9:
                break
        e_ax, spec = await acquire_fn(int(px), int(py), d_visit)
        if energy_axis is None:
            energy_axis = np.asarray(e_ax, dtype=np.float64)
        points.append((int(px), int(py)))
        dwells.append(d_visit)
        spectra_list.append(np.asarray(spec, dtype=np.float64))

    assert energy_axis is not None
    return PolicyResult(
        policy_name=policy_name,
        points=points,
        dwells=dwells,
        energy_axis=energy_axis,
        spectra_rate=np.vstack(spectra_list),
        feature_mode="none_non_adaptive",
        feature_names=[],
        total_effective_dose_units=float(sum(dwells)),
        max_dwell_used=float(max(dwells)) if dwells else 0.0,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )


async def run_dose_capped_gp_ucb_policy(
    nx: int,
    ny: int,
    total_dose_units: float,
    dwell_cap: float,
    acquire_fn: AcquireFn,
    feature_fn: FeatureFn,
    policy_name: str = "pace_gp_ucb",
    init_frac: float = 0.25,
    batch_size: int | None = None,
    budget_check_fn: BudgetCheckFn | None = None,
    seed: int = 42,
) -> PolicyResult:
    """Closed-loop GP-UCB active spectroscopy gated by a sub-critical per-visit dwell cap."""
    t0 = time.perf_counter()
    total_pixels = int(nx * ny)
    n_pts = min(total_pixels, max(8, int(np.floor(total_dose_units / max(dwell_cap, 1e-6) + 1e-9))))
    d_visit = float(min(dwell_cap, (total_dose_units - 1e-4) / max(n_pts, 1)))
    d_visit = max(min(d_visit, 1.0), 1e-4)

    n_init = min(n_pts, max(8, int(round(float(init_frac) * n_pts))))
    init_pts = _uniform_grid_points(nx, ny, n_init)

    points: list[tuple[int, int]] = []
    dwells: list[float] = []
    spectra_list: list[np.ndarray] = []
    taken: set[tuple[int, int]] = set()
    energy_axis: np.ndarray | None = None

    # Phase 1: Uniform survey
    for px, py in init_pts:
        e_ax, spec = await acquire_fn(int(px), int(py), d_visit)
        if energy_axis is None:
            energy_axis = np.asarray(e_ax, dtype=np.float64)
        pt = (int(px), int(py))
        points.append(pt)
        taken.add(pt)
        dwells.append(d_visit)
        spectra_list.append(np.asarray(spec, dtype=np.float64))

    assert energy_axis is not None

    gx, gy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    grid_norm = np.column_stack([gx.ravel() / max(nx - 1, 1), gy.ravel() / max(ny - 1, 1)])
    batch = int(batch_size) if batch_size is not None else max(4, n_pts // 25)
    refit_every = max(32, n_pts // 5)
    last_fit_n = -1
    fitted_kernel = None
    last_fmode = "unsupervised_pca"
    last_fnames: list[str] = []

    # Phase 2: Closed-loop GP-UCB adaptive refinement
    while len(points) < n_pts:
        if budget_check_fn is not None:
            remaining = await budget_check_fn()
            max_affordable = int(np.floor(remaining / d_visit + 1e-9))
            if max_affordable <= 0:
                break
        else:
            max_affordable = n_pts - len(points)

        z_feat, last_fnames, last_fmode = feature_fn(energy_axis, np.asarray(spectra_list, dtype=np.float64))
        y_raw = _scalar_target(z_feat)
        y_sd = float(np.std(y_raw))
        y_scaled = (y_raw - float(np.mean(y_raw))) / max(y_sd, 1e-9)

        pts_arr = np.asarray(points, dtype=np.float64)
        pts_norm = np.column_stack([pts_arr[:, 0] / max(nx - 1, 1), pts_arr[:, 1] / max(ny - 1, 1)])

        if fitted_kernel is None or (len(points) - last_fit_n) >= refit_every:
            k0 = ConstantKernel(1.0, (0.1, 10.0)) * Matern(
                length_scale=0.18, length_scale_bounds=(0.03, 0.8), nu=1.5
            ) + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-4, 1.0))
            gp = GaussianProcessRegressor(
                kernel=k0,
                n_restarts_optimizer=0,
                random_state=seed,
                normalize_y=False,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                gp.fit(pts_norm, y_scaled)
            fitted_kernel = gp.kernel_
            last_fit_n = len(points)
        else:
            gp = GaussianProcessRegressor(kernel=fitted_kernel, optimizer=None, normalize_y=False)
            gp.fit(pts_norm, y_scaled)

        mu_flat, sig_flat = gp.predict(grid_norm, return_std=True)
        mu_img = mu_flat.reshape(ny, nx)
        sig_img = np.maximum(sig_flat.reshape(ny, nx), 0.0)
        g_y, g_x = np.gradient(mu_img)
        grad_mag = np.hypot(g_x, g_y)
        norm_grad = grad_mag / max(float(np.max(grad_mag)), 1e-12)

        acq_map = sig_img * (1.0 + 1.5 * norm_grad)
        for sx, sy in taken:
            acq_map[sy, sx] = -np.inf

        take = min(batch, n_pts - len(points), max_affordable)
        chosen: list[tuple[int, int]] = []
        for _ in range(take):
            flat_idx = int(np.argmax(acq_map))
            by, bx = divmod(flat_idx, nx)
            if not np.isfinite(acq_map[by, bx]):
                break
            pt = (int(bx), int(by))
            if pt in taken:
                break
            chosen.append(pt)
            taken.add(pt)
            acq_map *= 1.0 - np.exp(-((gx - bx) ** 2 + (gy - by) ** 2) / 8.0)
            acq_map[by, bx] = -np.inf

        if not chosen:
            break

        for px, py in chosen:
            _, spec = await acquire_fn(int(px), int(py), d_visit)
            points.append((int(px), int(py)))
            dwells.append(d_visit)
            spectra_list.append(np.asarray(spec, dtype=np.float64))

    # Extract final feature metadata if Phase 2 made 0 iterations
    if not last_fnames and len(spectra_list) > 0:
        _, last_fnames, last_fmode = feature_fn(energy_axis, np.asarray(spectra_list, dtype=np.float64))

    return PolicyResult(
        policy_name=policy_name,
        points=points,
        dwells=dwells,
        energy_axis=energy_axis,
        spectra_rate=np.vstack(spectra_list),
        feature_mode=last_fmode,
        feature_names=last_fnames,
        total_effective_dose_units=float(sum(dwells)),
        max_dwell_used=float(max(dwells)) if dwells else 0.0,
        elapsed_s=round(time.perf_counter() - t0, 3),
    )
