#!/usr/bin/env python3
"""Damage-aware dose-sweep benchmark of STEM scanning schemes on cryo-SEI EELS (PACE-SEI v2).

Upgrades over ``compare_non_raster_scans.py`` (v1):
  * Dose-damage forward model (``src/beam_damage.py``): element-specific radiolysis with cryo
    critical doses, damage integrated over the dwell, and order/time-dependent spill-over.
  * Dose-starved regime: count-scaled id964 (~400 C-K electrons per full-dwell pixel) and the
    naturally low-count held-out session id1385, in addition to the recorded (count-rich) id964.
  * Full dose sweep (default 1-40 %), several random seeds, mean +/- std.
  * Chemistry-focused metrics against the *pristine* (undamaged, PCA-denoised) truth:
    C/O/F edge-map fidelity, damage bias (retained edge signal), SEI phase-classification
    accuracy overall and at phase boundaries, and dose-to-target (r >= 0.9) summaries.
  * Adaptive scheme driven by *measured* (noisy, damaged) data - no ground-truth leakage.
  * Identical reconstruction for every scheme: per-pixel dwell-weighted averaging followed by
    the same smoothed thin-plate-spline interpolation of the edge maps.

Run (from the idea root):
  mcp_servers/dtmicroscope-mcp/.venv/bin/python scripts/damage_aware_scan_benchmark.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

IDEA_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(IDEA_ROOT / "scripts"), str(IDEA_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from beam_damage import (  # noqa: E402
    EDGE_SEGMENTS,
    DamageParams,
    DamageSimulator,
    edge_integrals,
    pca_denoise,
    reconstruct_spectral_cube,
    scan_step_metrics,
    spectral_cube_metrics,
)
from benchmark_active_eels import _make_uniform_grid, load_dm4_cube  # noqa: E402
from compare_non_raster_scans import (  # noqa: E402
    _build_interlaced_leapfrog,
    _build_lissajous,
    _build_poisson_disk,
    _build_random_uniform,
    _build_spiral_archimedes,
    _estimate_gain_adu_per_e,
)
from sei_physics import validate_acquisition_plan  # noqa: E402

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA = IDEA_ROOT / "data"
DEFAULT_OUT = IDEA_ROOT / "results" / "damage_aware_benchmark"
CHEM_EDGES = ("C_K", "O_K", "F_K")

SCHEMES: dict[str, dict[str, str]] = {
    "low_dwell_raster": {"label": "Low-Dwell Raster", "color": "#475569"},
    "uniform_grid": {"label": "Uniform Grid", "color": "#2563eb"},
    "interlaced_leapfrog": {"label": "Interlaced Leapfrog", "color": "#0891b2"},
    "spiral_archimedes": {"label": "Archimedes Spiral", "color": "#059669"},
    "lissajous": {"label": "Lissajous Curve", "color": "#65a30d"},
    "random_uniform": {"label": "Random Sub-Sample", "color": "#94a3b8"},
    "poisson_disk": {"label": "Poisson-Disk (Blue)", "color": "#7c3aed"},
    "poisson_dose_capped": {"label": "Poisson-Disk, Dose-Capped (new)", "color": "#c026d3"},
    "gp_ucb_measured": {"label": "GP-UCB Adaptive (measured)", "color": "#dc2626"},
    "gp_ucb_dose_capped": {"label": "GP-UCB Dose-Capped (PACE-SEI, new)", "color": "#7f1d1d"},
    "variable_dwell_event": {"label": "Variable-Dwell Event", "color": "#ea580c"},
    "hybrid_scout_refine": {"label": "Scout + Boundary Refine (new)", "color": "#b45309"},
}


# ----------------------------------------------------------------------------- scenario setup
class Scenario:
    def __init__(
        self,
        key: str,
        label: str,
        dm4: Path,
        starved_target_e: float | None,
        split: str,
        rank: int,
        params: DamageParams,
    ):
        ds = load_dm4_cube(dm4)
        self.key, self.label, self.name, self.split = key, label, ds.name, split
        self.energy = ds.energy_axis
        gain, _ = _estimate_gain_adu_per_e(ds.cube, ds.energy_axis, ds.energy_units)
        self.pristine = pca_denoise(np.clip(ds.cube, 0.0, None), rank)
        self.ny, self.nx, _ = self.pristine.shape
        flat = self.pristine.reshape(-1, self.pristine.shape[-1])
        self.truth = {k: v.reshape(self.ny, self.nx) for k, v in edge_integrals(flat, self.energy).items()}
        c_e_full = float(np.mean(self.truth["C_K"])) / gain
        scale = 1.0 if starved_target_e is None else min(1.0, starved_target_e / max(c_e_full, 1e-9))
        self.params = DamageParams(**{**params.__dict__, "gain": gain, "count_scale": scale, "dc": dict(params.dc)})
        self.c_k_electrons_full_dwell = c_e_full * scale
        # SEI phase labels from pristine chemistry
        feats = np.stack([self.truth[e].ravel() for e in CHEM_EDGES], axis=1)
        self.f_mu, self.f_sd = feats.mean(axis=0), feats.std(axis=0) + 1e-12
        self.km = KMeans(n_clusters=3, n_init=10, random_state=0).fit((feats - self.f_mu) / self.f_sd)
        self.labels = self.km.labels_.reshape(self.ny, self.nx)
        lab = self.labels
        bnd = np.zeros_like(lab, dtype=bool)
        bnd[:-1, :] |= lab[:-1, :] != lab[1:, :]
        bnd[1:, :] |= lab[1:, :] != lab[:-1, :]
        bnd[:, :-1] |= lab[:, :-1] != lab[:, 1:]
        bnd[:, 1:] |= lab[:, 1:] != lab[:, :-1]
        self.boundary = bnd

    def info(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "label": self.label,
            "split": self.split,
            "dataset": self.name,
            "shape": [self.ny, self.nx, int(self.energy.size)],
            "gain_adu_per_e": self.params.gain,
            "count_scale": round(self.params.count_scale, 6),
            "c_k_electrons_per_full_dwell_pixel": round(self.c_k_electrons_full_dwell, 1),
            "boundary_pixel_frac": round(float(self.boundary.mean()), 4),
            "phase_fractions": [round(float((self.labels == k).mean()), 4) for k in range(3)],
        }


# ----------------------------------------------------------------------------- measurement helpers
def _edge_values(spectra: np.ndarray, energy: np.ndarray) -> dict[str, np.ndarray]:
    return edge_integrals(spectra, energy)


class Acquisition:
    """Collects (x, y, dwell, edge values, full spectra) for every visit of one scheme run."""

    def __init__(self, sc: Scenario, rng: np.random.Generator):
        self.sc = sc
        self.sim = DamageSimulator(sc.pristine, sc.energy, sc.params, rng)
        self.x: list[np.ndarray] = []
        self.y: list[np.ndarray] = []
        self.d: list[np.ndarray] = []
        self.spectra: list[np.ndarray] = []
        self.vals: dict[str, list[np.ndarray]] = {k: [] for k in EDGE_SEGMENTS}

    def visit(self, pts: list[tuple[int, int]] | np.ndarray, dwell) -> dict[str, np.ndarray]:
        arr = np.asarray(pts, dtype=np.int64).reshape(-1, 2)
        dw = np.broadcast_to(np.asarray(dwell, dtype=np.float64), (len(arr),)).copy()
        spectra = self.sim.measure(arr[:, 0], arr[:, 1], dw)
        ev = _edge_values(spectra, self.sc.energy)
        self.x.append(arr[:, 0])
        self.y.append(arr[:, 1])
        self.d.append(dw)
        self.spectra.append(spectra)
        for k in ev:
            self.vals[k].append(ev[k])
        return ev

    def pixel_table(self) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Dwell-weighted average edge values and 2,048-ch spectra per unique visited pixel."""
        x, y, d = np.concatenate(self.x), np.concatenate(self.y), np.concatenate(self.d)
        flat = y * self.sc.nx + x
        uniq, inv = np.unique(flat, return_inverse=True)
        wsum = np.bincount(inv, weights=d)
        out = {}
        for k, lst in self.vals.items():
            v = np.concatenate(lst)
            out[k] = np.bincount(inv, weights=v * d) / wsum
        spec_all = np.concatenate(self.spectra, axis=0)
        spec_sum = np.zeros((len(uniq), spec_all.shape[1]), dtype=np.float64)
        np.add.at(spec_sum, inv, spec_all * d[:, None])
        spec_avg = spec_sum / wsum[:, None]
        return uniq % self.sc.nx, uniq // self.sc.nx, out, wsum, spec_avg

    def step_metrics(self) -> dict[str, float]:
        return scan_step_metrics(np.concatenate(self.x), np.concatenate(self.y))


def reconstruct_from_table(
    sc: Scenario,
    px: np.ndarray,
    py: np.ndarray,
    vals: dict[str, np.ndarray],
    smoothing: float,
) -> dict[str, np.ndarray]:
    """Identical reconstruction for all schemes: standardized smoothed TPS on edge maps."""
    pts = np.column_stack([px / max(sc.nx - 1, 1), py / max(sc.ny - 1, 1)])
    gx, gy = np.meshgrid(np.arange(sc.nx), np.arange(sc.ny))
    grid = np.column_stack([gx.ravel() / max(sc.nx - 1, 1), gy.ravel() / max(sc.ny - 1, 1)])
    keys = list(EDGE_SEGMENTS)
    v = np.stack([vals[k] for k in keys], axis=1)
    mu, sd = v.mean(axis=0), v.std(axis=0) + 1e-12
    rbf = RBFInterpolator(pts, (v - mu) / sd, kernel="thin_plate_spline", smoothing=smoothing)
    rec = rbf(grid) * sd + mu
    return {k: rec[:, i].reshape(sc.ny, sc.nx) for i, k in enumerate(keys)}


# ----------------------------------------------------------------------------- scheme drivers
def _raster_pts(sc: Scenario) -> list[tuple[int, int]]:
    return [(x, y) for y in range(sc.ny) for x in range(sc.nx)]


def _dose_cap_dwell(sc: Scenario, cap_frac_of_dc: float) -> float:
    return float(min(1.0, cap_frac_of_dc * sc.params.dc["C_K"] / sc.params.full_dwell_dose))


def run_gp_ucb_measured(sc: Scenario, acq: Acquisition, budget_px: int, dwell: float) -> None:
    nx, ny = sc.nx, sc.ny
    n_init = max(6, int(round(0.25 * budget_px)))
    init = _make_uniform_grid(nx, ny, n_init)
    ev = acq.visit(init, dwell)
    sampled = list(init)
    taken = set(sampled)
    y_obs = list(ev["C_K"])
    gx, gy = np.meshgrid(np.arange(nx, dtype=float), np.arange(ny, dtype=float))
    grid = np.column_stack([gx.ravel() / max(nx - 1, 1), gy.ravel() / max(ny - 1, 1)])
    batch = max(4, budget_px // 25)
    kernel = None
    while len(sampled) < budget_px:
        p = np.asarray(sampled, dtype=float)
        pn = np.column_stack([p[:, 0] / max(nx - 1, 1), p[:, 1] / max(ny - 1, 1)])
        yv = np.asarray(y_obs)
        ys = (yv - yv.mean()) / (yv.std() + 1e-9)
        if kernel is None or len(sampled) % max(40, budget_px // 4) < batch:
            k0 = ConstantKernel(1.0, (0.1, 10.0)) * Matern(0.18, (0.03, 0.8), nu=1.5) + WhiteKernel(0.1, (1e-4, 1.0))
            gp = GaussianProcessRegressor(k0, n_restarts_optimizer=0, random_state=0).fit(pn, ys)
            kernel = gp.kernel_
        else:
            gp = GaussianProcessRegressor(kernel, optimizer=None).fit(pn, ys)
        mu, sig = gp.predict(grid, return_std=True)
        mu, sig = mu.reshape(ny, nx), sig.reshape(ny, nx)
        g1, g0 = np.gradient(mu)
        grad = np.hypot(g0, g1)
        acq_map = sig * (1.0 + 1.5 * grad / (grad.max() + 1e-12))
        # damage-aware: discourage pixels already pre-dosed by spill-over from earlier visits
        for sx, sy in taken:
            acq_map[sy, sx] = -np.inf
        chosen = []
        for _ in range(min(batch, budget_px - len(sampled))):
            idx = int(np.argmax(acq_map))
            by, bx = divmod(idx, nx)
            if not np.isfinite(acq_map[by, bx]):
                break
            chosen.append((bx, by))
            taken.add((bx, by))
            acq_map *= 1.0 - np.exp(-((gx - bx) ** 2 + (gy - by) ** 2) / 8.0)
            acq_map[by, bx] = -np.inf
        if not chosen:
            break
        ev = acq.visit(chosen, dwell)
        sampled.extend(chosen)
        y_obs.extend(list(ev["C_K"]))


def run_variable_dwell(sc: Scenario, acq: Acquisition, budget_frac: float) -> None:
    n = sc.nx * sc.ny
    d_min = max(0.004, 0.30 * budget_frac)
    d_max = min(1.0, 4.0 * budget_frac)
    pts = _raster_pts(sc)
    ev = acq.visit(pts, d_min)
    m = gaussian_filter((ev["C_K"] + ev["O_K"] + ev["F_K"]).reshape(sc.ny, sc.nx), 1.0)
    g1, g0 = np.gradient(m)
    grad = np.hypot(g0, g1)
    w = 0.35 * (m - m.min()) / (np.ptp(m) + 1e-12) + 0.65 * grad / (grad.max() + 1e-12) + 1e-4
    remaining = budget_frac * n - d_min * n
    extra = np.zeros(n)
    free = np.ones(n, dtype=bool)
    wf = w.ravel()
    for _ in range(30):
        if remaining <= 1e-9 or not free.any():
            break
        add = remaining * wf * free / (wf * free).sum()
        nxt = extra + add
        over = nxt > (d_max - d_min)
        if not over.any():
            extra = nxt
            break
        nxt[over] = d_max - d_min
        free &= ~over
        extra = nxt
        remaining = budget_frac * n - d_min * n - extra.sum()
    sel = extra > 1e-6
    arr = np.asarray(pts)[sel]
    acq.visit(arr, extra[sel])


def run_hybrid(sc: Scenario, acq: Acquisition, budget_frac: float, refine_dwell: float, rng: np.random.Generator) -> None:
    n = sc.nx * sc.ny
    d_scout = 0.3 * budget_frac
    pts = _raster_pts(sc)
    ev = acq.visit(pts, d_scout)
    refine_units = budget_frac * n - d_scout * n
    m_ref = int(min(n, np.floor(refine_units / refine_dwell)))
    d_ref = refine_units / max(m_ref, 1)
    c = gaussian_filter(ev["C_K"].reshape(sc.ny, sc.nx), 1.0)
    o = gaussian_filter((ev["O_K"] + ev["F_K"]).reshape(sc.ny, sc.nx), 1.0)
    score = np.zeros_like(c)
    for mp in (c, o):
        g1, g0 = np.gradient(mp)
        gm = np.hypot(g0, g1)
        score += gm / (gm.max() + 1e-12)
    score += 0.05 * rng.random(score.shape)  # tie-break
    order = np.argsort(score.ravel())[::-1][:m_ref]
    # visit refine pixels in a scattered (non-adjacent) order to limit spill-over build-up
    order = order[np.argsort(rng.random(len(order)))]
    arr = np.column_stack([order % sc.nx, order // sc.nx])
    acq.visit(arr, d_ref)


def run_scheme(
    sc: Scenario,
    scheme: str,
    budget_frac: float,
    seed: int,
    cap_frac: float,
    smoothing: float,
    pca_rank: int = 8,
    want_example: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed * 7919 + sum(map(ord, scheme)) + int(budget_frac * 1e4))
    acq = Acquisition(sc, rng)
    n = sc.nx * sc.ny
    budget_px = max(6, int(round(budget_frac * n)))
    d_cap = _dose_cap_dwell(sc, cap_frac)

    if scheme == "low_dwell_raster":
        acq.visit(_raster_pts(sc), budget_frac)
    elif scheme == "uniform_grid":
        acq.visit(_make_uniform_grid(sc.nx, sc.ny, budget_px), 1.0)
    elif scheme == "interlaced_leapfrog":
        acq.visit(_build_interlaced_leapfrog(sc.nx, sc.ny, budget_px), 1.0)
    elif scheme == "spiral_archimedes":
        acq.visit(_build_spiral_archimedes(sc.nx, sc.ny, budget_px), 1.0)
    elif scheme == "lissajous":
        acq.visit(_build_lissajous(sc.nx, sc.ny, budget_px), 1.0)
    elif scheme == "random_uniform":
        acq.visit(_build_random_uniform(sc.nx, sc.ny, budget_px, seed), 1.0)
    elif scheme == "poisson_disk":
        acq.visit(_build_poisson_disk(sc.nx, sc.ny, budget_px, seed), 1.0)
    elif scheme == "poisson_dose_capped":
        m = int(min(n, max(6, round(budget_frac * n / d_cap))))
        acq.visit(_build_poisson_disk(sc.nx, sc.ny, m, seed), budget_frac * n / m)
    elif scheme == "gp_ucb_measured":
        run_gp_ucb_measured(sc, acq, budget_px, 1.0)
    elif scheme == "gp_ucb_dose_capped":
        m = int(min(n, max(6, round(budget_frac * n / d_cap))))
        run_gp_ucb_measured(sc, acq, m, budget_frac * n / m)
    elif scheme == "variable_dwell_event":
        run_variable_dwell(sc, acq, budget_frac)
    elif scheme == "hybrid_scout_refine":
        run_hybrid(sc, acq, budget_frac, d_cap, rng)
    else:
        raise ValueError(scheme)

    px, py, vals, _, spec_avg = acq.pixel_table()
    rec = reconstruct_from_table(sc, px, py, vals, smoothing)
    rec_cube_raw, rec_cube_pca8 = reconstruct_spectral_cube(
        px, py, spec_avg, sc.nx, sc.ny, smoothing=smoothing, pca_rank=pca_rank
    )
    rec_edges_pca8 = {
        k: v.reshape(sc.ny, sc.nx)
        for k, v in edge_integrals(rec_cube_pca8.reshape(-1, rec_cube_pca8.shape[-1]), sc.energy).items()
    }
    raw_cube_m = spectral_cube_metrics(sc.pristine, rec_cube_raw)
    pca8_cube_m = spectral_cube_metrics(sc.pristine, rec_cube_pca8)
    step_m = acq.step_metrics()
    dose_map = acq.sim.deposited_dose_map()
    max_local_dose = float(dose_map.max())
    used = acq.sim.total_electron_units / n

    sco = score(sc, rec)
    sco_pca8 = score(sc, rec_edges_pca8)
    err_red = 100.0 * (raw_cube_m["cube_rel_l2_pct"] - pca8_cube_m["cube_rel_l2_pct"]) / max(
        raw_cube_m["cube_rel_l2_pct"], 1e-12
    )

    metrics: dict[str, Any] = {
        "scenario": sc.key,
        "split": sc.split,
        "scheme": scheme,
        "budget_frac": budget_frac,
        "seed": seed,
        "dose_frac_used": round(used, 6),
        "scan_avg_dose_e_A2": round(used * sc.params.full_dwell_dose, 4),
        "max_local_dose_e_A2": round(max_local_dose, 4),
        "local_over_dc_organic": round(max_local_dose / max(sc.params.dc["C_K"], 1e-12), 4),
        "mean_step_px": round(step_m["mean_step_px"], 4),
        "total_path_px": round(step_m["total_path_px"], 2),
        "cube_err_raw_pct": round(raw_cube_m["cube_rel_l2_pct"], 4),
        "cube_err_pca8_pct": round(pca8_cube_m["cube_rel_l2_pct"], 4),
        "pca8_err_reduction_pct": round(err_red, 4),
        "map_nrmse_raw": round(raw_cube_m["map_nrmse"], 6),
        "map_r_raw": round(raw_cube_m["map_r"], 6),
        "map_nrmse_pca8": round(pca8_cube_m["map_nrmse"], 6),
        "map_r_pca8": round(pca8_cube_m["map_r"], 6),
        "chem_r_pca8": round(sco_pca8["chem_r"], 6),
        "chem_nrmse_pca8": round(sco_pca8["chem_nrmse"], 6),
        "phase_acc_pca8": round(sco_pca8["phase_acc"], 6),
        "boundary_phase_acc_pca8": round(sco_pca8["boundary_phase_acc"], 6),
        "C_K_r_pca8": round(sco_pca8["C_K_r"], 6),
        **{k: round(v, 6) for k, v in sco.items()},
    }
    example = {"rec": rec, "score": sco, "rec_pca8": rec_edges_pca8, "score_pca8": sco_pca8, "dose_map": dose_map} if want_example else None
    return {"row": metrics, "example": example}


_WORKER_SCENARIOS: dict[str, Scenario] = {}


def _init_worker(
    scen_specs: list[tuple[str, str, str, float | None, str]],
    rank: int,
    params_dict: dict[str, Any],
) -> None:
    global _WORKER_SCENARIOS
    params = DamageParams(**params_dict)
    _WORKER_SCENARIOS = {
        key: Scenario(key, label, Path(dm4_str), starved, split, rank=rank, params=params)
        for key, label, dm4_str, starved, split in scen_specs
    }


def _run_worker_task(task: tuple[str, str, float, int, float, float, int, bool]) -> dict[str, Any]:
    sc_key, scheme, b, seed, cap_frac, smoothing, pca_rank, want_example = task
    return run_scheme(
        _WORKER_SCENARIOS[sc_key],
        scheme,
        b,
        seed,
        cap_frac,
        smoothing,
        pca_rank=pca_rank,
        want_example=want_example,
    )


# ----------------------------------------------------------------------------- metrics
def _nrmse_r(gt: np.ndarray, pr: np.ndarray) -> tuple[float, float]:
    rng = float(np.ptp(gt)) or 1.0
    nrmse = float(np.sqrt(np.mean((pr - gt) ** 2)) / rng)
    r = float(np.corrcoef(gt.ravel(), pr.ravel())[0, 1]) if np.std(pr) > 0 and np.std(gt) > 0 else 0.0
    return nrmse, r


def score(sc: Scenario, rec: dict[str, np.ndarray]) -> dict[str, float]:
    out: dict[str, float] = {}
    rs, nr = [], []
    for e in CHEM_EDGES:
        n_, r_ = _nrmse_r(sc.truth[e], rec[e])
        out[f"{e}_r"], out[f"{e}_nrmse"] = r_, n_
        out[f"{e}_retained"] = float(rec[e].sum() / max(sc.truth[e].sum(), 1e-12))
        rs.append(r_)
        nr.append(n_)
    out["chem_r"] = float(np.mean(rs))
    out["chem_nrmse"] = float(np.mean(nr))
    feats = np.stack([rec[e].ravel() for e in CHEM_EDGES], axis=1)
    pred = sc.km.predict((feats - sc.f_mu) / sc.f_sd).reshape(sc.ny, sc.nx)
    ok = pred == sc.labels
    out["phase_acc"] = float(ok.mean())
    out["boundary_phase_acc"] = float(ok[sc.boundary].mean()) if sc.boundary.any() else float("nan")
    return out


# ----------------------------------------------------------------------------- plotting
def _agg(rows: list[dict[str, Any]], scen: str, scheme: str, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sub = [r for r in rows if r["scenario"] == scen and r["scheme"] == scheme]
    budgets = sorted({r["budget_frac"] for r in sub})
    m = np.array([np.mean([r[key] for r in sub if r["budget_frac"] == b]) for b in budgets])
    s = np.array([np.std([r[key] for r in sub if r["budget_frac"] == b]) for b in budgets])
    return np.array(budgets), m, s


def plot_sweeps(rows, scenarios, params, out: Path) -> None:
    metrics = [("chem_r", "Mean C/O/F edge-map r  ↑"), ("phase_acc", "SEI phase accuracy  ↑"),
               ("boundary_phase_acc", "Phase accuracy at boundaries  ↑"), ("C_K_retained", "C-K (organic) signal retained  ↑")]
    fig, axes = plt.subplots(len(metrics), len(scenarios), figsize=(5.2 * len(scenarios), 3.3 * len(metrics)), squeeze=False)
    dc_org = params.dc["C_K"]
    for j, sc in enumerate(scenarios):
        for i, (key, ylab) in enumerate(metrics):
            ax = axes[i, j]
            for scheme, meta in SCHEMES.items():
                b, m, s = _agg(rows, sc.key, scheme, key)
                if b.size == 0:
                    continue
                dose = b * params.full_dwell_dose
                lw = 2.4 if scheme in ("gp_ucb_measured", "gp_ucb_dose_capped", "hybrid_scout_refine", "poisson_dose_capped", "low_dwell_raster") else 1.3
                ax.plot(dose, m, "-o", ms=3, lw=lw, color=meta["color"], label=meta["label"])
                ax.fill_between(dose, m - s, m + s, color=meta["color"], alpha=0.12, lw=0)
            ax.axvline(dc_org, color="#b91c1c", ls="--", lw=1)
            ax.set_xscale("log")
            if i == 0:
                ax.set_title(sc.label, fontsize=10, fontweight="bold")
                ax.text(dc_org * 1.04, ax.get_ylim()[0], " organic Dc", color="#b91c1c", fontsize=7, va="bottom")
            if i == len(metrics) - 1:
                ax.set_xlabel("Scan-averaged dose (e⁻/Å²)")
            if j == 0:
                ax.set_ylabel(ylab, fontsize=9)
            ax.grid(alpha=0.25, which="both")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Damage-aware dose sweep (full-dwell dose = {params.full_dwell_dose:g} e⁻/Å², spill-over η={params.eta}, β={params.beta})",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(out, dpi=220)
    plt.close(fig)


def plot_maps(examples: dict[str, Any], sc: Scenario, budget: float, out: Path, use_pca8: bool = False) -> None:
    keys = [k for k in SCHEMES if k in examples]
    if not keys:
        return
    rec_key = "rec_pca8" if use_pca8 else "rec"
    score_key = "score_pca8" if use_pca8 else "score"
    ncol = (len(keys) + 2) // 2  # truth/phases + half the schemes per block
    fig, axes = plt.subplots(4, ncol, figsize=(1.55 * ncol, 7.4))
    vmax = float(np.percentile(sc.truth["C_K"], 99.5))
    dmax = max(float(np.percentile(examples[k]["dose_map"], 99)) for k in keys) or 1.0
    axes[0, 0].imshow(sc.truth["C_K"], cmap="viridis", vmin=0, vmax=vmax)
    axes[0, 0].set_title("Pristine truth\nC-K net", fontsize=7, fontweight="bold")
    axes[1, 0].imshow(sc.labels, cmap="Set2")
    axes[1, 0].set_title("Truth phases", fontsize=7, fontweight="bold")
    slots = [(0, j) for j in range(1, ncol)] + [(2, j) for j in range(ncol)]
    im = None
    for (row, j), k in zip(slots, keys):
        ex = examples[k]
        axes[row, j].imshow(ex[rec_key]["C_K"], cmap="viridis", vmin=0, vmax=vmax)
        import textwrap
        short = SCHEMES[k]["label"].replace(" (PACE-SEI, new)", "*").replace(" (new)", "*").replace(" (measured)", "")
        axes[row, j].set_title("\n".join(textwrap.wrap(short, 20)) + f"\nC-K r={ex[score_key]['C_K_r']:.2f}", fontsize=6.3)
        im = axes[row + 1, j].imshow(ex["dose_map"], cmap="magma", vmin=0, vmax=dmax)
        axes[row + 1, j].set_title(f"dose, max {ex['dose_map'].max():.0f} e⁻/Å²", fontsize=6.3)
    used = {(0, 0), (1, 0)} | {s for s, _ in zip(slots, keys)} | {(r + 1, j) for (r, j), _ in zip(slots, keys)}
    for r in range(4):
        for j in range(ncol):
            axes[r, j].set_xticks([])
            axes[r, j].set_yticks([])
            if (r, j) not in used:
                axes[r, j].axis("off")
    if im is not None:
        fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.01, label="deposited dose (e⁻/Å²)")
    tag = "PCA8-denoised reconstructions" if use_pca8 else "reconstructions"
    fig.suptitle(f"{sc.label}: {tag} and deposited-dose maps at {budget:.0%} budget  (* = new in this work)", fontsize=10, fontweight="bold")
    fig.savefig(out, dpi=220, bbox_inches="tight")
    plt.close(fig)


def dose_to_target(rows, scen: str, scheme: str, key: str, target: float, full_dose: float) -> float | None:
    b, m, _ = _agg(rows, scen, scheme, key)
    if b.size == 0 or np.nanmax(m) < target:
        return None
    if m[0] >= target:
        return float(b[0] * full_dose)
    for i in range(1, len(b)):
        if m[i] >= target > m[i - 1]:
            lb0, lb1 = np.log(b[i - 1]), np.log(b[i])
            t = (target - m[i - 1]) / (m[i] - m[i - 1])
            return float(np.exp(lb0 + t * (lb1 - lb0)) * full_dose)
    return None


def plot_hero_pca8(rows: list[dict[str, Any]], scenarios: list[Scenario], hero_budget: float, out: Path) -> None:
    """Compare raw vs. PCA8 spectral-cube error and hardware mean scan step at hero budget."""
    sub = [r for r in rows if abs(r["budget_frac"] - hero_budget) < 1e-9]
    if not sub:
        return
    schemes = [s for s in SCHEMES if any(r["scheme"] == s for r in sub)]
    labels = [SCHEMES[s]["label"].replace(" (PACE-SEI, new)", " *").replace(" (new)", " *") for s in schemes]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8))
    y = np.arange(len(schemes))
    h = 0.36

    for panel_idx, (title, split_filter) in enumerate(
        [
            (f"Train Cubes @ {hero_budget:.0%}: Spectral Error (%)", "train"),
            (f"Held-Out Zero-Shot @ {hero_budget:.0%}: Spectral Error (%)", "held_out"),
        ]
    ):
        ax = axes[panel_idx]
        sc_keys = {sc.key for sc in scenarios if sc.split == split_filter} or {sc.key for sc in scenarios}
        raw_m, raw_s, pca_m, pca_s = [], [], [], []
        for s in schemes:
            vals = [r for r in sub if r["scheme"] == s and r["scenario"] in sc_keys]
            raw_m.append(float(np.mean([r["cube_err_raw_pct"] for r in vals])))
            raw_s.append(float(np.std([r["cube_err_raw_pct"] for r in vals])))
            pca_m.append(float(np.mean([r["cube_err_pca8_pct"] for r in vals])))
            pca_s.append(float(np.std([r["cube_err_pca8_pct"] for r in vals])))
        ax.barh(y - h / 2, raw_m, height=h, xerr=raw_s, color="#94a3b8", label="Raw Cube Error %", capsize=2)
        ax.barh(y + h / 2, pca_m, height=h, xerr=pca_s, color="#2563eb", label="PCA8 Denoised Error %", capsize=2)
        ax.set_yticks(y)
        ax.set_yticklabels(labels if panel_idx == 0 else [], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Full 2,048-ch Spectral-Cube Rel. L2 Error (%)  ↓")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
        if panel_idx == 0:
            ax.legend(fontsize=8, loc="lower right")

    ax_step = axes[2]
    step_m = [float(np.mean([r["mean_step_px"] for r in sub if r["scheme"] == s])) for s in schemes]
    step_s = [float(np.std([r["mean_step_px"] for r in sub if r["scheme"] == s])) for s in schemes]
    colors = [SCHEMES[s]["color"] for s in schemes]
    ax_step.barh(y, step_m, height=0.58, xerr=step_s, color=colors, capsize=2)
    ax_step.set_yticks(y)
    ax_step.set_yticklabels([], fontsize=8.5)
    ax_step.invert_yaxis()
    ax_step.set_xlabel("Mean Scan Step Distance (px)  ↓")
    ax_step.set_title(f"Hardware Scan Jump @ {hero_budget:.0%}", fontsize=10, fontweight="bold")
    ax_step.grid(axis="x", alpha=0.25)

    fig.suptitle(
        f"Tier-1/2 Hero Benchmark ({hero_budget:.0%} Budget): PCA8 Spectral Fidelity & Scan-Step Cost",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.94))
    fig.savefig(out, dpi=220)
    plt.close(fig)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> tuple[str, bool]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=IDEA_ROOT, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=IDEA_ROOT, text=True).strip())
        return commit, dirty
    except Exception:
        return "unknown", True


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.01, 0.02, 0.05, 0.10, 0.20, 0.40])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--hero-budget", type=float, default=0.10)
    ap.add_argument("--hero-seeds", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--schemes", nargs="+", default=list(SCHEMES))
    ap.add_argument("--scenarios", nargs="+", default=["id945_train", "id964_starved", "id1385_heldout", "id1422_heldout"])
    ap.add_argument("--full-dwell-dose", type=float, default=40.0)
    ap.add_argument("--eta", type=float, default=0.10)
    ap.add_argument("--sigma-px", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=3.0)
    ap.add_argument("--read-noise-e", type=float, default=0.0, help="per-channel RMS detector read noise in electrons (0 = Poisson only)")
    ap.add_argument("--starved-ck-electrons", type=float, default=400.0)
    ap.add_argument("--dose-cap-frac", type=float, default=0.5, help="cap local dose at this fraction of organic Dc")
    ap.add_argument("--smoothing", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=3)
    ap.add_argument("--pca-rank", type=int, default=8)
    ap.add_argument("--vis-budget", type=float, default=0.10)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base = DamageParams(full_dwell_dose=args.full_dwell_dose, eta=args.eta, sigma_px=args.sigma_px, beta=args.beta, tau=args.tau, read_noise_e=args.read_noise_e)
    defs: dict[str, tuple[str, Path, float | None, str]] = {
        "id945_train": ("id945 train (1M LiTFSI)", DATA / "train" / "id945_cryo_1M_LiTFSI_damage_30nm_EELS_HL.dm4", None, "train"),
        "id964_rich": ("id964 count-rich (as recorded)", DATA / "train" / "id964_cryo_1M_LiTFSI_add_electrolyte_CKedge_EELS_HL.dm4", None, "train"),
        "id964_starved": (f"id964 dose-starved (~{args.starved_ck_electrons:g} C-K e⁻/px)", DATA / "train" / "id964_cryo_1M_LiTFSI_add_electrolyte_CKedge_EELS_HL.dm4", args.starved_ck_electrons, "train"),
        "id1385_heldout": ("id1385 held-out (4M LiFSI, low-count)", DATA / "held_out" / "id1385_cryo_4M_LiFSI_CKedge_EELS_HL.dm4", None, "held_out"),
        "id1422_heldout": ("id1422 held-out (Bisalt SEI)", DATA / "held_out" / "id1422_cryo_Bisalt_SEI_CKedge_EELS_HL.dm4", None, "held_out"),
    }
    scen_specs = [(k, defs[k][0], str(defs[k][1]), defs[k][2], defs[k][3]) for k in args.scenarios]
    scenarios = [Scenario(k, lbl, Path(dm4), stv, sp, rank=args.rank, params=base) for k, lbl, dm4, stv, sp in scen_specs]
    for sc in scenarios:
        print("[scenario]", json.dumps(sc.info()))

    vis_sc_key = scenarios[min(1, len(scenarios) - 1)].key
    tasks: list[tuple[str, str, float, int, float, float, int, bool]] = []
    for sc in scenarios:
        for b in args.budgets:
            n_seeds = args.hero_seeds if (args.hero_seeds > 0 and abs(b - args.hero_budget) < 1e-9) else args.seeds
            for scheme in args.schemes:
                for seed in range(n_seeds):
                    want_ex = seed == 0 and abs(b - args.vis_budget) < 1e-9 and sc.key == vis_sc_key
                    tasks.append((sc.key, scheme, float(b), seed, args.dose_cap_frac, args.smoothing, args.pca_rank, want_ex))

    rows: list[dict[str, Any]] = []
    examples: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    print(f"[plan] running {len(tasks)} evaluations (workers={args.workers}, pca_rank={args.pca_rank}, read_noise_e={args.read_noise_e:g})", flush=True)

    if args.workers <= 1:
        sc_map = {sc.key: sc for sc in scenarios}
        for idx, (sc_key, scheme, b, seed, cap_f, sm, pr, want_ex) in enumerate(tasks, 1):
            res = run_scheme(sc_map[sc_key], scheme, b, seed, cap_f, sm, pca_rank=pr, want_example=want_ex)
            rows.append(res["row"])
            if res["example"] is not None:
                examples[scheme] = res["example"]
            if idx % 100 == 0 or idx == len(tasks):
                print(f"  completed {idx}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    else:
        params_dict = {k: v for k, v in base.__dict__.items()}
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(scen_specs, args.rank, params_dict),
        ) as pool:
            futs = [pool.submit(_run_worker_task, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                rows.append(res["row"])
                if res["example"] is not None:
                    examples[res["row"]["scheme"]] = res["example"]
                if idx % 150 == 0 or idx == len(tasks):
                    print(f"  completed {idx}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)

    scen_order = {sc.key: i for i, sc in enumerate(scenarios)}
    scheme_order = {s: i for i, s in enumerate(args.schemes)}
    rows.sort(key=lambda r: (scen_order[r["scenario"]], r["budget_frac"], scheme_order[r["scheme"]], r["seed"]))

    # dose bookkeeping check
    bad = [r for r in rows if abs(r["dose_frac_used"] - r["budget_frac"]) > 0.01 * r["budget_frac"] + 2e-3]
    print(f"[check] runs={len(rows)}  dose-budget violations={len(bad)}")

    runs_csv_path = args.out_dir / "damage_aware_runs.csv"
    with open(runs_csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    pre_gate = {
        "sparse_full_dwell_10pct": validate_acquisition_plan(
            "sparse_full_dwell_10pct",
            current_pA=20.0,
            dwell_us=10.0,
            fov_nm=40.0,
            scan_n=40,
            sampled_fraction=0.10,
            dwell_fraction=1.0,
            probe_fwhm_a=2.0,
            kv=base.kv,
            temp_k=base.temp_k,
            safety_factor=args.dose_cap_frac,
        ),
        "pace_dose_capped_10pct": validate_acquisition_plan(
            "pace_dose_capped_10pct",
            current_pA=20.0,
            dwell_us=10.0,
            fov_nm=40.0,
            scan_n=40,
            sampled_fraction=1.0,
            dwell_fraction=0.03,
            probe_fwhm_a=2.0,
            kv=base.kv,
            temp_k=base.temp_k,
            safety_factor=args.dose_cap_frac,
        ),
    }

    frozen_config = {
        "schemes": args.schemes,
        "budgets": args.budgets,
        "seeds": args.seeds,
        "hero_budget": args.hero_budget,
        "hero_seeds": args.hero_seeds,
        "dose_cap_frac": args.dose_cap_frac,
        "smoothing": args.smoothing,
        "pristine_rank": args.rank,
        "pca_rank": args.pca_rank,
        "damage_params": {k: v for k, v in base.__dict__.items()},
    }
    frozen_sha = hashlib.sha256(json.dumps(frozen_config, sort_keys=True).encode()).hexdigest()

    hero_metrics = (
        "cube_err_raw_pct",
        "cube_err_pca8_pct",
        "pca8_err_reduction_pct",
        "map_nrmse_pca8",
        "chem_r",
        "chem_r_pca8",
        "phase_acc",
        "phase_acc_pca8",
        "max_local_dose_e_A2",
        "mean_step_px",
    )
    hero_table: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    for sc in scenarios:
        hero_table[sc.key] = {}
        for scheme in args.schemes:
            sub = [r for r in rows if r["scenario"] == sc.key and r["scheme"] == scheme and abs(r["budget_frac"] - args.hero_budget) < 1e-9]
            if not sub:
                continue
            hero_table[sc.key][scheme] = {
                m: {
                    "mean": round(float(np.mean([r[m] for r in sub])), 4),
                    "std": round(float(np.std([r[m] for r in sub])), 4),
                    "n": len(sub),
                }
                for m in hero_metrics
            }

    held_out_keys = [sc.key for sc in scenarios if sc.split == "held_out"]
    held_out_zero_shot: dict[str, Any] = {}
    if held_out_keys:
        for scheme in args.schemes:
            sub = [r for r in rows if r["scenario"] in held_out_keys and r["scheme"] == scheme and abs(r["budget_frac"] - args.hero_budget) < 1e-9]
            if sub:
                held_out_zero_shot[scheme] = {
                    m: round(float(np.mean([r[m] for r in sub])), 4) for m in hero_metrics
                }

    summary: dict[str, Any] = {
        "params": {k: v for k, v in base.__dict__.items()},
        "args": {k: str(v) for k, v in vars(args).items()},
        "policy_freeze": {
            "frozen_config": frozen_config,
            "frozen_config_sha256": frozen_sha,
            "train_scenarios": [sc.key for sc in scenarios if sc.split == "train"],
            "held_out_scenarios": held_out_keys,
        },
        "pre_acquisition_dose_gate": pre_gate,
        "scenarios": [sc.info() for sc in scenarios],
        "dose_to_target": {},
        "table_10_40": {},
        "hero_10pct_table": hero_table,
        "held_out_zero_shot_summary": held_out_zero_shot,
    }
    for sc in scenarios:
        d2t = {}
        for scheme in args.schemes:
            d2t[scheme] = {
                f"{key}>={t}": dose_to_target(rows, sc.key, scheme, key, t, base.full_dwell_dose)
                for key in ("chem_r", "phase_acc") for t in (0.6, 0.7, 0.8)
            }
        summary["dose_to_target"][sc.key] = d2t
        tab = {}
        for scheme in args.schemes:
            tab[scheme] = {}
            for b in args.budgets:
                sub = [r for r in rows if r["scenario"] == sc.key and r["scheme"] == scheme and r["budget_frac"] == b]
                tab[scheme][f"{b:g}"] = {
                    k: round(float(np.mean([r[k] for r in sub])), 4)
                    for k in (
                        "chem_r",
                        "chem_r_pca8",
                        "phase_acc",
                        "boundary_phase_acc",
                        "C_K_retained",
                        "F_K_retained",
                        "cube_err_raw_pct",
                        "cube_err_pca8_pct",
                        "mean_step_px",
                        "max_local_dose_e_A2",
                    )
                }
        summary["table_10_40"][sc.key] = tab

    summary_json_path = args.out_dir / "damage_aware_summary.json"
    summary_json_path.write_text(json.dumps(summary, indent=2, default=float))

    sweep_png = args.out_dir / "dose_sweep_damage_aware.png"
    plot_sweeps(rows, scenarios, base, sweep_png)
    vis_sc = scenarios[min(1, len(scenarios) - 1)]
    maps_png = args.out_dir / f"maps_{vis_sc.key}_{int(args.vis_budget * 100)}pct.png"
    maps_pca8_png = args.out_dir / f"maps_{vis_sc.key}_{int(args.vis_budget * 100)}pct_pca8.png"
    if examples:
        plot_maps(examples, vis_sc, args.vis_budget, maps_png)
        plot_maps(examples, vis_sc, args.vis_budget, maps_pca8_png, use_pca8=True)
    hero_png = args.out_dir / "hero_10pct_pca8_comparison.png"
    plot_hero_pca8(rows, scenarios, args.hero_budget, hero_png)

    git_commit, git_dirty = _git_info()
    code_files = [
        IDEA_ROOT / "src" / "beam_damage.py",
        IDEA_ROOT / "src" / "sei_physics.py",
        IDEA_ROOT / "scripts" / "damage_aware_scan_benchmark.py",
        IDEA_ROOT / "scripts" / "compare_non_raster_scans.py",
        IDEA_ROOT / "scripts" / "benchmark_active_eels.py",
    ]
    artifact_files = [p for p in (runs_csv_path, summary_json_path, sweep_png, maps_png, maps_pca8_png, hero_png) if p.exists()]
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "frozen_config": frozen_config,
        "frozen_config_sha256": frozen_sha,
        "code_sha256": {str(p.relative_to(IDEA_ROOT)): _sha256_file(p) for p in code_files if p.exists()},
        "artifact_sha256": {p.name: _sha256_file(p) for p in artifact_files},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[done] {time.time() - t0:.0f}s -> {args.out_dir} (manifest.json written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
