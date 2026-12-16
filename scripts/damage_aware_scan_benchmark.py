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
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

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

from beam_damage import EDGE_SEGMENTS, DamageParams, DamageSimulator, edge_integrals, pca_denoise  # noqa: E402
from benchmark_active_eels import _make_uniform_grid, load_dm4_cube  # noqa: E402
from compare_non_raster_scans import (  # noqa: E402
    _build_interlaced_leapfrog,
    _build_lissajous,
    _build_poisson_disk,
    _build_random_uniform,
    _build_spiral_archimedes,
    _estimate_gain_adu_per_e,
)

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
    def __init__(self, key: str, label: str, dm4: Path, starved_target_e: float | None, rank: int, params: DamageParams):
        ds = load_dm4_cube(dm4)
        self.key, self.label, self.name = key, label, ds.name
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
    """Collects (x, y, dwell, edge values) for every visit of one scheme run."""

    def __init__(self, sc: Scenario, rng: np.random.Generator):
        self.sc = sc
        self.sim = DamageSimulator(sc.pristine, sc.energy, sc.params, rng)
        self.x: list[np.ndarray] = []
        self.y: list[np.ndarray] = []
        self.d: list[np.ndarray] = []
        self.vals: dict[str, list[np.ndarray]] = {k: [] for k in EDGE_SEGMENTS}

    def visit(self, pts: list[tuple[int, int]] | np.ndarray, dwell) -> dict[str, np.ndarray]:
        arr = np.asarray(pts, dtype=np.int64).reshape(-1, 2)
        dw = np.broadcast_to(np.asarray(dwell, dtype=np.float64), (len(arr),)).copy()
        spectra = self.sim.measure(arr[:, 0], arr[:, 1], dw)
        ev = _edge_values(spectra, self.sc.energy)
        self.x.append(arr[:, 0])
        self.y.append(arr[:, 1])
        self.d.append(dw)
        for k in ev:
            self.vals[k].append(ev[k])
        return ev

    def pixel_table(self) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray]:
        """Dwell-weighted average per unique pixel (inverse-variance for Poisson data)."""
        x, y, d = np.concatenate(self.x), np.concatenate(self.y), np.concatenate(self.d)
        flat = y * self.sc.nx + x
        uniq, inv = np.unique(flat, return_inverse=True)
        wsum = np.bincount(inv, weights=d)
        out = {}
        for k, lst in self.vals.items():
            v = np.concatenate(lst)
            out[k] = np.bincount(inv, weights=v * d) / wsum
        return uniq % self.sc.nx, uniq // self.sc.nx, out, wsum


def reconstruct(sc: Scenario, acq: Acquisition, smoothing: float) -> dict[str, np.ndarray]:
    """Identical reconstruction for all schemes: standardized smoothed TPS on edge maps."""
    px, py, vals, _ = acq.pixel_table()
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


def run_scheme(sc: Scenario, scheme: str, budget_frac: float, seed: int, cap_frac: float, smoothing: float) -> dict[str, Any]:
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

    rec = reconstruct(sc, acq, smoothing)
    used = acq.sim.total_electron_units / n
    return {"rec": rec, "acq": acq, "dose_frac_used": used}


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


def plot_maps(examples: dict[str, Any], sc: Scenario, budget: float, out: Path) -> None:
    keys = list(SCHEMES)
    ncol = (len(keys) + 2) // 2  # truth/phases + half the schemes per block
    fig, axes = plt.subplots(4, ncol, figsize=(1.55 * ncol, 7.4))
    vmax = float(np.percentile(sc.truth["C_K"], 99.5))
    dmax = max(float(np.percentile(examples[k]["dose_map"], 99)) for k in keys)
    axes[0, 0].imshow(sc.truth["C_K"], cmap="viridis", vmin=0, vmax=vmax)
    axes[0, 0].set_title("Pristine truth\nC-K net", fontsize=7, fontweight="bold")
    axes[1, 0].imshow(sc.labels, cmap="Set2")
    axes[1, 0].set_title("Truth phases", fontsize=7, fontweight="bold")
    slots = [(0, j) for j in range(1, ncol)] + [(2, j) for j in range(ncol)]
    for (row, j), k in zip(slots, keys):
        ex = examples[k]
        axes[row, j].imshow(ex["rec"]["C_K"], cmap="viridis", vmin=0, vmax=vmax)
        import textwrap
        short = SCHEMES[k]["label"].replace(" (PACE-SEI, new)", "*").replace(" (new)", "*").replace(" (measured)", "")
        axes[row, j].set_title("\n".join(textwrap.wrap(short, 20)) + f"\nC-K r={ex['score']['C_K_r']:.2f}", fontsize=6.3)
        im = axes[row + 1, j].imshow(ex["dose_map"], cmap="magma", vmin=0, vmax=dmax)
        axes[row + 1, j].set_title(f"dose, max {ex['dose_map'].max():.0f} e⁻/Å²", fontsize=6.3)
    used = {(0, 0), (1, 0)} | {s for s, _ in zip(slots, keys)} | {(r + 1, j) for (r, j), _ in zip(slots, keys)}
    for r in range(4):
        for j in range(ncol):
            axes[r, j].set_xticks([])
            axes[r, j].set_yticks([])
            if (r, j) not in used:
                axes[r, j].axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.015, pad=0.01, label="deposited dose (e⁻/Å²)")
    fig.suptitle(f"{sc.label}: reconstructions and deposited-dose maps at {budget:.0%} budget  (* = new in this work)", fontsize=10, fontweight="bold")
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


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--budgets", nargs="+", type=float, default=[0.01, 0.02, 0.05, 0.10, 0.20, 0.40])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--schemes", nargs="+", default=list(SCHEMES))
    ap.add_argument("--scenarios", nargs="+", default=["id964_rich", "id964_starved", "id1385_heldout"])
    ap.add_argument("--full-dwell-dose", type=float, default=40.0)
    ap.add_argument("--eta", type=float, default=0.10)
    ap.add_argument("--sigma-px", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=3.0)
    ap.add_argument("--starved-ck-electrons", type=float, default=400.0)
    ap.add_argument("--dose-cap-frac", type=float, default=0.5, help="cap local dose at this fraction of organic Dc")
    ap.add_argument("--smoothing", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=3)
    ap.add_argument("--vis-budget", type=float, default=0.10)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base = DamageParams(full_dwell_dose=args.full_dwell_dose, eta=args.eta, sigma_px=args.sigma_px, beta=args.beta, tau=args.tau)
    defs: dict[str, tuple[str, Path, float | None]] = {
        "id964_rich": ("id964 count-rich (as recorded)", DATA / "train" / "id964_cryo_1M_LiTFSI_add_electrolyte_CKedge_EELS_HL.dm4", None),
        "id964_starved": (f"id964 dose-starved (~{args.starved_ck_electrons:g} C-K e⁻/px)", DATA / "train" / "id964_cryo_1M_LiTFSI_add_electrolyte_CKedge_EELS_HL.dm4", args.starved_ck_electrons),
        "id1385_heldout": ("id1385 held-out (low-count)", DATA / "held_out" / "id1385_cryo_4M_LiFSI_CKedge_EELS_HL.dm4", None),
    }
    scenarios = [Scenario(k, *defs[k], rank=args.rank, params=base) for k in args.scenarios]
    for sc in scenarios:
        print("[scenario]", json.dumps(sc.info()))

    rows: list[dict[str, Any]] = []
    examples: dict[str, dict[str, Any]] = {}
    t0 = time.time()
    for sc in scenarios:
        for b in args.budgets:
            for scheme in args.schemes:
                for seed in range(args.seeds):
                    res = run_scheme(sc, scheme, b, seed, args.dose_cap_frac, args.smoothing)
                    sco = score(sc, res["rec"])
                    rows.append({"scenario": sc.key, "scheme": scheme, "budget_frac": b, "seed": seed,
                                 "dose_frac_used": round(res["dose_frac_used"], 6),
                                 "scan_avg_dose_e_A2": round(res["dose_frac_used"] * base.full_dwell_dose, 4),
                                 **{k: round(v, 6) for k, v in sco.items()}})
                    if seed == 0 and abs(b - args.vis_budget) < 1e-9 and sc.key == scenarios[min(1, len(scenarios) - 1)].key:
                        examples[scheme] = {"rec": res["rec"], "score": sco, "dose_map": res["acq"].sim.deposited_dose_map()}
            print(f"  {sc.key} budget {b:.2f} done ({time.time() - t0:.0f}s)", flush=True)

    # dose bookkeeping check
    bad = [r for r in rows if abs(r["dose_frac_used"] - r["budget_frac"]) > 0.01 * r["budget_frac"] + 2e-3]
    print(f"[check] runs={len(rows)}  dose-budget violations={len(bad)}")

    import csv

    with open(args.out_dir / "damage_aware_runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary: dict[str, Any] = {"params": {k: v for k, v in base.__dict__.items()}, "args": {k: str(v) for k, v in vars(args).items()},
                               "scenarios": [sc.info() for sc in scenarios], "dose_to_target": {}, "table_10_40": {}}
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
                tab[scheme][f"{b:g}"] = {k: round(float(np.mean([r[k] for r in sub])), 4)
                                         for k in ("chem_r", "phase_acc", "boundary_phase_acc", "C_K_retained", "F_K_retained")}
        summary["table_10_40"][sc.key] = tab
    (args.out_dir / "damage_aware_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    plot_sweeps(rows, scenarios, base, args.out_dir / "dose_sweep_damage_aware.png")
    vis_sc = scenarios[min(1, len(scenarios) - 1)]
    if examples:
        plot_maps(examples, vis_sc, args.vis_budget, args.out_dir / f"maps_{vis_sc.key}_{int(args.vis_budget * 100)}pct.png")
    print(f"[done] {time.time() - t0:.0f}s -> {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
