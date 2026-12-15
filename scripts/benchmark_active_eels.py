#!/usr/bin/env python3
"""Reproducible Idea 05A Cryo-STEM Active-EELS Benchmark.

Compares sparse sampling strategies (``random``, ``uniform_grid``, and
``coarse_plus_gradient``) across dose budgets on real ``STEM-Bank-26`` cryo-SEI
``.dm4`` EELS cubes, an offline ``--synthetic`` cube, or live over
``dtmicroscope-mcp`` (``--via-mcp``).
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

SEI_K_EDGES: dict[str, tuple[float, float]] = {
    "C_K": (280.0, 310.0),
    "N_K": (395.0, 425.0),
    "O_K": (528.0, 560.0),
    "F_K": (680.0, 710.0),
}

ALL_STRATEGIES = ("random", "uniform_grid", "coarse_plus_gradient")


@dataclass
class CubeDataset:
    """Loaded 3D EELS spectrum-image cube normalized to ``(ny, nx, n_ch)``."""

    name: str
    source_path: str
    cube: np.ndarray
    energy_axis: np.ndarray
    energy_units: str


def _detect_dm_spectral_axis(data_shape: tuple[int, ...], axes: list[dict[str, Any]]) -> int:
    """Identify which axis of a 3D DM signal is the spectral/energy axis."""
    if len(axes) == 3:
        spectral_units = {"ev", "kev", "mev", "cm-1", "cm^-1", "1/cm", "nm^-1"}
        spectral_tokens = ("energy", "eels", "eds", "xray", "x-ray", "spectr", "channel", "shift")
        for idx, ax in enumerate(axes):
            units = str(ax.get("units", "")).strip().lower()
            name = str(ax.get("name", "")).strip().lower()
            if units in spectral_units or any(tok in name for tok in spectral_tokens):
                return idx
        non_nav = [idx for idx, ax in enumerate(axes) if ax.get("navigate") is False]
        if len(non_nav) == 1:
            return non_nav[0]
    if len(data_shape) == 3 and data_shape[0] >= 256 and data_shape[0] >= 4 * max(data_shape[1], data_shape[2]):
        return 0
    return 2


def load_dm4_cube(path: Path) -> CubeDataset:
    """Load a 3D ``.dm4`` EELS spectrum image in ``(ny, nx, n_ch)`` order."""
    from rsciio.digitalmicrograph import file_reader

    loaded = file_reader(str(path))
    signals = loaded if isinstance(loaded, list) else [loaded]
    for sig in signals:
        data = np.asarray(sig["data"], dtype=np.float64)
        if data.ndim != 3:
            continue
        axes = sig.get("axes", [])
        spec_idx = _detect_dm_spectral_axis(data.shape, axes)
        e_ax_meta = axes[spec_idx] if len(axes) == 3 else {}
        if spec_idx != 2:
            data = np.moveaxis(data, spec_idx, -1)
        if len(axes) == 3:
            spatial_axes = [ax for j, ax in enumerate(axes) if j != spec_idx]
            spatial_names = tuple(str(ax.get("name", "")).strip().lower() for ax in spatial_axes)
            if spatial_names == ("x", "y"):
                data = np.swapaxes(data, 0, 1)
        n_ch = data.shape[-1]
        scale = float(e_ax_meta.get("scale", 1.0))
        offset = float(e_ax_meta.get("offset", 0.0))
        units = str(e_ax_meta.get("units") or "channel")
        energy = offset + scale * np.arange(n_ch, dtype=np.float64)
        return CubeDataset(
            name=path.stem,
            source_path=str(path),
            cube=data,
            energy_axis=energy,
            energy_units=units,
        )
    raise ValueError(f"No 3D spectrum cube found in {path}")


def build_synthetic_sei_cube() -> CubeDataset:
    """Create a deterministic 32x32x128 synthetic cryo-SEI EELS cube for offline checks."""
    ny, nx, n_ch = 32, 32, 128
    energy = np.linspace(250.0, 720.0, n_ch, dtype=np.float64)
    yy, xx = np.mgrid[0:ny, 0:nx]
    r1 = np.sqrt((yy - 11.0) ** 2 + (xx - 12.0) ** 2)
    r2 = np.sqrt((yy - 22.0) ** 2 + (xx - 21.0) ** 2)
    w_core = np.clip(np.exp(-0.5 * (r1 / 4.0) ** 2), 0.0, 1.0)
    w_shell = np.clip(np.exp(-0.5 * ((r1 - 6.0) / 1.6) ** 2) + 0.8 * np.exp(-0.5 * (r2 / 3.5) ** 2), 0.0, 1.0)
    w_mat = np.clip(1.0 - 0.6 * w_core - 0.4 * w_shell, 0.1, 1.0)

    bg = 0.25 * np.exp(-(energy - 250.0) / 200.0)
    s_mat = bg + 1.4 * np.exp(-0.5 * ((energy - 290.0) / 8.0) ** 2)
    s_core = bg + 1.9 * np.exp(-0.5 * ((energy - 538.0) / 7.5) ** 2) + 2.2 * np.exp(-0.5 * ((energy - 690.0) / 7.5) ** 2)
    s_shell = bg + 1.3 * np.exp(-0.5 * ((energy - 405.0) / 7.0) ** 2) + 1.5 * np.exp(-0.5 * ((energy - 538.0) / 7.0) ** 2)

    rng = np.random.default_rng(42)
    cube = (
        w_mat[..., None] * s_mat[None, None, :]
        + w_core[..., None] * s_core[None, None, :]
        + w_shell[..., None] * s_shell[None, None, :]
        + rng.normal(0.0, 0.03, size=(ny, nx, n_ch))
    )
    cube = np.clip(cube, 0.0, None)
    return CubeDataset(name="synthetic_cryo_sei", source_path="synthetic", cube=cube, energy_axis=energy, energy_units="eV")


def _corner_points(nx: int, ny: int) -> list[tuple[int, int]]:
    corners = [(0, 0), (nx - 1, 0), (0, ny - 1), (nx - 1, ny - 1)]
    seen: set[tuple[int, int]] = set()
    ordered: list[tuple[int, int]] = []
    for pt in corners:
        if pt not in seen:
            seen.add(pt)
            ordered.append(pt)
    return ordered


def _make_uniform_grid(nx: int, ny: int, budget: int) -> list[tuple[int, int]]:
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

    xs = np.unique(np.round(np.linspace(0, nx - 1, gx)).astype(int))
    ys = np.unique(np.round(np.linspace(0, ny - 1, gy)).astype(int))
    pts: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for pt in corners + [(int(x), int(y)) for y in ys for x in xs]:
        if pt not in seen and len(pts) < budget:
            seen.add(pt)
            pts.append(pt)

    # Top up deterministically on a mid-offset lattice if grid rounding left spare budget
    if len(pts) < budget:
        all_pts = [(x, y) for y in range(ny) for x in range(nx) if (x, y) not in seen]
        step = max(1, len(all_pts) // max(1, budget - len(pts)))
        for pt in all_pts[::step]:
            if len(pts) >= budget:
                break
            seen.add(pt)
            pts.append(pt)
    return pts[:budget]


def _sample_random(nx: int, ny: int, budget: int, seed: int) -> list[tuple[int, int]]:
    corners = _corner_points(nx, ny)
    if budget <= len(corners):
        return corners[:budget]
    rng = np.random.default_rng(seed)
    pool = [(x, y) for y in range(ny) for x in range(nx) if (x, y) not in set(corners)]
    chosen_idx = rng.choice(len(pool), size=min(budget - len(corners), len(pool)), replace=False)
    return corners + [pool[int(i)] for i in chosen_idx]


def _select_adaptive_from_coarse(
    nx: int,
    ny: int,
    sampled_pts: list[tuple[int, int]],
    sampled_vals: list[float],
    k: int,
) -> list[tuple[int, int]]:
    if k <= 0:
        return []
    pts_arr = np.asarray(sampled_pts, dtype=np.float64)
    vals_arr = np.asarray(sampled_vals, dtype=np.float64)
    gx, gy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    interp = griddata(pts_arr, vals_arr, (gx, gy), method="linear")
    if np.isnan(interp).any():
        nn = griddata(pts_arr, vals_arr, (gx, gy), method="nearest")
        interp = np.where(np.isnan(interp), nn, interp)
    grad_y, grad_x = np.gradient(interp)
    grad_mag = np.hypot(grad_x, grad_y)

    sampled_set = set(sampled_pts)
    candidates: list[tuple[float, int, int]] = []
    for y in range(ny):
        for x in range(nx):
            if (x, y) in sampled_set:
                continue
            d2 = np.min((pts_arr[:, 0] - x) ** 2 + (pts_arr[:, 1] - y) ** 2)
            candidates.append((float(grad_mag[y, x]) * float(np.sqrt(d2)), x, y))
    candidates.sort(reverse=True)
    return [(x, y) for _, x, y in candidates[:k]]


def _linear_reconstruct(
    pts: list[tuple[int, int]],
    values: np.ndarray,
    nx: int,
    ny: int,
) -> np.ndarray:
    pts_arr = np.asarray(pts, dtype=np.float64)
    gx, gy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    recon = griddata(pts_arr, values, (gx, gy), method="linear")
    if np.isnan(recon).any():
        nn = griddata(pts_arr, values, (gx, gy), method="nearest")
        recon = np.where(np.isnan(recon), nn, recon)
    return recon


def _map_metrics(gt_map: np.ndarray, recon_map: np.ndarray) -> dict[str, float]:
    diff = recon_map - gt_map
    rmse = float(np.sqrt(np.mean(diff**2)))
    gt_range = float(np.max(gt_map) - np.min(gt_map))
    nrmse = float(rmse / gt_range) if gt_range > 0 else 0.0
    mae = float(np.mean(np.abs(diff)))
    if np.std(gt_map) > 0 and np.std(recon_map) > 0:
        pearson_r = float(np.corrcoef(gt_map.ravel(), recon_map.ravel())[0, 1])
    else:
        pearson_r = 0.0
    return {"rmse": rmse, "nrmse": nrmse, "mae": mae, "pearson_r": pearson_r}


def evaluate_standalone(
    ds: CubeDataset,
    strategy: str,
    budget_frac: float,
    seed: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Run one standalone sampling + reconstruction trial and return metrics + maps."""
    ny, nx, _ = ds.cube.shape
    total_pixels = ny * nx
    budget = max(4, min(total_pixels, int(round(budget_frac * total_pixels))))

    if strategy == "random":
        pts = _sample_random(nx, ny, budget, seed)
    elif strategy == "uniform_grid":
        pts = _make_uniform_grid(nx, ny, budget)
    elif strategy == "coarse_plus_gradient":
        coarse_budget = max(4, budget // 2)
        coarse_pts = _make_uniform_grid(nx, ny, coarse_budget)
        coarse_vals = [float(np.sum(ds.cube[y, x, :])) for x, y in coarse_pts]
        adapt_pts = _select_adaptive_from_coarse(nx, ny, coarse_pts, coarse_vals, budget - len(coarse_pts))
        pts = coarse_pts + adapt_pts
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    vals_spec = np.asarray([ds.cube[y, x, :] for x, y in pts], dtype=np.float64)
    vals_map = vals_spec.sum(axis=-1)

    gt_map = ds.cube.sum(axis=-1)
    recon_map = _linear_reconstruct(pts, vals_map, nx, ny)
    recon_cube = _linear_reconstruct(pts, vals_spec, nx, ny)

    m = _map_metrics(gt_map, recon_map)
    cube_rmse = float(np.sqrt(np.mean((recon_cube - ds.cube) ** 2)))

    k_edge_metrics: dict[str, dict[str, float]] = {}
    e_min, e_max = float(ds.energy_axis[0]), float(ds.energy_axis[-1])
    for edge_name, (lo, hi) in SEI_K_EDGES.items():
        if ds.energy_units.lower() == "ev" and lo >= e_min and hi <= e_max:
            mask = (ds.energy_axis >= lo) & (ds.energy_axis <= hi)
            if np.any(mask):
                em = _map_metrics(ds.cube[:, :, mask].sum(axis=-1), recon_cube[:, :, mask].sum(axis=-1))
                k_edge_metrics[edge_name] = {
                    "nrmse": round(em["nrmse"], 6),
                    "pearson_r": round(em["pearson_r"], 6),
                }

    used = len(pts)
    row: dict[str, Any] = {
        "dataset": ds.name,
        "mode": "standalone",
        "ny": ny,
        "nx": nx,
        "n_ch": int(ds.cube.shape[2]),
        "strategy": strategy,
        "target_budget_frac": round(budget_frac, 4),
        "samples_used": used,
        "total_pixels": total_pixels,
        "fraction_sampled": round(used / total_pixels, 6),
        "dose_reduction_factor": round(total_pixels / used, 2),
        "map_rmse": round(m["rmse"], 6),
        "map_nrmse": round(m["nrmse"], 6),
        "map_mae": round(m["mae"], 6),
        "map_pearson_r": round(m["pearson_r"], 6),
        "cube_rmse": round(cube_rmse, 6),
        "k_edge_metrics": k_edge_metrics,
    }
    return row, gt_map, recon_map, np.asarray(pts, dtype=np.int64)


def _parse_mcp_result(res: Any) -> dict[str, Any]:
    if hasattr(res, "data") and isinstance(res.data, dict):
        return res.data
    if hasattr(res, "structured_content") and isinstance(res.structured_content, dict):
        return res.structured_content
    for item in getattr(res, "content", []):
        txt = getattr(item, "text", None)
        if txt:
            return json.loads(txt)
    raise AssertionError(f"Could not parse MCP tool result: {res}")


async def _run_via_mcp_async(
    datasets: list[CubeDataset],
    budgets: list[float],
    strategies: list[str],
    seed: int,
    mcp_server: Path,
    out_dir: Path,
) -> list[dict[str, Any]]:
    from fastmcp import Client
    from fastmcp.client.transports import StdioTransport

    mcp_out = out_dir / "mcp_artifacts"
    mcp_out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "DTMICROSCOPE_OUT": str(mcp_out)}
    transport = StdioTransport(command=sys.executable, args=[str(mcp_server)], env=env)
    rows: list[dict[str, Any]] = []

    async with Client(transport) as client:
        for ds in datasets:
            if ds.source_path == "synthetic":
                raise ValueError("--via-mcp requires real .dm4 datasets; omit --synthetic or run standalone.")
            ny, nx, _ = ds.cube.shape
            total_pixels = ny * nx
            for budget_frac in budgets:
                budget = max(4, min(total_pixels, int(round(budget_frac * total_pixels))))
                for strategy in strategies:
                    await client.call_tool(
                        "load_dataset",
                        {"data_source": ds.source_path, "dose_budget": budget},
                    )
                    if strategy == "random":
                        pts = _sample_random(nx, ny, budget, seed)
                        await client.call_tool("acquire_batch", {"points": [[x, y] for x, y in pts]})
                    elif strategy == "uniform_grid":
                        pts = _make_uniform_grid(nx, ny, budget)
                        await client.call_tool("acquire_batch", {"points": [[x, y] for x, y in pts]})
                    elif strategy == "coarse_plus_gradient":
                        coarse_pts = _make_uniform_grid(nx, ny, max(4, budget // 2))
                        b1 = _parse_mcp_result(
                            await client.call_tool("acquire_batch", {"points": [[x, y] for x, y in coarse_pts]})
                        )
                        s_pts = [(int(it["x"]), int(it["y"])) for it in b1["points"]]
                        s_vals = [float(it["integrated_intensity"]) for it in b1["points"]]
                        rem = int(b1["dose_budget"]["remaining"])
                        adapt_pts = _select_adaptive_from_coarse(nx, ny, s_pts, s_vals, rem)
                        if adapt_pts:
                            await client.call_tool("acquire_batch", {"points": [[x, y] for x, y in adapt_pts]})
                    else:
                        raise ValueError(f"Unknown strategy: {strategy}")

                    recon = _parse_mcp_result(await client.call_tool("evaluate_reconstruction", {"method": "linear"}))
                    used = int(recon["samples_used"])
                    rows.append(
                        {
                            "dataset": ds.name,
                            "mode": "via_mcp",
                            "ny": ny,
                            "nx": nx,
                            "n_ch": int(ds.cube.shape[2]),
                            "strategy": strategy,
                            "target_budget_frac": round(budget_frac, 4),
                            "samples_used": used,
                            "total_pixels": total_pixels,
                            "fraction_sampled": round(used / total_pixels, 6),
                            "dose_reduction_factor": recon["dose_reduction_factor"],
                            "map_rmse": recon["map_rmse"],
                            "map_nrmse": recon["map_nrmse"],
                            "map_mae": recon["map_mae"],
                            "map_pearson_r": recon["map_pearson_r"],
                            "cube_rmse": recon["cube_rmse"],
                            "k_edge_metrics": {},
                        }
                    )
    return rows


def _plot_dose_curves(rows: list[dict[str, Any]], out_path: Path) -> None:
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    strategies = list(dict.fromkeys(r["strategy"] for r in rows))
    colors = {"random": "#64748b", "uniform_grid": "#2563eb", "coarse_plus_gradient": "#dc2626"}
    markers = {"random": "o", "uniform_grid": "s", "coarse_plus_gradient": "^"}

    fig, axes = plt.subplots(len(datasets), 2, figsize=(11, 4.2 * len(datasets)), dpi=150, squeeze=False)
    for row_idx, ds_name in enumerate(datasets):
        ds_rows = [r for r in rows if r["dataset"] == ds_name]
        for strat in strategies:
            s_rows = sorted((r for r in ds_rows if r["strategy"] == strat), key=lambda x: x["fraction_sampled"])
            if not s_rows:
                continue
            xs = [100.0 * r["fraction_sampled"] for r in s_rows]
            nrmse = [r["map_nrmse"] for r in s_rows]
            pear = [r["map_pearson_r"] for r in s_rows]
            kw = {"marker": markers.get(strat, "o"), "color": colors.get(strat), "linewidth": 2, "label": strat}
            axes[row_idx, 0].plot(xs, nrmse, **kw)
            axes[row_idx, 1].plot(xs, pear, **kw)

        axes[row_idx, 0].set_title(f"{ds_name} — Reconstruction NRMSE")
        axes[row_idx, 0].set_xlabel("Sampled Pixels (%)")
        axes[row_idx, 0].set_ylabel("Map NRMSE (lower is better)")
        axes[row_idx, 0].grid(alpha=0.3)
        axes[row_idx, 0].legend(fontsize=8)

        axes[row_idx, 1].set_title(f"{ds_name} — Spatial Correlation (r)")
        axes[row_idx, 1].set_xlabel("Sampled Pixels (%)")
        axes[row_idx, 1].set_ylabel("Pearson r (higher is better)")
        axes[row_idx, 1].grid(alpha=0.3)
        axes[row_idx, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_recon_panel(
    ds_name: str,
    gt_map: np.ndarray,
    panels: list[tuple[str, np.ndarray, np.ndarray, dict[str, Any]]],
    out_path: Path,
) -> None:
    ncols = 1 + len(panels)
    fig, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 4.0), dpi=150)
    vmin, vmax = float(np.min(gt_map)), float(np.max(gt_map))

    axes[0].imshow(gt_map, cmap="viridis", vmin=vmin, vmax=vmax)
    axes[0].set_title(f"{ds_name}\nGround Truth ({gt_map.shape[0]}x{gt_map.shape[1]})", fontsize=9)
    axes[0].set_xlabel("x (px)")
    axes[0].set_ylabel("y (px)")

    for idx, (strat, recon_map, pts, row) in enumerate(panels, start=1):
        axes[idx].imshow(recon_map, cmap="viridis", vmin=vmin, vmax=vmax)
        axes[idx].scatter(pts[:, 0], pts[:, 1], c="red", s=10, marker="x", alpha=0.85)
        axes[idx].set_title(
            f"{strat} ({row['samples_used']}/{row['total_pixels']} px)\n"
            f"NRMSE={row['map_nrmse']:.3f} | r={row['map_pearson_r']:.3f}",
            fontsize=9,
        )
        axes[idx].set_xlabel("x (px)")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _discover_inputs(args: argparse.Namespace) -> list[CubeDataset]:
    if args.synthetic:
        return [build_synthetic_sei_cube()]

    dm4_paths: list[Path] = []
    if args.dm4:
        dm4_paths = [Path(p).expanduser().resolve() for p in args.dm4]
    else:
        candidates = []
        if args.data_dir is not None:
            candidates.append(Path(args.data_dir).expanduser().resolve())
        else:
            idea_root = Path(__file__).resolve().parents[1]
            candidates.append(idea_root / "data")
            candidates.append(idea_root.parents[1] / "datasets" / "STEM-Bank-26" / "smoke_test_05A")
        for cand in candidates:
            if cand.exists():
                found = sorted(cand.rglob("*.dm4"))
                if found:
                    dm4_paths = found
                    break

    if not dm4_paths:
        raise FileNotFoundError(
            "No .dm4 files found. Run scripts/download_smoke_data.py first, pass --dm4, or pass --synthetic."
        )
    return [load_dm4_cube(p) for p in dm4_paths]


def _write_csv(rows: list[dict[str, Any]], out_path: Path) -> None:
    edge_names = list(SEI_K_EDGES.keys())
    fieldnames = [
        "dataset",
        "mode",
        "ny",
        "nx",
        "n_ch",
        "strategy",
        "target_budget_frac",
        "samples_used",
        "total_pixels",
        "fraction_sampled",
        "dose_reduction_factor",
        "map_rmse",
        "map_nrmse",
        "map_mae",
        "map_pearson_r",
        "cube_rmse",
    ]
    for e in edge_names:
        fieldnames.extend([f"{e}_nrmse", f"{e}_pearson_r"])

    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            flat = {k: v for k, v in r.items() if k != "k_edge_metrics"}
            for e in edge_names:
                em = r.get("k_edge_metrics", {}).get(e, {})
                flat[f"{e}_nrmse"] = em.get("nrmse", "")
                flat[f"{e}_pearson_r"] = em.get("pearson_r", "")
            writer.writerow(flat)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark active-EELS sampling strategies for Idea 05A.")
    parser.add_argument("--dm4", action="append", help="Path to a 3D .dm4 EELS cube (repeatable).")
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory containing .dm4 cubes.")
    parser.add_argument("--synthetic", action="store_true", help="Run on offline synthetic 32x32x128 cryo-SEI cube.")
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.05, 0.10, 0.15, 0.25])
    parser.add_argument("--strategies", nargs="+", choices=ALL_STRATEGIES, default=list(ALL_STRATEGIES))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--via-mcp", action="store_true", help="Run sampling & evaluation over dtmicroscope-mcp stdio.")
    parser.add_argument("--mcp-server", type=Path, default=None, help="Path to dtmicroscope-mcp/server.py.")
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    datasets = _discover_inputs(args)
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    if args.via_mcp:
        mcp_server = args.mcp_server
        if mcp_server is None:
            mcp_server = Path(__file__).resolve().parents[3] / "mcp_servers" / "dtmicroscope-mcp" / "server.py"
        if not mcp_server.exists():
            raise FileNotFoundError(f"MCP server script not found: {mcp_server}")
        with contextlib.redirect_stdout(sys.stderr):
            rows = asyncio.run(_run_via_mcp_async(datasets, args.budgets, args.strategies, args.seed, mcp_server, out_dir))
    else:
        target_vis_budget = min(args.budgets, key=lambda b: abs(b - 0.15))
        for ds in datasets:
            vis_panels: list[tuple[str, np.ndarray, np.ndarray, dict[str, Any]]] = []
            gt_map_ref: np.ndarray | None = None
            for budget_frac in args.budgets:
                for strat in args.strategies:
                    row, gt_map, recon_map, pts = evaluate_standalone(ds, strat, budget_frac, args.seed)
                    rows.append(row)
                    gt_map_ref = gt_map
                    if abs(budget_frac - target_vis_budget) < 1e-9:
                        vis_panels.append((strat, recon_map, pts, row))
            if gt_map_ref is not None and vis_panels:
                _plot_recon_panel(ds.name, gt_map_ref, vis_panels, out_dir / f"recon_comparison_{ds.name}.png")

    csv_path = out_dir / "benchmark_summary.csv"
    json_path = out_dir / "benchmark_summary.json"
    _write_csv(rows, csv_path)
    json_path.write_text(json.dumps(rows, indent=2) + "\n")
    _plot_dose_curves(rows, out_dir / "dose_vs_accuracy.png")

    for r in rows:
        print(
            f"{r['dataset']:<42} | {r['strategy']:<20} | "
            f"{r['samples_used']:>4}/{r['total_pixels']:<4} ({r['dose_reduction_factor']:>5.2f}x) | "
            f"NRMSE={r['map_nrmse']:.4f} | r={r['map_pearson_r']:.4f}"
        )
    print(f"Saved: {csv_path}, {json_path}, {out_dir / 'dose_vs_accuracy.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
