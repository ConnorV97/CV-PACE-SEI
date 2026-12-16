#!/usr/bin/env python3
"""Live Closed-Loop PACE-SEI Runner on Coupled Digital Twins (TEM-view + DTMicroscope).

Demonstrates the two-layer architecture:
  Layer 1 (Pluggable Chemistry Calibration Profile): provides limiting Dc(kV, T) and optional
      ROI edge windows (``profiles/li_cryo_sei.json`` vs. ``profiles/agnostic_unsupervised.json``).
  Layer 2 (Chemistry-Agnostic Active Policy): drives live ``dtmicroscope-mcp`` acquisition
      (``acquire_spectrum``, ``check_dose_budget``, ``evaluate_reconstruction``) gated by a
      sub-critical per-visit dwell cap calibrated from unmodified ``TEM-view`` ``footprint``.

Evaluates zero-shot generalization across ``train/id964`` (1M LiTFSI), ``held_out/id1385``
(4M LiFSI), and ``held_out/id1422`` (Bisalt SEI).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fastmcp import Client
from fastmcp.client.transports import StdioTransport
from scipy.interpolate import RBFInterpolator

IDEA_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(IDEA_ROOT / "src"), str(IDEA_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import coupled_twin  # noqa: E402
import sei_physics  # noqa: E402
from beam_damage import (  # noqa: E402
    EDGE_SEGMENTS,
    edge_integrals,
    pca_denoise,
    reconstruct_spectral_cube,
    scan_step_metrics,
    spectral_cube_metrics,
)
from benchmark_active_eels import load_dm4_cube  # noqa: E402
from chemistry_profiles import ChemistryProfile, load_profile  # noqa: E402
from pace_policy import (  # noqa: E402
    PolicyResult,
    run_dose_capped_gp_ucb_policy,
    run_uniform_grid_policy,
)

DEFAULT_DATASETS = [
    "train/id964_cryo_1M_LiTFSI_add_electrolyte_CKedge_EELS_HL.dm4",
    "held_out/id1385_cryo_4M_LiFSI_CKedge_EELS_HL.dm4",
    "held_out/id1422_cryo_Bisalt_SEI_CKedge_EELS_HL.dm4",
]
DATASET_SHORT_LABELS: dict[str, str] = {
    "id964": "train/id964\n(1M LiTFSI)",
    "id1385": "held_out/id1385\n(4M LiFSI)",
    "id1422": "held_out/id1422\n(Bisalt SEI)",
}
MODE_ORDER = (
    "uniform_grid_full_dwell",
    "uniform_grid_dose_capped",
    "pace_gp_ucb_profile",
    "pace_gp_ucb_agnostic",
)
MODE_LABELS = {
    "uniform_grid_full_dwell": "Uniform Grid (Full Dwell, No Interlock)",
    "uniform_grid_dose_capped": "Uniform Grid (Dose-Capped)",
    "pace_gp_ucb_profile": "PACE GP-UCB (Profile Windows)",
    "pace_gp_ucb_agnostic": "PACE GP-UCB (Agnostic PCA)",
}
MODE_COLORS = {
    "uniform_grid_full_dwell": "#64748b",
    "uniform_grid_dose_capped": "#2563eb",
    "pace_gp_ucb_profile": "#dc2626",
    "pace_gp_ucb_agnostic": "#059669",
}
CHEM_EDGES = ("C_K", "O_K", "F_K")


def _dataset_tag(path: Path) -> str:
    stem = path.name
    for key in ("id964", "id1385", "id1422", "id945", "id936"):
        if key in stem:
            return key
    return path.stem[:16]


def _resolve_dataset_paths(raw_list: list[str]) -> list[Path]:
    out: list[Path] = []
    for item in raw_list:
        p = Path(item)
        if not p.is_absolute():
            cand = IDEA_ROOT / "data" / p
            p = cand if cand.exists() else (IDEA_ROOT / p)
        if not p.exists():
            raise FileNotFoundError(f"Dataset not found: {item} (resolved: {p})")
        out.append(p)
    return out


async def calibrate_with_temview(
    tv_dir: Path | None,
    scan_grids: dict[str, int],
    kv: float,
    fov_nm: float,
    current_pA: float,
    dwell_us: float,
    out_dir: Path,
    offline: bool,
) -> dict[str, Any]:
    """Query unmodified TEM-view MCP footprint (or offline fallback) for cryo T & nominal dose."""
    node_bin = shutil.which("node")
    if offline or tv_dir is None or node_bin is None:
        reason = "offline flag" if offline else ("TEM-view not found" if tv_dir is None else "node not found")
        temp_k = 100.0
        cal: dict[str, Any] = {}
        for tag, scan_n in scan_grids.items():
            reg = sei_physics.compute_dose_regimes(
                current_pA=current_pA,
                dwell_us=dwell_us,
                fov_nm=fov_nm,
                scan_n=scan_n,
                sampled_fraction=1.0,
                dwell_fraction=1.0,
            )
            cal[tag] = {
                "scan_n": scan_n,
                "temperature_K": temp_k,
                "nominal_scan_dose_e_a2": round(reg.scan_averaged_dose_e_per_a2, 4),
                "local_probe_dose_e_a2": round(reg.local_probe_dose_e_per_a2, 4),
                "acquire_s": round(scan_n * scan_n * dwell_us * 1e-6, 4),
            }
        return {"mode": "offline_analytical_fallback", "reason": reason, "per_dataset": cal}

    server_mjs = tv_dir / "tools" / "temview-mcp" / "server.mjs"
    env = {
        **os.environ,
        "TEMVIEW_PORT": "18793",
        "TEMVIEW_OUT": str(out_dir / "temview_out"),
    }
    transport = StdioTransport(command=node_bin, args=[str(server_mjs)], env=env)
    cal = {}
    async with Client(transport) as tv:
        tools = sorted(t.name for t in await tv.list_tools())
        # Probe cryo-LN2 holder temperature once via simulate on sei_mosaic.xyz (if available)
        xyz_path = IDEA_ROOT / "assets" / "sei_mosaic.xyz"
        temp_k = 96.3
        if xyz_path.exists():
            sim = coupled_twin._parse_mcp_result(
                await tv.call_tool(
                    "simulate",
                    {
                        "mode": "stem",
                        "xyz_file": str(xyz_path),
                        "kV": kv,
                        "holder": "ln2",
                        "dose": 20.0,
                        "realistic": False,
                        "out": str(out_dir / "temview_cal_stem.npz"),
                    },
                )
            )
            temp_k = float(sim.get("temperature_K", 96.3))

        for tag, scan_n in scan_grids.items():
            fp = coupled_twin._parse_mcp_result(
                await tv.call_tool(
                    "footprint",
                    {
                        "mode": "stem",
                        "specimen": "mof",
                        "kV": kv,
                        "holder": "ln2",
                        "fov_nm": fov_nm,
                        "dose": 20.0,
                        "plan": {"scan": int(scan_n), "dwell_us": float(dwell_us), "current_pA": float(current_pA)},
                    },
                )
            )
            nom_dose = float(fp["dose_e_per_A2"])
            eff_current = float(fp.get("probe_current_pA", current_pA))
            reg = sei_physics.compute_dose_regimes(
                current_pA=eff_current,
                dwell_us=dwell_us,
                fov_nm=fov_nm,
                scan_n=scan_n,
                sampled_fraction=1.0,
                dwell_fraction=1.0,
            )
            cal[tag] = {
                "scan_n": int(scan_n),
                "temperature_K": float(fp.get("temperature_K", temp_k)),
                "nominal_scan_dose_e_a2": round(nom_dose, 4),
                "temview_dc_mof_e_a2": fp.get("critical_dose_e_per_A2"),
                "probe_current_pA": eff_current,
                "local_probe_dose_e_a2": round(reg.local_probe_dose_e_per_a2, 4),
                "acquire_s": fp.get("acquire_s"),
            }
    return {"mode": "live_temview_mcp_unmodified", "tools_count": len(tools), "per_dataset": cal}


def _score_chemistry_posthoc(
    res: PolicyResult,
    pristine_truth: dict[str, np.ndarray],
    boundary_mask: np.ndarray,
    nx: int,
    ny: int,
    pristine_cube: np.ndarray | None = None,
    pca_rank: int = 8,
    smoothing: float = 1e-3,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Reconstruct C/O/F edge maps and full spectral cube from acquired spectra only."""
    pts = np.asarray(res.points, dtype=np.float64)
    pts_norm = np.column_stack([pts[:, 0] / max(nx - 1, 1), pts[:, 1] / max(ny - 1, 1)])
    gx, gy = np.meshgrid(np.arange(nx, dtype=np.float64), np.arange(ny, dtype=np.float64))
    grid_norm = np.column_stack([gx.ravel() / max(nx - 1, 1), gy.ravel() / max(ny - 1, 1)])

    acq_edges = edge_integrals(res.spectra_rate, res.energy_axis)
    keys = list(EDGE_SEGMENTS)
    vals = np.stack([acq_edges[k] for k in keys], axis=1)
    mu = vals.mean(axis=0)
    sd = vals.std(axis=0) + 1e-12
    rbf = RBFInterpolator(pts_norm, (vals - mu) / sd, kernel="thin_plate_spline", smoothing=smoothing)
    rec_flat = rbf(grid_norm) * sd + mu
    rec_maps = {k: rec_flat[:, i].reshape(ny, nx) for i, k in enumerate(keys)}

    per_edge_r: dict[str, float] = {}
    per_edge_nrmse: dict[str, float] = {}
    bnd_nrmses: list[float] = []
    for k in CHEM_EDGES:
        gt = pristine_truth[k]
        pr = rec_maps[k]
        gt_range = float(np.ptp(gt)) or 1.0
        nrmse = float(np.sqrt(np.mean((pr - gt) ** 2)) / gt_range)
        r = float(np.corrcoef(gt.ravel(), pr.ravel())[0, 1]) if np.std(pr) > 0 and np.std(gt) > 0 else 0.0
        per_edge_r[k] = round(r, 6)
        per_edge_nrmse[k] = round(nrmse, 6)
        if np.any(boundary_mask):
            b_range = float(np.ptp(gt[boundary_mask])) or gt_range
            b_nrmse = float(np.sqrt(np.mean((pr[boundary_mask] - gt[boundary_mask]) ** 2)) / b_range)
            bnd_nrmses.append(b_nrmse)

    step_m = scan_step_metrics(pts[:, 0], pts[:, 1])
    out: dict[str, Any] = {
        "per_edge_r": per_edge_r,
        "per_edge_nrmse": per_edge_nrmse,
        "mean_k_edge_r": round(float(np.mean(list(per_edge_r.values()))), 6),
        "mean_k_edge_nrmse": round(float(np.mean(list(per_edge_nrmse.values()))), 6),
        "boundary_k_edge_nrmse": round(float(np.mean(bnd_nrmses)) if bnd_nrmses else 0.0, 6),
        "mean_step_px": round(step_m["mean_step_px"], 4),
        "total_path_px": round(step_m["total_path_px"], 2),
    }

    if pristine_cube is not None:
        rec_raw, rec_pca8 = reconstruct_spectral_cube(
            pts[:, 0], pts[:, 1], res.spectra_rate, nx, ny, smoothing=smoothing, pca_rank=pca_rank
        )
        raw_m = spectral_cube_metrics(pristine_cube, rec_raw)
        pca8_m = spectral_cube_metrics(pristine_cube, rec_pca8)
        err_red = 100.0 * (raw_m["cube_rel_l2_pct"] - pca8_m["cube_rel_l2_pct"]) / max(
            raw_m["cube_rel_l2_pct"], 1e-12
        )
        pca8_edges = {
            k: v.reshape(ny, nx)
            for k, v in edge_integrals(rec_pca8.reshape(-1, rec_pca8.shape[-1]), res.energy_axis).items()
        }
        per_edge_r_pca8: dict[str, float] = {}
        bnd_nrmses_pca8: list[float] = []
        for k in CHEM_EDGES:
            gt = pristine_truth[k]
            pr = pca8_edges[k]
            gt_range = float(np.ptp(gt)) or 1.0
            r = float(np.corrcoef(gt.ravel(), pr.ravel())[0, 1]) if np.std(pr) > 0 and np.std(gt) > 0 else 0.0
            per_edge_r_pca8[k] = round(r, 6)
            if np.any(boundary_mask):
                b_range = float(np.ptp(gt[boundary_mask])) or gt_range
                bnd_nrmses_pca8.append(float(np.sqrt(np.mean((pr[boundary_mask] - gt[boundary_mask]) ** 2)) / b_range))
        out.update(
            {
                "cube_err_raw_pct": round(raw_m["cube_rel_l2_pct"], 4),
                "cube_err_pca8_pct": round(pca8_m["cube_rel_l2_pct"], 4),
                "pca8_err_reduction_pct": round(err_red, 4),
                "map_nrmse_raw": round(raw_m["map_nrmse"], 6),
                "map_nrmse_pca8": round(pca8_m["map_nrmse"], 6),
                "per_edge_r_pca8": per_edge_r_pca8,
                "chem_r_pca8": round(float(np.mean(list(per_edge_r_pca8.values()))), 6),
                "boundary_k_edge_nrmse_pca8": round(float(np.mean(bnd_nrmses_pca8)) if bnd_nrmses_pca8 else 0.0, 6),
            }
        )

    return out, rec_maps


async def run_live_dtmicroscope(
    dt_dir: Path,
    catalog_csv: Path | None,
    dataset_paths: list[Path],
    temview_cal: dict[str, Any],
    profile: ChemistryProfile,
    agnostic_profile: ChemistryProfile,
    budget_frac: float,
    kv: float,
    fov_nm: float,
    current_pA: float,
    dwell_us: float,
    safety_factor: float,
    pca_rank: int,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    """Execute the 4 acquisition modes on every dataset over live stdio dtmicroscope-mcp."""
    python_bin = coupled_twin._venv_python(dt_dir)
    if not python_bin.exists():
        python_bin = Path(sys.executable)
    server_py = dt_dir / "server.py"
    env = {
        **os.environ,
        "DTMICROSCOPE_OUT": str(out_dir / "dt_out"),
    }
    if catalog_csv is not None:
        env["STEM_BANK_CATALOG"] = str(catalog_csv)

    transport = StdioTransport(command=str(python_bin), args=[str(server_py)], env=env)
    dataset_reports: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    vis_payload: dict[str, Any] = {}

    async with Client(transport) as dt:
        for dm_path in dataset_paths:
            tag = _dataset_tag(dm_path)
            cal = temview_cal["per_dataset"][tag]
            temp_k = float(cal["temperature_K"])
            nom_dose = float(cal["nominal_scan_dose_e_a2"])
            interlock = profile.compute_dwell_cap(
                nominal_pixel_dose_e_a2=nom_dose,
                kv=kv,
                temp_k=temp_k,
                safety_factor=safety_factor,
            )
            dc_org = float(interlock["dc_limiting_e_a2"])

            # Load locally strictly for post-hoc truth scoring (never exposed to policies)
            ds_local = load_dm4_cube(dm_path)
            pristine = pca_denoise(np.clip(ds_local.cube, 0.0, None), rank=3)
            ny_loc, nx_loc, _ = pristine.shape
            truth_edges = {
                k: v.reshape(ny_loc, nx_loc)
                for k, v in edge_integrals(pristine.reshape(-1, pristine.shape[-1]), ds_local.energy_axis).items()
            }
            chem_stack = sum(truth_edges[k] / max(float(np.std(truth_edges[k])), 1e-9) for k in CHEM_EDGES)
            gy, gx = np.gradient(chem_stack)
            grad = np.hypot(gx, gy)
            boundary_mask = grad >= np.percentile(grad, 75.0)

            total_pixels = ny_loc * nx_loc
            total_dose_units = round(float(budget_frac) * float(total_pixels), 4)
            load_info = coupled_twin._parse_mcp_result(
                await dt.call_tool("load_dataset", {"data_source": str(dm_path), "dose_budget": total_dose_units + 0.05})
            )
            nx = int(load_info["grid_width_nx"])
            ny = int(load_info["grid_height_ny"])
            assert (nx, ny) == (nx_loc, ny_loc), f"Shape mismatch {(nx, ny)} vs {(nx_loc, ny_loc)}"

            call_counter = {"n": 0}

            async def acquire_fn(x: int, y: int, dwell_fraction: float) -> tuple[np.ndarray, np.ndarray]:
                call_counter["n"] += 1
                res = coupled_twin._parse_mcp_result(
                    await dt.call_tool(
                        "acquire_spectrum",
                        {
                            "x": int(x),
                            "y": int(y),
                            "dwell_fraction": float(dwell_fraction),
                            "full_resolution": True,
                            "seed": int(seed * 10000 + call_counter["n"]),
                        },
                    )
                )
                e_ax = np.asarray(res["energy_axis"], dtype=np.float64)
                spec_rate = np.asarray(res["spectrum"], dtype=np.float64) / max(float(dwell_fraction), 1e-9)
                return e_ax, spec_rate

            async def budget_check_fn() -> float:
                info = coupled_twin._parse_mcp_result(await dt.call_tool("check_dose_budget", {}))
                return float(info["remaining_effective_dose"])

            mode_reports: dict[str, Any] = {}
            eff_current = float(cal.get("probe_current_pA", current_pA))
            scan_n = int(cal["scan_n"])
            pixel_disk_fwhm_a = (float(fov_nm) * 10.0 / max(scan_n, 1)) * float(np.sqrt(4.0 / np.pi))
            full_gate = sei_physics.validate_acquisition_plan(
                plan_name=f"{tag}:full_dwell_probe",
                current_pA=eff_current,
                dwell_us=dwell_us,
                fov_nm=fov_nm,
                scan_n=scan_n,
                sampled_fraction=1.0,
                dwell_fraction=1.0,
                probe_fwhm_a=pixel_disk_fwhm_a,
                kv=kv,
                temp_k=temp_k,
                safety_factor=safety_factor,
            )
            effective_dwell_cap = max(
                1e-4,
                min(float(interlock["dwell_cap"]), float(full_gate["recommended_max_dwell_fraction"]) - 1e-5),
            )

            for mode in MODE_ORDER:
                planned_dwell = 1.0 if mode == "uniform_grid_full_dwell" else effective_dwell_cap
                planned_sampled = min(1.0, float(budget_frac) / max(planned_dwell, 1e-6))
                gate = sei_physics.validate_acquisition_plan(
                    plan_name=f"{tag}:{mode}",
                    current_pA=eff_current,
                    dwell_us=dwell_us,
                    fov_nm=fov_nm,
                    scan_n=scan_n,
                    sampled_fraction=planned_sampled,
                    dwell_fraction=planned_dwell,
                    probe_fwhm_a=pixel_disk_fwhm_a,
                    kv=kv,
                    temp_k=temp_k,
                    safety_factor=safety_factor,
                )
                baseline_override = not gate["approved"]

                await dt.call_tool("reset_session", {"dose_budget": total_dose_units + 0.05})
                call_counter["n"] = 0

                if mode == "uniform_grid_full_dwell":
                    res = await run_uniform_grid_policy(
                        nx, ny, total_dose_units, dwell_per_visit=1.0, acquire_fn=acquire_fn,
                        policy_name=mode, budget_check_fn=budget_check_fn,
                    )
                elif mode == "uniform_grid_dose_capped":
                    res = await run_uniform_grid_policy(
                        nx, ny, total_dose_units, dwell_per_visit=effective_dwell_cap, acquire_fn=acquire_fn,
                        policy_name=mode, budget_check_fn=budget_check_fn,
                    )
                elif mode == "pace_gp_ucb_profile":
                    res = await run_dose_capped_gp_ucb_policy(
                        nx, ny, total_dose_units, dwell_cap=effective_dwell_cap, acquire_fn=acquire_fn,
                        feature_fn=profile.extract_features, policy_name=mode,
                        budget_check_fn=budget_check_fn, seed=seed,
                    )
                elif mode == "pace_gp_ucb_agnostic":
                    res = await run_dose_capped_gp_ucb_policy(
                        nx, ny, total_dose_units, dwell_cap=effective_dwell_cap, acquire_fn=acquire_fn,
                        feature_fn=agnostic_profile.extract_features, policy_name=mode,
                        budget_check_fn=budget_check_fn, seed=seed,
                    )
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                budget_end = coupled_twin._parse_mcp_result(await dt.call_tool("check_dose_budget", {}))
                eff_used = float(budget_end["effective_dose_units"])
                assert eff_used <= total_dose_units + 1e-2, f"Budget exceeded: {eff_used} > {total_dose_units}"

                recon_dt = coupled_twin._parse_mcp_result(
                    await dt.call_tool("evaluate_reconstruction", {"method": "linear"})
                )
                chem_scores, rec_maps = _score_chemistry_posthoc(
                    res, truth_edges, boundary_mask, nx, ny, pristine_cube=pristine, pca_rank=pca_rank
                )

                d_visit = res.max_dwell_used * nom_dose
                d_over_dc = d_visit / max(dc_org, 1e-9)
                org_retention = (dc_org / max(d_visit, 1e-9)) * (1.0 - float(np.exp(-d_visit / max(dc_org, 1e-9))))

                rec_entry = {
                    "dataset": tag,
                    "split": "train" if tag == "id964" else "held_out",
                    "mode": mode,
                    "label": MODE_LABELS[mode],
                    "feature_mode": res.feature_mode,
                    "feature_names": ",".join(res.feature_names),
                    "pre_flight_gate_status": gate["status"],
                    "pre_flight_approved": gate["approved"],
                    "pre_flight_local_probe_dose_e_a2": gate["local_probe_dose_e_per_a2"],
                    "pre_flight_reason": gate["reason"],
                    "baseline_control_override": baseline_override,
                    "samples_used": int(budget_end["samples_used"]),
                    "total_pixels": total_pixels,
                    "effective_dose_units": round(eff_used, 4),
                    "effective_dose_frac": round(eff_used / total_pixels, 6),
                    "dwell_used": round(res.max_dwell_used, 6),
                    "d_visit_e_a2": round(d_visit, 4),
                    "d_visit_over_dc_organic": round(d_over_dc, 4),
                    "subcritical_organic": bool(d_over_dc < 1.0),
                    "organic_signal_retained": round(org_retention, 4),
                    "dt_map_pearson_r": round(float(recon_dt["map_pearson_r"]), 6),
                    "dt_map_nrmse": round(float(recon_dt["map_nrmse"]), 6),
                    "dt_dose_reduction_factor": round(float(recon_dt["dose_reduction_factor"]), 2),
                    "mean_k_edge_r": chem_scores["mean_k_edge_r"],
                    "chem_r_pca8": chem_scores.get("chem_r_pca8", chem_scores["mean_k_edge_r"]),
                    "C_K_r": chem_scores["per_edge_r"]["C_K"],
                    "O_K_r": chem_scores["per_edge_r"]["O_K"],
                    "F_K_r": chem_scores["per_edge_r"]["F_K"],
                    "boundary_k_edge_nrmse": chem_scores["boundary_k_edge_nrmse"],
                    "boundary_k_edge_nrmse_pca8": chem_scores.get("boundary_k_edge_nrmse_pca8", chem_scores["boundary_k_edge_nrmse"]),
                    "cube_err_raw_pct": chem_scores.get("cube_err_raw_pct", 0.0),
                    "cube_err_pca8_pct": chem_scores.get("cube_err_pca8_pct", 0.0),
                    "pca8_err_reduction_pct": chem_scores.get("pca8_err_reduction_pct", 0.0),
                    "map_nrmse_pca8": chem_scores.get("map_nrmse_pca8", 0.0),
                    "mean_step_px": chem_scores["mean_step_px"],
                    "elapsed_s": res.elapsed_s,
                }
                rows.append(rec_entry)
                mode_reports[mode] = {**rec_entry, "pre_flight_gate": gate, "chem_details": chem_scores}
                print(
                    f"  [{tag} | {mode:25s}] gate={gate['status']:8s} pts={rec_entry['samples_used']:3d} "
                    f"dwell={rec_entry['dwell_used']:.3f} D/Dc={rec_entry['d_visit_over_dc_organic']:.2f} "
                    f"cube_err={rec_entry['cube_err_raw_pct']:.1f}%->{rec_entry['cube_err_pca8_pct']:.1f}% "
                    f"chem_r={rec_entry['mean_k_edge_r']:.3f}/{rec_entry['chem_r_pca8']:.3f} "
                    f"({res.elapsed_s:.1f}s)",
                    flush=True,
                )

                if tag == "id1422":
                    if "truth_ck" not in vis_payload:
                        vis_payload["truth_ck"] = truth_edges["C_K"]
                        vis_payload["modes"] = {}
                    vis_payload["modes"][mode] = {
                        "points": np.asarray(res.points, dtype=np.int64),
                        "rec_ck": rec_maps["C_K"],
                        "ck_r": chem_scores["per_edge_r"]["C_K"],
                        "d_over_dc": round(d_over_dc, 2),
                    }

            dataset_reports[tag] = {
                "file": dm_path.name,
                "shape": [ny, nx, int(load_info["spectral_channels"])],
                "gain_adu_per_e": load_info["gain_adu_per_e"],
                "gain_method": load_info["gain_method"],
                "temview_calibration": cal,
                "interlock": interlock,
                "modes": mode_reports,
            }

    return {"datasets": dataset_reports, "rows": rows, "vis_id1422": vis_payload}


def _plot_summary(rows: list[dict[str, Any]], vis_id1422: dict[str, Any], out_path: Path) -> None:
    ds_tags = [t for t in ("id964", "id1385", "id1422") if any(r["dataset"] == t for r in rows)]
    fig = plt.figure(figsize=(14.5, 8.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.38, wspace=0.28)

    # Top row: 3 metrics across datasets (span first 3,4 cols cleanly via subgridspec)
    gs_top = gs[0, :].subgridspec(1, 3, wspace=0.26)
    x = np.arange(len(ds_tags))
    w = 0.19
    offsets = np.linspace(-1.5 * w, 1.5 * w, len(MODE_ORDER))

    top_specs = [
        ("dt_map_pearson_r", "DTMicroscope Map Pearson r  ↑", "(A) Live Twin Map Fidelity (10% Budget)", None),
        ("mean_k_edge_r", "Mean C/O/F K-Edge r  ↑", "(B) Chemical Map Fidelity vs. Pristine Truth", None),
        ("d_visit_over_dc_organic", "Local Visit Dose / Dc (organic)  ↓", "(C) Radiolysis Safety Interlock (< 1.0 Safe)", 1.0),
    ]
    for col, (metric, ylab, title, thresh) in enumerate(top_specs):
        ax = fig.add_subplot(gs_top[0, col])
        for m_i, mode in enumerate(MODE_ORDER):
            vals = [
                next(r[metric] for r in rows if r["dataset"] == tag and r["mode"] == mode)
                for tag in ds_tags
            ]
            ax.bar(
                x + offsets[m_i],
                vals,
                width=w,
                color=MODE_COLORS[mode],
                label=MODE_LABELS[mode] if col == 0 else None,
                edgecolor="#0f172a",
                linewidth=0.5,
            )
        if thresh is not None:
            ax.axhline(thresh, color="#b91c1c", ls="--", lw=1.4, label="Dc limit (1.0)" if col == 2 else None)
            ax.set_ylim(0.0, 2.30)
            ax.text(0.02, thresh + 0.05, "unsafe (>1.0)", color="#b91c1c", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([DATASET_SHORT_LABELS.get(t, t) for t in ds_tags], fontsize=8.5)
        ax.set_ylabel(ylab, fontsize=9)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    # Bottom row: Held-out id1422 Bisalt SEI C-K map + live probe coordinates
    if vis_id1422 and "modes" in vis_id1422:
        truth_ck = vis_id1422["truth_ck"]
        vmin, vmax = float(np.percentile(truth_ck, 1)), float(np.percentile(truth_ck, 99.5))
        panels = [
            ("truth", "Held-Out id1422 (Bisalt)\nPristine C-K Truth", truth_ck, None),
            ("uniform_grid_full_dwell", None, vis_id1422["modes"]["uniform_grid_full_dwell"]["rec_ck"], vis_id1422["modes"]["uniform_grid_full_dwell"]),
            ("pace_gp_ucb_profile", None, vis_id1422["modes"]["pace_gp_ucb_profile"]["rec_ck"], vis_id1422["modes"]["pace_gp_ucb_profile"]),
            ("pace_gp_ucb_agnostic", None, vis_id1422["modes"]["pace_gp_ucb_agnostic"]["rec_ck"], vis_id1422["modes"]["pace_gp_ucb_agnostic"]),
        ]
        for idx, (mkey, fixed_title, img, info) in enumerate(panels):
            ax = fig.add_subplot(gs[1, idx])
            ax.imshow(img, cmap="viridis", vmin=vmin, vmax=vmax, origin="upper")
            if info is not None:
                pts = info["points"]
                ax.scatter(pts[:, 0], pts[:, 1], s=4.5, c="#f8fafc", alpha=0.72, edgecolors="#0f172a", linewidths=0.3)
                short = MODE_LABELS[mkey].replace("Uniform Grid (Full Dwell, No Interlock)", "Uniform Grid (Full Dwell)")
                ax.set_title(f"{short}\npts={len(pts)}, C-K r={info['ck_r']:.2f}, D/Dc={info['d_over_dc']:.2f}", fontsize=8.2, fontweight="bold")
            else:
                ax.set_title(fixed_title, fontsize=8.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.96),
        ncol=4,
        fontsize=8.2,
        frameon=False,
    )
    fig.suptitle(
        "Live Coupled Digital-Twin Zero-Shot Benchmark (TEM-view Calibrated Interlock + DTMicroscope Closed Loop, 10% Budget)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


async def async_main(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = coupled_twin._resolve_paths()
    dataset_paths = _resolve_dataset_paths(args.datasets)

    profile = load_profile(args.profile)
    agnostic_profile = load_profile("agnostic_unsupervised")

    scan_grids: dict[str, int] = {}
    for p in dataset_paths:
        ds = load_dm4_cube(p)
        ny, nx, _ = ds.cube.shape
        scan_grids[_dataset_tag(p)] = int(max(nx, ny))

    print(f"[stage 1] Calibrating cryo-LN2 dose footprint via TEM-view (offline={args.offline})...")
    temview_cal = await calibrate_with_temview(
        tv_dir=paths["tv_dir"],
        scan_grids=scan_grids,
        kv=args.kv,
        fov_nm=args.fov_nm,
        current_pA=args.current_pA,
        dwell_us=args.dwell_us,
        out_dir=args.out_dir,
        offline=args.offline,
    )
    print(f"  TEM-view mode: {temview_cal['mode']}")
    for tag, cal in temview_cal["per_dataset"].items():
        interlock = profile.compute_dwell_cap(cal["nominal_scan_dose_e_a2"], kv=args.kv, temp_k=cal["temperature_K"], safety_factor=args.safety_factor)
        print(
            f"  [{tag}] scan={cal['scan_n']} T={cal['temperature_K']}K "
            f"nom_dose={cal['nominal_scan_dose_e_a2']} e-/A2  Dc_lim={interlock['dc_limiting_e_a2']}  "
            f"dwell_cap={interlock['dwell_cap']:.4f} (D/Dc={interlock['d_over_dc_at_cap']:.2f})"
        )

    print(f"[stage 2] Running closed-loop policies over live dtmicroscope-mcp ({args.budget_frac:.0%} budget)...")
    dt_res = await run_live_dtmicroscope(
        dt_dir=paths["dt_dir"],
        catalog_csv=paths["catalog_csv"],
        dataset_paths=dataset_paths,
        temview_cal=temview_cal,
        profile=profile,
        agnostic_profile=agnostic_profile,
        budget_frac=args.budget_frac,
        kv=args.kv,
        fov_nm=args.fov_nm,
        current_pA=args.current_pA,
        dwell_us=args.dwell_us,
        safety_factor=args.safety_factor,
        pca_rank=args.pca_rank,
        seed=args.seed,
        out_dir=args.out_dir,
    )

    rows = dt_res["rows"]
    csv_path = args.out_dir / "live_pace_sei_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_payload = {
        "config": {
            "budget_frac": args.budget_frac,
            "profile": profile.name,
            "agnostic_profile": agnostic_profile.name,
            "safety_factor": args.safety_factor,
            "pca_rank": args.pca_rank,
            "kv": args.kv,
            "fov_nm": args.fov_nm,
            "current_pA": args.current_pA,
            "dwell_us": args.dwell_us,
            "seed": args.seed,
        },
        "temview_calibration": temview_cal,
        "datasets": dt_res["datasets"],
        "summary_rows": rows,
        "elapsed_total_s": round(time.perf_counter() - t0, 2),
    }
    json_path = args.out_dir / "live_pace_sei_results.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    fig_path = args.out_dir / "live_pace_sei_zeroshot_summary.png"
    _plot_summary(rows, dt_res["vis_id1422"], fig_path)

    def _sha256_file(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    try:
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=IDEA_ROOT, text=True).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=IDEA_ROOT, text=True).strip())
    except Exception:
        git_commit, git_dirty = "unknown", True

    code_files = [
        IDEA_ROOT / "src" / "beam_damage.py",
        IDEA_ROOT / "src" / "sei_physics.py",
        IDEA_ROOT / "src" / "pace_policy.py",
        IDEA_ROOT / "src" / "chemistry_profiles.py",
        IDEA_ROOT / "scripts" / "run_live_pace_sei.py",
    ]
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "config": json_payload["config"],
        "code_sha256": {str(p.relative_to(IDEA_ROOT)): _sha256_file(p) for p in code_files if p.exists()},
        "artifact_sha256": {p.name: _sha256_file(p) for p in (csv_path, json_path, fig_path) if p.exists()},
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] Saved CSV={csv_path.name}, JSON={json_path.name}, PNG={fig_path.name}, manifest.json in {time.perf_counter() - t0:.1f}s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--budget-frac", type=float, default=0.10)
    ap.add_argument("--profile", type=str, default="li_cryo_sei")
    ap.add_argument("--safety-factor", type=float, default=0.5)
    ap.add_argument("--pca-rank", type=int, default=8)
    ap.add_argument("--kv", type=float, default=200.0)
    ap.add_argument("--fov-nm", type=float, default=50.0)
    ap.add_argument("--current-pA", type=float, default=1.0)
    ap.add_argument("--dwell-us", type=float, default=1000.0)
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=IDEA_ROOT / "results" / "live_pace_sei")
    args = ap.parse_args()
    return asyncio.run(async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
