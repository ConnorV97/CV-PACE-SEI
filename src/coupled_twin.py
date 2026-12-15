#!/usr/bin/env python3
"""Programmatic Dual-Twin Orchestrator: DTMicroscope (empirical replay) + unmodified TEM-view (physics).

License-clean: uses unmodified upstream TEM-view over stdio MCP (with offline fallback)
and MIT-licensed DTMicroscope + sei_physics.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from fastmcp import Client
from fastmcp.client.transports import StdioTransport

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import sei_physics  # noqa: E402


def _parse_mcp_result(res: Any) -> dict[str, Any]:
    if hasattr(res, "data") and isinstance(res.data, dict):
        return res.data
    if hasattr(res, "structured_content") and isinstance(res.structured_content, dict):
        return res.structured_content
    for item in getattr(res, "content", []):
        txt = getattr(item, "text", None)
        if txt:
            return json.loads(txt)
    raise RuntimeError(f"Unparseable MCP response: {res}")


def _venv_python(venv_parent: Path) -> Path:
    """Return cross-platform Python executable inside a .venv directory."""
    if os.name == "nt":
        return venv_parent / ".venv" / "Scripts" / "python.exe"
    return venv_parent / ".venv" / "bin" / "python"


def _resolve_paths() -> dict[str, Path | None]:
    """Locate dtmicroscope-mcp, TEM-view, and STEM-Bank-26 .dm4 files across project layouts."""
    hackathon_root = ROOT_DIR.parents[1] if len(ROOT_DIR.parents) > 1 and (ROOT_DIR.parents[1] / "mcp_servers").exists() else None

    # Prefer self-contained mcp/dtmicroscope-mcp if synced, else workspace mcp_servers/dtmicroscope-mcp
    local_dt_dir = ROOT_DIR / "mcp" / "dtmicroscope-mcp"
    ws_dt_dir = (hackathon_root / "mcp_servers" / "dtmicroscope-mcp") if hackathon_root else None
    if _venv_python(local_dt_dir).exists():
        dt_dir = local_dt_dir
    elif ws_dt_dir and _venv_python(ws_dt_dir).exists():
        dt_dir = ws_dt_dir
    else:
        dt_dir = local_dt_dir

    # Locate unmodified TEM-view MCP server
    tv_candidates = [
        ROOT_DIR / "external" / "TEM-view",
        ROOT_DIR.parent / "TEM-view",
        (hackathon_root / "mcp_servers" / "TEM-view") if hackathon_root else None,
    ]
    tv_dir = next((p for p in tv_candidates if p and (p / "tools" / "temview-mcp" / "server.mjs").exists()), None)

    # Locate STEM-Bank-26 .dm4 cubes
    data_candidates = [
        ROOT_DIR / "data",
        (hackathon_root / "datasets" / "STEM-Bank-26" / "smoke_test_05A") if hackathon_root else None,
    ]
    dm4_files: dict[str, Path] = {}
    for d in data_candidates:
        if not d or not d.exists():
            continue
        for fn in sorted(d.rglob("*.dm4")):
            if "945" in fn.name and "id945" not in dm4_files:
                dm4_files["id945"] = fn
            elif "1385" in fn.name and "id1385" not in dm4_files:
                dm4_files["id1385"] = fn

    catalog_csv = (
        hackathon_root / "datasets" / "STEM-Bank-26" / "material_catalog.csv"
        if hackathon_root and (hackathon_root / "datasets" / "STEM-Bank-26" / "material_catalog.csv").exists()
        else ROOT_DIR / "data" / "material_catalog.csv"
    )
    return {
        "dt_dir": dt_dir,
        "tv_dir": tv_dir,
        "catalog_csv": catalog_csv if catalog_csv.exists() else None,
        "id945": dm4_files.get("id945"),
        "id1385": dm4_files.get("id1385"),
    }


async def _run_temview_checks(
    tv_dir: Path | None,
    xyz_path: Path,
    out_dir: Path,
    offline: bool,
) -> dict[str, Any]:
    """Run unmodified TEM-view cryo-LN2 footprint + custom sei_mosaic.xyz simulations."""
    node_bin = shutil.which("node")
    if offline or tv_dir is None or node_bin is None:
        reason = "offline flag" if offline else ("TEM-view not found" if tv_dir is None else "node not found")
        reg_full = sei_physics.compute_dose_regimes(100.0, 10000.0, fov_nm=820.0, scan_n=40, sampled_fraction=1.0, dwell_fraction=1.0)
        reg_sparse = sei_physics.compute_dose_regimes(100.0, 10000.0, fov_nm=820.0, scan_n=40, sampled_fraction=0.10, dwell_fraction=1.0)
        reg_lowdwell = sei_physics.compute_dose_regimes(100.0, 10000.0, fov_nm=820.0, scan_n=40, sampled_fraction=1.0, dwell_fraction=0.10)
        return {
            "mode": "offline_analytical_fallback",
            "reason": reason,
            "dose_regimes": {
                "full_raster": reg_full.to_dict(),
                "sparse_10pct_pixels": reg_sparse.to_dict(),
                "low_dwell_10pct": reg_lowdwell.to_dict(),
            },
            "phase_evaluation_at_20_e_a2": sei_physics.evaluate_phase_ratios(20.0, kv=200.0, temp_k=100.0),
        }

    server_mjs = tv_dir / "tools" / "temview-mcp" / "server.mjs"
    env = {
        **os.environ,
        "TEMVIEW_PORT": "18792",
        "TEMVIEW_OUT": str(out_dir / "temview_out"),
    }
    transport = StdioTransport(command=node_bin, args=[str(server_mjs)], env=env)
    async with Client(transport) as tv:
        tools = sorted(t.name for t in await tv.list_tools())

        # 1. Footprint check for cryo-LN2 200 kV across nominal vs 10%-dwell STEM/EELS scan plans
        fp_nom = _parse_mcp_result(
            await tv.call_tool(
                "footprint",
                {
                    "mode": "stem",
                    "specimen": "mof",
                    "kV": 200,
                    "holder": "ln2",
                    "fov_nm": 100.0,
                    "dose": 20.0,
                    "plan": {"scan": 32, "dwell_us": 200, "current_pA": 1},
                },
            )
        )
        fp_lowdwell = _parse_mcp_result(
            await tv.call_tool(
                "footprint",
                {
                    "mode": "stem",
                    "specimen": "mof",
                    "kV": 200,
                    "holder": "ln2",
                    "fov_nm": 100.0,
                    "dose": 20.0,
                    "plan": {"scan": 32, "dwell_us": 20, "current_pA": 1},
                },
            )
        )

        # 2. Simulate custom Peled-mosaic SEI .xyz in unmodified TEM-view (STEM & EELS)
        sim_stem = _parse_mcp_result(
            await tv.call_tool(
                "simulate",
                {
                    "mode": "stem",
                    "xyz_file": str(xyz_path),
                    "kV": 200,
                    "holder": "ln2",
                    "dose": 20.0,
                    "realistic": True,
                    "out": str(out_dir / "temview_sei_mosaic_stem.npz"),
                },
            )
        )
        sim_eels = _parse_mcp_result(
            await tv.call_tool(
                "simulate",
                {
                    "mode": "eels",
                    "xyz_file": str(xyz_path),
                    "kV": 200,
                    "holder": "ln2",
                    "dose": 20.0,
                    "realistic": True,
                    "analysis": "identify_edges",
                    "out": str(out_dir / "temview_sei_mosaic_eels.npz"),
                },
            )
        )

    # Pair TEM-view cryo temperature & Dc with multi-phase SEI calibration + local probe dose
    temp_k = float(sim_eels.get("temperature_K", 100.0))
    nom_dose_scan = float(fp_nom["dose_e_per_A2"])
    low_dose_scan = float(fp_lowdwell["dose_e_per_A2"])
    tv_current_pa = float(fp_nom.get("probe_current_pA", 100.0))

    reg_nom = sei_physics.compute_dose_regimes(tv_current_pa, 200.0, fov_nm=100.0, scan_n=32, sampled_fraction=1.0, dwell_fraction=1.0)
    reg_sparse = sei_physics.compute_dose_regimes(tv_current_pa, 200.0, fov_nm=100.0, scan_n=32, sampled_fraction=0.10, dwell_fraction=1.0)
    reg_lowdwell = sei_physics.compute_dose_regimes(tv_current_pa, 200.0, fov_nm=100.0, scan_n=32, sampled_fraction=1.0, dwell_fraction=0.10)

    return {
        "mode": "live_temview_mcp_unmodified",
        "tools_count": len(tools),
        "mof_cryo_ln2_footprint_nominal": {
            "scan_dose_e_a2": nom_dose_scan,
            "Dc_mof_e_a2": fp_nom.get("critical_dose_e_per_A2"),
            "dose_over_critical_mof": fp_nom.get("dose_over_critical"),
            "probe_current_pA": fp_nom.get("probe_current_pA"),
            "plan": fp_nom.get("plan"),
            "acquire_s": fp_nom.get("acquire_s"),
        },
        "mof_cryo_ln2_footprint_10pct_dwell": {
            "scan_dose_e_a2": low_dose_scan,
            "Dc_mof_e_a2": fp_lowdwell.get("critical_dose_e_per_A2"),
            "dose_over_critical_mof": fp_lowdwell.get("dose_over_critical"),
            "probe_current_pA": fp_lowdwell.get("probe_current_pA"),
            "plan": fp_lowdwell.get("plan"),
            "acquire_s": fp_lowdwell.get("acquire_s"),
        },
        "sei_mosaic_xyz_stem": {
            "specimen": sim_stem.get("specimen"),
            "temperature_K": sim_stem.get("temperature_K"),
            "arrays": sim_stem.get("arrays"),
            "file": sim_stem.get("file"),
        },
        "sei_mosaic_xyz_eels": {
            "specimen": sim_eels.get("specimen"),
            "temperature_K": sim_eels.get("temperature_K"),
            "arrays": sim_eels.get("arrays"),
            "analysis": sim_eels.get("analysis"),
            "file": sim_eels.get("file"),
        },
        "multiphase_sei_calibration": {
            "at_20_e_a2": sei_physics.evaluate_phase_ratios(20.0, kv=200.0, temp_k=temp_k),
            "at_nominal_scan_dose": sei_physics.evaluate_phase_ratios(nom_dose_scan, kv=200.0, temp_k=temp_k),
            "at_10pct_dwell_scan_dose": sei_physics.evaluate_phase_ratios(low_dose_scan, kv=200.0, temp_k=temp_k),
        },
        "dual_dose_regimes_100nm_32x32_1pA": {
            "full_raster": reg_nom.to_dict(),
            "sparse_10pct_pixels": reg_sparse.to_dict(),
            "low_dwell_10pct": reg_lowdwell.to_dict(),
        },
    }


async def _run_dtmicroscope_checks(
    dt_dir: Path,
    catalog_csv: Path | None,
    dm4_paths: dict[str, Path | None],
    out_dir: Path,
) -> dict[str, Any]:
    """Verify gain-calibrated thinning, full-res K-edge ELNES, and active-EELS via dtmicroscope-mcp."""
    python_bin = _venv_python(dt_dir)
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
    report: dict[str, Any] = {"server_path": str(server_py), "datasets": {}}

    async with Client(transport) as dt:
        # 1. Real STEM-Bank-26 .dm4 checks (ID 945 & ID 1385)
        for name, dm_path in dm4_paths.items():
            if dm_path is None or not dm_path.exists():
                continue
            info = _parse_mcp_result(
                await dt.call_tool("load_dataset", {"data_source": str(dm_path), "dose_budget": 100.0})
            )
            nx, ny = int(info["grid_width_nx"]), int(info["grid_height_ny"])
            probe_x, probe_y = nx // 2, ny // 2

            # Default 128-bin downsampled readout vs. full-res native K-edge windows
            ds_pt = _parse_mcp_result(
                await dt.call_tool("acquire_spectrum", {"x": probe_x, "y": probe_y, "dwell_fraction": 1.0})
            )
            ds_edges = sei_physics.measure_k_edges(np.array(ds_pt["energy_axis"]), np.array(ds_pt["spectrum"]))

            edge_windows = {
                "C_K": [250.0, 320.0],
                "O_K": [495.0, 565.0],
                "F_K": [650.0, 720.0],
            }
            full_edges: dict[str, Any] = {}
            thin_sweep: dict[str, Any] = {}

            for dwell in [1.0, 0.4, 0.1]:
                await dt.call_tool("reset_session", {"dose_budget": 100.0})
                dwell_edges: dict[str, Any] = {}
                for ek, win in edge_windows.items():
                    # Re-use same pixel at fresh session so exact same spatial coordinate is compared
                    await dt.call_tool("reset_session", {"dose_budget": 100.0})
                    res = _parse_mcp_result(
                        await dt.call_tool(
                            "acquire_spectrum",
                            {
                                "x": probe_x,
                                "y": probe_y,
                                "dwell_fraction": dwell,
                                "energy_window": win,
                                "seed": 42,
                            },
                        )
                    )
                    m = sei_physics.measure_k_edges(np.array(res["energy_axis"]), np.array(res["spectrum"]))
                    if ek in m:
                        dwell_edges[ek] = {
                            **m[ek],
                            "raw_channels": res["raw_channels"],
                            "downsampled": res["downsampled"],
                        }
                if dwell == 1.0:
                    full_edges = dwell_edges
                thin_sweep[f"dwell_{dwell:.1f}"] = dwell_edges

            # Compare 128-bin downsampled peak/centroid error against full-res (dwell=1.0)
            downsampling_bias: dict[str, Any] = {}
            for ek in ("C_K", "O_K", "F_K"):
                if ek in ds_edges and ek in full_edges:
                    downsampling_bias[ek] = {
                        "downsampled_step_ev": ds_edges[ek]["channel_spacing_ev"],
                        "native_step_ev": full_edges[ek]["channel_spacing_ev"],
                        "peak_shift_ev": round(ds_edges[ek]["peak_energy_ev"] - full_edges[ek]["peak_energy_ev"], 3),
                        "centroid_shift_ev": round(ds_edges[ek]["centroid_energy_ev"] - full_edges[ek]["centroid_energy_ev"], 3),
                        "jump_ratio_downsampled": ds_edges[ek]["jump_ratio"],
                        "jump_ratio_native": full_edges[ek]["jump_ratio"],
                    }

            report["datasets"][name] = {
                "file": dm_path.name,
                "shape": [ny, nx, int(info["spectral_channels"])],
                "energy_range": info["energy_range"],
                "gain_adu_per_e": info["gain_adu_per_e"],
                "gain_method": info["gain_method"],
                "probe_pixel": [probe_x, probe_y],
                "downsampling_bias_128bin_vs_native": downsampling_bias,
                "dwell_thinning_sweep": thin_sweep,
            }

        # 2. Synthetic dose-coupled multi-phase SEI cube check (15% spatial vs. 10% low-dwell)
        haadf_low, cube_low, e_ax = sei_physics.generate_synthetic_sei_cube(dose_e_per_a2=15.0, kv=200.0, temp_k=100.0)
        haadf_hi, cube_hi, _ = sei_physics.generate_synthetic_sei_cube(dose_e_per_a2=60.0, kv=200.0, temp_k=100.0)
        syn_low_npz = out_dir / "synthetic_sei_15e.npz"
        syn_hi_npz = out_dir / "synthetic_sei_60e.npz"
        np.savez(syn_low_npz, haadf=haadf_low, eels=cube_low, energy=e_ax)
        np.savez(syn_hi_npz, haadf=haadf_hi, eels=cube_hi, energy=e_ax)

        # Compare C_K at (16, 6) [organic shell] under 15 e-/A^2 vs 60 e-/A^2
        shell_metrics: dict[str, Any] = {}
        for label, npz_p in [("dose_15_e_a2", syn_low_npz), ("dose_60_e_a2", syn_hi_npz)]:
            s_info = _parse_mcp_result(
                await dt.call_tool("load_dataset", {"data_source": str(npz_p), "dose_budget": 160.0})
            )
            sp = _parse_mcp_result(
                await dt.call_tool("acquire_spectrum", {"x": 16, "y": 6, "energy_window": [250.0, 320.0]})
            )
            m_ck = sei_physics.measure_k_edges(np.array(sp["energy_axis"]), np.array(sp["spectrum"])).get("C_K", {})
            shell_metrics[label] = {
                "gain_adu_per_e": s_info["gain_adu_per_e"],
                "C_K": m_ck,
            }

        # Active 15% uniform grid reconstruction check on synthetic 15 e-/A^2 cube
        await dt.call_tool("load_dataset", {"data_source": str(syn_low_npz), "dose_budget": 160.0})
        pts = [[x, y] for y in range(1, 32, 3) for x in range(1, 32, 3)][:154]
        await dt.call_tool("acquire_batch", {"points": pts, "dwell_fraction": 1.0})
        recon = _parse_mcp_result(await dt.call_tool("evaluate_reconstruction", {"method": "linear"}))

        report["synthetic_multiphase_sei"] = {
            "npz_15_e_a2": str(syn_low_npz),
            "npz_60_e_a2": str(syn_hi_npz),
            "organic_shell_radiolysis_check": shell_metrics,
            "sparse_15pct_reconstruction": {
                "samples_used": recon["samples_used"],
                "dose_reduction_factor": recon["dose_reduction_factor"],
                "map_nrmse": recon["map_nrmse"],
                "map_pearson_r": recon["map_pearson_r"],
            },
        }

    return report


async def run_all(offline: bool = False) -> dict[str, Any]:
    paths = _resolve_paths()
    out_dir = ROOT_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    xyz_path = ROOT_DIR / "assets" / "sei_mosaic.xyz"
    xyz_meta = sei_physics.generate_sei_mosaic_xyz(xyz_path)

    tv_res = await _run_temview_checks(paths["tv_dir"], xyz_path, out_dir, offline=offline)
    dt_res = await _run_dtmicroscope_checks(
        paths["dt_dir"],
        paths["catalog_csv"],
        {"id945": paths["id945"], "id1385": paths["id1385"]},
        out_dir,
    )

    payload = {
        "sei_mosaic_xyz": xyz_meta,
        "temview_physics": tv_res,
        "dtmicroscope_empirical": dt_res,
    }
    out_json = out_dir / "coupled_twin_validation.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run coupled DTMicroscope + unmodified TEM-view validation.")
    parser.add_argument("--offline", action="store_true", help="Skip Node TEM-view MCP and use analytical fallback.")
    args = parser.parse_args()
    res = asyncio.run(run_all(offline=args.offline))
    print(f"Saved validation summary to {ROOT_DIR / 'results' / 'coupled_twin_validation.json'}")
    print(f"Custom SEI .xyz atoms: {res['sei_mosaic_xyz']['total_atoms']} ({res['sei_mosaic_xyz']['element_counts']})")
    print(f"TEM-view mode: {res['temview_physics']['mode']}")
    for k, d in res["dtmicroscope_empirical"]["datasets"].items():
        print(f"DTMicroscope {k}: gain={d['gain_adu_per_e']} ADU/e- ({d['gain_method']}), shape={d['shape']}")


if __name__ == "__main__":
    main()
