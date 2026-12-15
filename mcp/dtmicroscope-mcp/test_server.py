#!/usr/bin/env python3
"""End-to-end stdio MCP smoke test for dtmicroscope-mcp."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

SERVER_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = SERVER_DIR / "server.py"
_WIN_PY = SERVER_DIR / ".venv" / "Scripts" / "python.exe"
_NIX_PY = SERVER_DIR / ".venv" / "bin" / "python"
PYTHON_BIN = _WIN_PY if _WIN_PY.exists() else (_NIX_PY if _NIX_PY.exists() else Path(os.environ.get("PYTHON", sys.executable)))
OUT_DIR = SERVER_DIR.parents[1] / "results" / "dt_out"
CATALOG_CSV = SERVER_DIR.parents[1] / "data" / "material_catalog.csv"


def _parse_result(res) -> dict:
    if hasattr(res, "data") and isinstance(res.data, dict):
        return res.data
    if hasattr(res, "structured_content") and isinstance(res.structured_content, dict):
        return res.structured_content
    for item in getattr(res, "content", []):
        txt = getattr(item, "text", None)
        if txt:
            return json.loads(txt)
    raise AssertionError(f"Could not parse MCP tool result: {res}")


async def main() -> None:
    env = {
        **os.environ,
        "DTMICROSCOPE_OUT": str(OUT_DIR),
        "STEM_BANK_CATALOG": str(CATALOG_CSV),
    }
    transport = StdioTransport(command=str(PYTHON_BIN), args=[str(SERVER_SCRIPT)], env=env)
    async with Client(transport) as client:
        tools = await client.list_tools()
        tool_names = sorted(t.name for t in tools)
        expected = sorted(
            [
                "load_dataset",
                "get_dataset_info",
                "get_survey_image",
                "acquire_spectrum",
                "acquire_batch",
                "check_dose_budget",
                "reset_session",
                "evaluate_reconstruction",
                "query_stem_bank_catalog",
            ]
        )
        assert tool_names == expected, f"Expected {expected}, got {tool_names}"
        print(f"ok   {len(tool_names)} tools listed cleanly over stdio")

        info = _parse_result(
            await client.call_tool("load_dataset", {"data_source": "synthetic_demo", "dose_budget": 50})
        )
        assert info["grid_width_nx"] == 32 and info["grid_height_ny"] == 32
        assert info["spectral_channels"] == 128
        print(f"ok   load_dataset synthetic_demo ({info['grid_width_nx']}x{info['grid_height_ny']}x{info['spectral_channels']})")

        survey = _parse_result(await client.call_tool("get_survey_image", {"save_png": True}))
        assert survey["png_path"] and Path(survey["png_path"]).exists()
        print(f"ok   get_survey_image saved {Path(survey['png_path']).name}")

        pt = _parse_result(await client.call_tool("acquire_spectrum", {"x": 11, "y": 10}))
        assert len(pt["spectrum"]) == 128
        assert pt["dose_budget"]["samples_used"] == 1
        print(f"ok   acquire_spectrum (11, 10) peak={pt['peak_energy']} eV")

        batch_pts = [[x, y] for y in range(2, 30, 5) for x in range(2, 30, 5)]
        batch = _parse_result(await client.call_tool("acquire_batch", {"points": batch_pts}))
        assert batch["dose_budget"]["samples_used"] == 1 + len(batch_pts)
        print(f"ok   acquire_batch ({len(batch_pts)} pts, total used={batch['dose_budget']['samples_used']}/50)")

        recon = _parse_result(await client.call_tool("evaluate_reconstruction", {"method": "linear"}))
        assert recon["map_pearson_r"] > 0.7
        assert Path(recon["comparison_png_path"]).exists()
        print(
            f"ok   evaluate_reconstruction r={recon['map_pearson_r']:.3f}, "
            f"NRMSE={recon['map_nrmse']:.3f}, dose_reduction={recon['dose_reduction_factor']}x"
        )

        cat = _parse_result(await client.call_tool("query_stem_bank_catalog", {"sample": "litfsi", "limit": 5}))
        assert cat["total_matches"] > 0
        print(f"ok   query_stem_bank_catalog('litfsi') -> {cat['total_matches']} matches")

        # Verify gain calibration, dwell_fraction thinning, and full-res edge window on real .dm4 if present
        id945_train = SERVER_DIR.parents[1] / "data" / "train" / "id945_cryo_1M_LiTFSI_damage_30nm_EELS_HL.dm4"
        id945_flat = SERVER_DIR.parents[1] / "data" / "id945_cryo_1M_LiTFSI_damage_30nm_EELS_HL.dm4"
        id945 = id945_train if id945_train.exists() else id945_flat
        if id945.exists():
            dm_info = _parse_result(
                await client.call_tool("load_dataset", {"data_source": str(id945), "dose_budget": 10})
            )
            assert dm_info["gain_adu_per_e"] > 0.5
            full_pt = _parse_result(
                await client.call_tool(
                    "acquire_spectrum",
                    {"x": 10, "y": 10, "dwell_fraction": 1.0, "energy_window": [275.0, 315.0]},
                )
            )
            assert full_pt["downsampled"] is False
            assert full_pt["raw_channels"] >= 150  # 0.25 eV/ch across 40 eV = 161 channels
            thin_pt = _parse_result(
                await client.call_tool(
                    "acquire_spectrum",
                    {"x": 11, "y": 10, "dwell_fraction": 0.1, "energy_window": [275.0, 315.0], "seed": 7},
                )
            )
            assert thin_pt["downsampled"] is False
            assert abs(thin_pt["dose_budget"]["effective_dose_units"] - 1.1) < 1e-6
            assert 0.05 < thin_pt["integrated_intensity"] / full_pt["integrated_intensity"] < 0.25
            print(
                f"ok   ID945 gain={dm_info['gain_adu_per_e']:.3f} ADU/e-, "
                f"window_ch={full_pt['raw_channels']} (0.25 eV/ch), "
                f"thin(0.1) ratio={thin_pt['integrated_intensity']/full_pt['integrated_intensity']:.3f}"
            )


if __name__ == "__main__":
    asyncio.run(main())
