#!/usr/bin/env python3
"""Teammate One-Command Setup Helper for PACE-SEI Coupled Dual-Twin MCP.

Cross-platform (macOS, Linux, Windows):
- Checks Python (3.11-3.12 recommended), uv, git, Node.js, and npm.
- Syncs mcp/dtmicroscope-mcp via `uv sync`.
- Downloads STEM-Bank-26 cryo-SEI .dm4 cubes (all 5 sessions by default, or --smoke-only).
- Optionally clones unmodified upstream TEM-view (--clone-temview) and installs its MCP deps.
- Prints ready-to-paste MCP configs for Claude Code, Claude Desktop, Antigravity, and Cursor.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

IDEA_ROOT = Path(__file__).resolve().parent.parent
MCP_DT_DIR = IDEA_ROOT / "mcp" / "dtmicroscope-mcp"
DATA_DIR = IDEA_ROOT / "data"
CATALOG_CSV = DATA_DIR / "material_catalog.csv"
OUT_DT_DIR = IDEA_ROOT / "results" / "dt_out"
OUT_TV_DIR = IDEA_ROOT / "results" / "temview_out"
DOWNLOAD_SCRIPT = IDEA_ROOT / "scripts" / "download_smoke_data.py"
TEMVIEW_REPO_URL = "https://github.com/Advanced-EM/TEM-view.git"


def _venv_python(venv_parent: Path) -> Path:
    if os.name == "nt":
        return venv_parent / ".venv" / "Scripts" / "python.exe"
    return venv_parent / ".venv" / "bin" / "python"


def _find_temview() -> Path | None:
    candidates = [
        IDEA_ROOT / "external" / "TEM-view",
        IDEA_ROOT.parent / "TEM-view",
        (IDEA_ROOT.parents[1] / "mcp_servers" / "TEM-view") if len(IDEA_ROOT.parents) > 1 else None,
    ]
    for cand in candidates:
        if cand and (cand / "tools" / "temview-mcp" / "server.mjs").exists():
            return cand.resolve()
    return None


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Setup PACE-SEI local stdio MCP servers and cryo-SEI data.")
    parser.add_argument("--check-only", action="store_true", help="Inspect environment and print MCP configs without installing or downloading.")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading STEM-Bank-26 .dm4 cubes.")
    parser.add_argument("--smoke-only", action="store_true", help="Download only the 2 compact smoke cubes (IDs 945 & 1385) instead of all 5 cryo-SEI sessions.")
    parser.add_argument("--clone-temview", action="store_true", help="Clone unmodified upstream Advanced-EM/TEM-view into external/TEM-view and run npm install.")
    args = parser.parse_args()

    uv_bin = shutil.which("uv")
    node_bin = shutil.which("node")
    npm_bin = shutil.which("npm")
    git_bin = shutil.which("git")
    tv_dir = _find_temview()

    print("=== PACE-SEI Dual-Twin Environment Check ===")
    print(f"OS             : {sys.platform}")
    print(f"Repo root      : {IDEA_ROOT}")
    print(f"Python         : {sys.version.split()[0]} ({sys.executable})")
    print(f"uv             : {uv_bin or 'NOT FOUND (install: https://docs.astral.sh/uv/)'}")
    print(f"node           : {node_bin or 'NOT FOUND (optional for TEM-view MCP; offline fallback works without Node)'}")
    print(f"TEM-view (opt) : {tv_dir or 'Not cloned yet (pass --clone-temview or see instructions below)'}")

    if not args.check_only:
        if uv_bin:
            _run([uv_bin, "sync"], cwd=MCP_DT_DIR)
        else:
            print("Warning: uv not found; install uv or create a venv with requirements.txt.")

        if not args.skip_download and DOWNLOAD_SCRIPT.exists():
            dl_cmd = [sys.executable, str(DOWNLOAD_SCRIPT)]
            if not args.smoke_only:
                dl_cmd.append("--all-sessions")
            _run(dl_cmd, cwd=IDEA_ROOT)

        if args.clone_temview:
            target_tv = IDEA_ROOT / "external" / "TEM-view"
            if tv_dir is not None:
                print(f"TEM-view already present at {tv_dir}; skipping clone.")
                target_tv = tv_dir
            elif git_bin:
                target_tv.parent.mkdir(parents=True, exist_ok=True)
                _run([git_bin, "clone", "--depth", "1", TEMVIEW_REPO_URL, str(target_tv)])
            else:
                print("Warning: git not found; cannot clone TEM-view automatically.")

            tv_mcp_dir = target_tv / "tools" / "temview-mcp"
            if tv_mcp_dir.exists() and not (tv_mcp_dir / "node_modules").exists():
                if npm_bin:
                    _run([npm_bin, "install"], cwd=tv_mcp_dir)
                else:
                    print("Warning: npm not found; run `npm install` inside external/TEM-view/tools/temview-mcp manually.")
            tv_dir = _find_temview()

    dt_python = _venv_python(MCP_DT_DIR)
    if not dt_python.exists() and len(IDEA_ROOT.parents) > 1:
        ws_dt_python = _venv_python(IDEA_ROOT.parents[1] / "mcp_servers" / "dtmicroscope-mcp")
        dt_python_str = str(ws_dt_python if ws_dt_python.exists() else dt_python)
    else:
        dt_python_str = str(dt_python)

    dt_server = str(MCP_DT_DIR / "server.py")
    tv_server = str((tv_dir / "tools" / "temview-mcp" / "server.mjs") if tv_dir else (IDEA_ROOT / "external" / "TEM-view" / "tools" / "temview-mcp" / "server.mjs"))
    node_cmd = node_bin or "node"

    dt_env: dict[str, str] = {"DTMICROSCOPE_OUT": str(OUT_DT_DIR)}
    if CATALOG_CSV.exists():
        dt_env["STEM_BANK_CATALOG"] = str(CATALOG_CSV)

    mcp_config = {
        "mcpServers": {
            "dtmicroscope": {
                "command": dt_python_str,
                "args": [dt_server],
                "env": dt_env,
            },
            "temview": {
                "command": node_cmd,
                "args": [tv_server],
                "env": {
                    "TEMVIEW_PORT": "8790",
                    "TEMVIEW_OUT": str(OUT_TV_DIR),
                },
            },
        }
    }

    print("\n=== Upstream TEM-view Status (License-Clean, Unmodified) ===")
    if tv_dir is None:
        print("Not found locally. Run with `--clone-temview`, or manually:")
        print(f"  git clone --depth 1 {TEMVIEW_REPO_URL} external/TEM-view")
        print("  cd external/TEM-view/tools/temview-mcp && npm install")
    else:
        print(f"Found unmodified TEM-view at: {tv_dir}")
        if not (tv_dir / "tools" / "temview-mcp" / "node_modules").exists():
            print(f"Install JS deps: cd \"{tv_dir / 'tools' / 'temview-mcp'}\" && npm install")

    print("\n=== Local stdio MCP JSON (Claude Desktop / Antigravity / Cursor) ===")
    print(json.dumps(mcp_config, indent=2))

    print("\n=== Claude Code CLI Quick Add (Project-Scoped or User-Scoped) ===")
    cat_flag = f" -e STEM_BANK_CATALOG=\"{CATALOG_CSV}\"" if CATALOG_CSV.exists() else ""
    print(f"claude mcp add dtmicroscope -e DTMICROSCOPE_OUT=\"{OUT_DT_DIR}\"{cat_flag} -- \"{dt_python_str}\" \"{dt_server}\"")
    print(f"claude mcp add temview -e TEMVIEW_PORT=8790 -e TEMVIEW_OUT=\"{OUT_TV_DIR}\" -- \"{node_cmd}\" \"{tv_server}\"")

    print("\n=== Quick Verification Commands ===")
    print(f"\"{dt_python_str}\" mcp/dtmicroscope-mcp/test_server.py")
    print(f"\"{dt_python_str}\" src/coupled_twin.py")
    print(f"\"{dt_python_str}\" scripts/benchmark_active_eels.py --budgets 0.15")


if __name__ == "__main__":
    main()
