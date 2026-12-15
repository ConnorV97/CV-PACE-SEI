# PACE-SEI Coupled Dual-Twin — Teammate Setup Guide

This repository pairs **`DTMicroscope`** (MIT License — empirical static replay of `STEM-Bank-26` JEOL NEOARM cryo-SEI `.dm4` cubes with gain-calibrated dwell thinning and full-resolution K-edge windowing) with **unmodified upstream `TEM-view`** (physics-based relativistic optics, Fourier-log EELS, and cryo-$\text{LN}_2$ radiolysis twin) via [`src/sei_physics.py`](src/sei_physics.py) and [`src/coupled_twin.py`](src/coupled_twin.py).

> **License Compliance:** `TEM-view`'s current `LICENSE` is *All Rights Reserved*. This repo **does not** modify or redistribute `TEM-view` source files. Instead, teammates clone unmodified upstream `Advanced-EM/TEM-view` locally into `external/TEM-view/` (gitignored), and our MIT-licensed bridge passes [`assets/sei_mosaic.xyz`](assets/sei_mosaic.xyz) to it over local `stdio` MCP.

---

## 1. Fastest Path: Let Claude Set Everything Up For You

Because this repo includes [`CLAUDE.md`](CLAUDE.md), teammates using **Claude Code** (or **Antigravity** / **Cursor**) can simply clone the repo, open it in their coding agent, and paste:

> **"Read `CLAUDE.md` and `TEAM_SETUP.md`, then set up this repo on my machine: sync `mcp/dtmicroscope-mcp` via `uv`, download all 5 cryo-SEI `.dm4` sessions, clone unmodified upstream `TEM-view` into `external/TEM-view` and install its `temview-mcp` npm dependencies, register both local `stdio` MCP servers (`dtmicroscope` and `temview`), and run `test_server.py` + `src/coupled_twin.py` to verify."**

---

## 2. Manual 3-Step Setup (macOS / Linux / Windows)

### Prerequisites
- **Python 3.11 or 3.12** (if using another system Python, `uv sync` will automatically fetch a compatible interpreter)
- **`uv`** (`curl -LsSf https://astral.sh/uv/install.sh | sh` on macOS/Linux; `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"` on Windows)
- **`git`** + **Node.js (>= 18) & `npm`** *(optional — only needed for live `TEM-view` MCP; `--offline` analytical fallback and `benchmark_active_eels.py` work without Node.js)*

### Run the Cross-Platform Bootstrap Script
From the repo root (`05a-cryo-stem-battery-sei/`):

```sh
# Full setup: syncs dtmicroscope-mcp, downloads all 5 cryo-SEI .dm4 sessions (~53 MB),
# clones unmodified TEM-view into external/TEM-view, and installs its npm packages.
python scripts/setup_team.py --clone-temview
```

Useful variants:
- `python scripts/setup_team.py --smoke-only` — pull only the 2 compact starter cubes (`ID 945` + `ID 1385`, ~20.5 MB)
- `python scripts/setup_team.py --check-only` — inspect paths and print ready-to-paste MCP configs without downloading

**What gets downloaded into `data/` (gitignored, separated by study role):**
- **`data/train/` (Training / Prior Tuning — `LiTFSI`):**
  1. `id936_cryo_FIB_1M_LiTFSI_CKedge_EELS_HL.dm4` (`4.16 MB`, `25×18×2048`, `0.05 eV/ch`)
  2. `id945_cryo_1M_LiTFSI_damage_30nm_EELS_HL.dm4` (`6.78 MB`, `24×32×2048`, `0.25 eV/ch`) *(also Gap 4 thinning benchmark)*
  3. `id964_cryo_1M_LiTFSI_add_electrolyte_CKedge_EELS_HL.dm4` (`17.18 MB`, `46×44×2048`, `0.25 eV/ch`)
- **`data/held_out/` (Held-Out Zero-Shot Test — Unseen Electrolytes, do not tune on these):**
  4. `id1385_cryo_4M_LiFSI_CKedge_EELS_HL.dm4` (`13.75 MB`, `40×40×2048`, `0.25 eV/ch`)
  5. `id1422_cryo_Bisalt_SEI_CKedge_EELS_HL.dm4` (`11.49 MB`, `29×48×2048`, `0.25 eV/ch`)
*(Plus small committable metadata files already in `data/`: `material_catalog.csv` and `cryo_sei_5session_trajectories.csv`.)*

---

## 3. Registering Local `stdio` MCP Servers in Your Client

Why local `stdio`? Each teammate runs an isolated `dtmicroscope` session state and an isolated `ws://127.0.0.1:8790` browser bridge — two teammates never overwrite each other's loaded `.dm4` cube or dose budget.

`setup_team.py` prints exact commands and JSON filled with **your machine's absolute paths**. Where to put them:

| Client | Where to Register |
| --- | --- |
| **Claude Code CLI** | Run the two `claude mcp add ...` commands printed by `setup_team.py` (add `-s project` to save `.mcp.json` locally) |
| **Claude Desktop** | macOS: `~/Library/Application Support/Claude/claude_desktop_config.json` · Windows: `%APPDATA%\Claude\claude_desktop_config.json` |
| **Antigravity** | `~/.gemini/config/mcp_config.json` (paste under `"mcpServers": { ... }`) |
| **Cursor** | `.cursor/mcp.json` (project) or `~/.cursor/mcp.json` (global) |
| **EDMORE v0.4.0** | **Control Panel → MCP servers → `+ Connect an MCP server`** |

**Restart your AI client** after editing config files so `dtmicroscope` and `temview` tools load.

### First Verification Prompt (Test Inside Claude / Antigravity)
> *"Use `dtmicroscope` to load `data/train/id945_cryo_1M_LiTFSI_damage_30nm_EELS_HL.dm4`, report its calibrated `gain_adu_per_e`, and acquire pixel `(16, 12)` over `energy_window=[275, 315]` at `dwell_fraction=0.1`. Then call `temview.footprint` for `mode="stem"`, `specimen="mof"`, `kV=200`, `holder="ln2"`, `fov_nm=100`, `plan={"scan": 32, "dwell_us": 20, "current_pA": 1}` and report `dose_over_critical`."*

---

## 4. Verification & Benchmark Run Modes

> **Important:** Always run `coupled_twin.py` and `test_server.py` using the **`mcp/dtmicroscope-mcp/.venv` Python** (macOS/Linux: `mcp/dtmicroscope-mcp/.venv/bin/python`; Windows: `mcp\dtmicroscope-mcp\.venv\Scripts\python.exe`), because it contains `fastmcp`, `rosettasciio`, and `dtmicroscope`.

| Use Case | Command (macOS/Linux) | Requirements |
| --- | --- | --- |
| **MCP Unit & Gain Smoke Test** | `mcp/dtmicroscope-mcp/.venv/bin/python mcp/dtmicroscope-mcp/test_server.py` | `.venv` + optional `id945` `.dm4` |
| **Full Coupled Dual-Twin Validation** | `mcp/dtmicroscope-mcp/.venv/bin/python src/coupled_twin.py` | `.venv` + 5 `.dm4` cubes + Node + `TEM-view` |
| **Analytical Offline Dual-Twin Fallback** | `mcp/dtmicroscope-mcp/.venv/bin/python src/coupled_twin.py --offline` | `.venv` + `.dm4` cubes (no Node/`TEM-view`) |
| **Active-EELS Benchmark (Real Cubes)** | `mcp/dtmicroscope-mcp/.venv/bin/python scripts/benchmark_active_eels.py --budgets 0.05 0.10 0.15 0.25` | `.venv` + `.dm4` cubes |
| **Quick Offline Synthetic Check (<30 s)** | `python scripts/benchmark_active_eels.py --synthetic --budgets 0.15` | Base Python (`requirements.txt`); zero downloads |
| **Live Browser TEM Column Demo** | Open <https://advanced-em.github.io/TEM-view/> → **Controls → Voice and agent → Connect agent** | `temview` MCP running on `ws://127.0.0.1:8790` |

---

## 5. Troubleshooting & Common Gotchas

- **Python version error during `uv sync`:** `dtmicroscope-mcp` pins `>=3.11,<3.13`. Run `uv python install 3.12` and re-run `uv sync` inside `mcp/dtmicroscope-mcp/`.
- **Windows `.venv` path:** Replace `.venv/bin/python` with `.venv\Scripts\python.exe` (`setup_team.py` auto-detects Windows paths when printing your JSON).
- **Port `8790` WebSocket conflict:** Only one active `temview` browser tab can connect to `ws://127.0.0.1:8790` per client instance. Close duplicate tabs or set a different `TEMVIEW_PORT` in your client env.
- **Antigravity + fresh `external/TEM-view` clone:** Upstream `TEM-view` uses Zod constructs (`anyOf`/`const`, `.positive()`) that Claude Code and Python `fastmcp` handle out-of-the-box, whereas older Antigravity JSON-schema validators may drop `simulate`/`footprint`/`exhibit_set` unless using the compatibility patch (noted in `mcp_servers/README.md`). Headless Python scripts (`src/coupled_twin.py`) and Claude Code work cleanly with unmodified upstream `TEM-view`.
- **Hugging Face `hf-xet` download timeouts:** Never use `huggingface-cli` / `hf-xet` here — `scripts/download_smoke_data.py` uses direct HTTPS `/resolve/` URLs and handles spaces/parentheses automatically.

---

## 6. Sharing Privately Now → Making Public for Hackathon Submission

1. **During sprint (Private team access):** Create a **Private** GitHub repository (`gh repo create PACE-SEI --private`), push this folder (`git init && git add . && git commit -m "Initial PACE-SEI dual-twin setup"`), and invite teammates under **GitHub → Settings → Collaborators → Add people**.
2. **Before deadline (Dec 17, 11:59 PM EST):** Per Mic Hackathon 3 open-source rules, switch the repo to **Public** under **Settings → General → Danger Zone → Change visibility**.
3. **Rollback to uncoupled baseline (if needed locally):** Original uncoupled twin snapshots live in `mcp_servers/originals/` (see `mcp_servers/originals/README_REVERT.md`).
