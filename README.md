# Idea 05A — `PACE-SEI`: Cryo-STEM Battery SEI Active-EELS Dual Digital Twin

> **New teammate or AI-agent setup?** See **[TEAM_SETUP.md](TEAM_SETUP.md)** and **[CLAUDE.md](CLAUDE.md)** (1-command setup via `python scripts/setup_team.py --clone-temview`, including all 5 cryo-SEI sessions and ready-to-paste Claude / Antigravity / Cursor MCP configs).

> **Core Concept:** Solve one of materials science's biggest experimental bottlenecks — electron-beam radiolysis of Li/Na battery Solid Electrolyte Interphases (SEI) and Solid Polymer Electrolytes (SPE) — using a **license-clean dual digital twin** pairing **`DTMicroscope` + `STEM-Bank-26`** (gain-calibrated empirical active-EELS over real cryo-STEM cubes) with **unmodified upstream `TEM-view`** (cryo-$\text{LN}_2$ radiolysis & forward physics twin) via [`src/sei_physics.py`](src/sei_physics.py) and [`src/coupled_twin.py`](src/coupled_twin.py).

**Target 2026 Awards:** **Quantum Design ($7,000)**, **Covalent ($5,000)**, **NTT DATA ($5,000)**, **Anthropic (Best Agent-Driven Instrument Project)**, **Valency MCP ($1,500)**, **JEOL ($1,000)**, **Zurich Instruments ($1,000)**, **Theia Scientific ($1,000)**, **DECTRIS ($1,000)**

---

## 1. Verified `STEM-Bank-26` Dataset Scope (`CC BY 4.0`)

- **Full Cryo-Battery Subset:** **64 sessions** (`2021–2024`, 52 in `2023–2024`), **972** standalone STEM images, **499** SI events (**62** EDS / **472** EELS / **35** coupled).
- **5-Session Cryo-SEI Cohort (Supported by `scripts/download_smoke_data.py --all-sessions`, ~53.4 MB total):**
  1. `ID 936`: `id936_cryo_FIB_1M_LiTFSI_CKedge_EELS_HL.dm4` (`4.16 MB`, `25 × 18 × 2048`, `274.0–376.4 eV` at `0.05 eV/ch`)
  2. `ID 945`: `id945_cryo_1M_LiTFSI_damage_30nm_EELS_HL.dm4` (`6.78 MB`, `24 × 32 × 2048`, `234.0–745.75 eV` at `0.25 eV/ch`)
  3. `ID 964`: `id964_cryo_1M_LiTFSI_add_electrolyte_CKedge_EELS_HL.dm4` (`17.18 MB`, `46 × 44 × 2048`, `234.0–745.75 eV` at `0.25 eV/ch`)
  4. `ID 1385`: `id1385_cryo_4M_LiFSI_CKedge_EELS_HL.dm4` (`13.75 MB`, `40 × 40 × 2048`, `234.0–745.75 eV` at `0.25 eV/ch`)
  5. `ID 1422`: `id1422_cryo_Bisalt_SEI_CKedge_EELS_HL.dm4` (`11.49 MB`, `29 × 48 × 2048`, `234.0–745.75 eV` at `0.25 eV/ch`)
- **Bundled Catalog & Operator Trajectories:** `data/material_catalog.csv` and `data/cryo_sei_5session_trajectories.csv` (`15` trajectories, `103` transitions across the 5 sessions).

---

## 2. Teammate & Agent Quickstart

### Option A — Full Dual-Twin Setup (Recommended for Teammates & Claude Code)
```sh
# 1. Sync mcp/dtmicroscope-mcp, download all 5 cryo-SEI .dm4 sessions, and clone unmodified TEM-view
python scripts/setup_team.py --clone-temview

# 2. Verify coupled dual-twin validation over live stdio MCP (or pass --offline without Node)
mcp/dtmicroscope-mcp/.venv/bin/python src/coupled_twin.py
```
See **[TEAM_SETUP.md](TEAM_SETUP.md)** and **[CLAUDE.md](CLAUDE.md)** for Claude Code / Claude Desktop / Antigravity / Cursor MCP setup commands.

### Option B — Standalone Active-EELS Benchmark (Quick Offline Smoke Check)
```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Offline synthetic check (zero downloads needed, <30 s)
python scripts/benchmark_active_eels.py --synthetic --budgets 0.15

# 2. Download 2 smoke cubes (~20.5 MB) and run multi-budget benchmark
python scripts/download_smoke_data.py
python scripts/benchmark_active_eels.py --budgets 0.05 0.10 0.15 0.25

# 3. Live MCP parity check through mcp/dtmicroscope-mcp/server.py
python scripts/benchmark_active_eels.py --via-mcp --budgets 0.15 --strategies coarse_plus_gradient
```

---

## 3. Verified Coupled Dual-Twin & Benchmark Results

- **Coupled Dual-Twin Validation (`src/coupled_twin.py`, Dec 16, 2026):**
  - Pre-edge `Var/Mean` gain calibration: `ID 945` `g = 1.995 ADU/e⁻`, `ID 1385` `g = 2.315 ADU/e⁻`, synthetic core–shell SEI `g = 2.024 ADU/e⁻` (`1.2%` vs. planted `2.000`).
  - Native `0.25 eV/ch` edge windowing eliminates `128-bin` downsampling bias (`ID 1385` `C_K` `+8.50 eV` peak shift; `F_K` jump ratio `12.906 → 0.267`) and preserves `ID 945` `O_K` centroid within `0.44 eV` down to `0.1×` dwell.
  - Unmodified `TEM-view` (`200 kV`, `LN2`, `T = 96.3 K`) ingests the 920-atom Peled-mosaic [`assets/sei_mosaic.xyz`](assets/sei_mosaic.xyz) (`224×224` STEM + `2048`-ch EELS) while [`src/sei_physics.py`](src/sei_physics.py) supplies phase-resolved $D_{c,p}$ (`organic = 28.2`, `Li2CO3 = 82.3`, `Li2O = 423.2`, `LiF = 940.5 e⁻/Å²`) and separates scan-averaged fluence ($D_{\mathrm{avg}}$) from local $2\text{ \AA}$ probe fluence ($D_{\mathrm{local}}$).
- **Active-EELS Baseline (`benchmark_summary.csv`, Dec 7, 2026 — 24 runs, standalone & `--via-mcp` parity):**
  - `ID 1385` (`10%`, `10.00×` dose reduction): `coarse_plus_gradient` reaches `NRMSE = 0.0591`, Pearson `r = 0.9697` (`C_K r=0.967`, `O_K r=0.969`, `F_K r=0.964`); at `25%` (`4.00×`), `NRMSE = 0.0400`, `r = 0.9862`.
  - `ID 945` (`15%`, `6.68×` dose reduction): `uniform_grid` reaches `NRMSE = 0.0471`, `r = 0.9630`.
