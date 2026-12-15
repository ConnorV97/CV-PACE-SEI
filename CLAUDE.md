# CLAUDE.md — PACE-SEI Agent & Teammate Instructions

This repository implements the **PACE-SEI** coupled dual-twin cryo-STEM-EELS benchmark for Microscopy Hackathon 3 (`DTMicroscope` empirical replay + unmodified upstream `TEM-view` forward physics + multi-phase Peled-mosaic SEI calibration).

---

## 1. Automated Setup Protocol (When a User Asks to "Set Up This Repo & Download Data")

If the user asks you to set up the repo, install dependencies, download datasets, or configure MCP servers, execute these steps in order:

1. **Check prerequisites:** Verify `python3` (or `python`), `uv`, `git`, and (optionally) `node` + `npm` are available.
   - Note: `mcp/dtmicroscope-mcp/pyproject.toml` requires Python `>=3.11,<3.13` (handled automatically by `uv sync`).
2. **Run the bootstrap script** from the repo root:
   ```sh
   # Full setup: syncs mcp/dtmicroscope-mcp via uv, downloads all 5 cryo-SEI .dm4 sessions (~53 MB),
   # clones unmodified upstream TEM-view into external/TEM-view, and installs its npm dependencies.
   python3 scripts/setup_team.py --clone-temview
   ```
   *(If `git` or `node` is unavailable, omit `--clone-temview`; `src/coupled_twin.py --offline` and `scripts/benchmark_active_eels.py` still work cleanly.)*
3. **Register local `stdio` MCP servers** using the exact commands printed at the end of `setup_team.py`:
   - For **Claude Code**, run the two printed `claude mcp add dtmicroscope ...` and `claude mcp add temview ...` commands (or write `.mcp.json` / user config with `--scope project` if requested).
   - For **Claude Desktop / Antigravity / Cursor**, show the user the printed JSON block and tell them where to paste it (see `TEAM_SETUP.md`), then remind them to restart their client session.
4. **Verify installation:**
   ```sh
   # POSIX: mcp/dtmicroscope-mcp/.venv/bin/python   |   Windows: mcp\dtmicroscope-mcp\.venv\Scripts\python.exe
   mcp/dtmicroscope-mcp/.venv/bin/python mcp/dtmicroscope-mcp/test_server.py
   mcp/dtmicroscope-mcp/.venv/bin/python src/coupled_twin.py
   ```
   Confirm `data/train/` contains `id936`, `id945`, `id964` and `data/held_out/` contains `id1385`, `id1422` (alongside `data/material_catalog.csv` and `data/cryo_sei_5session_trajectories.csv`), and report `results/coupled_twin_validation.json` metrics.

---

## 2. Repository Map

- `mcp/dtmicroscope-mcp/server.py` — MIT-licensed FastMCP `stdio` server with pre-edge `Var/Mean` gain calibration, binomial/Poisson `dwell_fraction` thinning, and native `0.25 eV/ch` `energy_window` readouts.
- `src/sei_physics.py` — Multi-phase Peled-mosaic SEI critical doses (`organic`, `Li2CO3`, `Li2O`, `LiF`), scan-averaged vs. local probe fluence calculator, K-edge ELNES scorer, synthetic SEI cube generator, and `assets/sei_mosaic.xyz` generator.
- `src/coupled_twin.py` — Programmatic dual-twin orchestrator calling `dtmicroscope-mcp` and unmodified `temview-mcp` (`--offline` fallback supported).
- `scripts/download_smoke_data.py` — Direct HTTPS downloader for `STEM-Bank-26` (2-cube smoke default; `--all-sessions` for all 5 cryo-SEI sessions).
- `scripts/benchmark_active_eels.py` — Active-EELS reconstruction benchmark (`--synthetic`, real `.dm4`, `--via-mcp`).
- `scripts/setup_team.py` — Cross-platform teammate setup & MCP config emitter.

---

## 3. Non-Negotiable License & Physics Invariants

1. **Do NOT modify or commit `external/TEM-view`:** `TEM-view`'s current `LICENSE` is *All Rights Reserved*. Treat it strictly as an unmodified upstream dependency; never redistribute its source files in this repository.
2. **Do NOT commit large binaries or virtualenvs:** Keep `data/*.dm4`, `results/`, `external/`, and `.venv/` gitignored.
3. **Always separate static replay from forward physics:** `dtmicroscope` replays pre-acquired static `.dm4` cubes (pixels do not mutate under simulated dose); `temview` + `sei_physics.py` compute relativistic Bethe/cryo radiolysis physics.
4. **Always enforce ELNES & dose calibration rules:**
   - Never measure ELNES peak shifts from 128-bin downsampled spectra (`4.0 eV/ch`); always pass `energy_window=[e_min, e_max]` or `full_resolution=True`.
   - Always calibrate effective detector gain (`ADU/e⁻`) before Poisson/binomial `dwell_fraction` thinning.
   - Always report **both** scan-averaged fluence ($D_{\mathrm{avg}}$) and per-pixel local probe fluence ($D_{\mathrm{local}}$) — spatial sparsity never reduces single-pixel dwell fluence.
   - `TEM-view`'s `mof` specimen is strictly a conservative worst-case organic-SEI bound ($D_c \approx 28.2\text{ e}^-/\text{\AA}^2$ at `200 kV`, `LN2`), not a chemical proxy.
5. **Enforce Strict Session-Level Train vs. Held-Out Split (No Data Leakage):**
   - **Training / Prior Tuning (`LiTFSI`):** Tune active-EELS acquisition priors and hyperparameters **only** on `ID 936`, `ID 945`, and `ID 964`.
   - **Held-Out Analysis / Zero-Shot Test:** Evaluate unseen-electrolyte generalization strictly on `ID 1385` (`4M LiFSI`) and `ID 1422` (`Bisalt SEI`) — never tune policy parameters on these two sessions.
   - **Gap 4 Equal-Dose (10%) Thinning Tournament:** Run spatial-sparsity vs. low-dwell vs. hybrid comparisons on `ID 945` and the dynamic-damage synthetic core–shell SEI cube (`src/sei_physics.py`).
