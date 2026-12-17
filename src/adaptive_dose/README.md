# Dose-capped adaptive scanning

Run a file from the repository root (`python src/adaptive_dose/<file>.py [cube]`). Library and method files draw
what they produce into `results/module_plots/`. All outputs are under `results/`, which git ignores.

| File | Role |
|---|---|
| `replay.py`, `damage_replay.py` | dose-capped acquisition: replay of a recording, or the damage twin |
| `raster_lowdwell.py`, `scout_refine.py`, `multipass.py`, `event_dwell.py`, `gp_ucb.py` | one scanning method each |
| `steer.py`, `edge_signal.py`, `gp.py` | what the adaptive methods look at |
| `pca8.py` (carbon window), `pca8_full.py` (whole spectrum) | PCA8 denoising |
| `evaluate.py` | reconstruction and spectrum error |
| `demo.py` | shared plotting helpers |

## Current results (raster, scout, multi-pass)

1. `focus_sweep.py` runs the sweep and scores carbon map and spectra.
2. `final_stats.py` gives 20-run differences from raster with 95 % intervals.
3. `plot_dose_curves.py` plots average error against dose, 1 % to 10 %.
4. `show_final.py`, `show_spectra.py` draw reconstructions and single-pixel spectra.

## Sparse scan + fill, and Trust the Fill (Miro challenge 1.27)

| File | Role |
|---|---|
| `sparse_fill.py` | sparse scan (pixels at the cap) with GP fill of the unvisited pixels, against raster |
| `fill_vs_tps.py` | our GP fill against the team's thin-plate-spline fill on identical sparse scans |
| `compare_tables.py` | tables and figures: raster, scout, multi-pass, sparse + GP fill (reads the 20-run sweeps) |
| `trust_the_fill.py` | GP inpainting with per-pixel uncertainty on the 19 masked STEM images (`matern`, `empirical`, `auto` kernels); expects `stem_masked/` (`stem.npz` + `stem_manifest.json`), pass its folder as the second argument |

`compare_tables.py` needs `results/repeats20_*` and `results/repeats20mid_*` (20-run `focus_sweep.py` outputs) and
`results/sparse_fill/results.json` (from `sparse_fill.py cubes=... doses=... seeds=10 arms=random,ucb`).
`trust_the_fill.py` needs scikit-image (in `requirements.txt`). The `.dm4` cubes go in `data/train` and
`data/held_out` (`scripts/download_smoke_data.py`).

## Earlier studies (kept for the record)

`run_compare.py` + `plot_diagnostics.py`, `compare_steering.py` (five methods), `low_budget.py` +
`plot_low_budget.py`, `damage_sweep.py` + `plot_damage.py`, `plot_focus.py`, `show_recon.py`, `show_carbon.py`.
