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

## Earlier studies (kept for the record)

`run_compare.py` + `plot_diagnostics.py`, `compare_steering.py` (five methods), `low_budget.py` +
`plot_low_budget.py`, `damage_sweep.py` + `plot_damage.py`, `plot_focus.py`, `show_recon.py`, `show_carbon.py`.
