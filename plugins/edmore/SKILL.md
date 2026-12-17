---
name: sem-external-scan-patterns
description: Run spiral or Lissajous beam scans on the GeminiSEM twin through its emulated NI-card external scan input, reconstruct the image, and compare it with a raster of the same sample budget. Use when asked for non-raster scanning, sparse or fast scan paths, or external scan control on the SEM twin.
---

# SEM external scan patterns (spiral, Lissajous)

## How external scan works on the twin
- `DP_EXT_SCAN_CONTROL` = On and `DP_EXT_SCAN_SELECT` = "Ext 1" hand the scan to the (emulated) NI card.
  Setting these alone changes nothing: with no waveform the image is unchanged. The scan comes from voltages.
- The card is driven through the EM API method `TwinDaqScan(volts, rate, inputs)`: `volts` is a (2, N) array
  [y; x], `rate` in samples/s (max 1 MS/s summed over inputs), the result is the detector video in volts
  (`ai0` = InLens, `ai1` = SE2). It is NOT an MCP tool, so the `sem_twin` MCP tools cannot run it. Use the
  workbench plugin or the Python scripts in this folder.
- Beam position is addressed in pixels of the 1024 x 768 frame (centre row 384, col 512); the field is set by
  magnification (field width = 114 mm / mag). Scan input limit is +-8 V; the calibration is in `scanpatterns.px_to_volt`.
  A scan radius up to 384 px fits.

## Procedure
1. `microscope_status`; put a feature-rich specimen in view (`go_to_stub tin_balls`, mag 10-50 kx, `auto_function focus`).
2. Run one of:
   - Workbench (http://127.0.0.1:8320): Scan > "Spiral scan (external)" or "Lissajous scan (external)"
     (after `deploy_to_twin.ps1` has installed the plugin).
   - Script: `<twin venv python> -I run_scan_demo.py` (all patterns, montage + results.json in `results/`).
3. Both restore internal scan (`DP_EXT_SCAN_CONTROL` Off, live) even on error. Check with `smartsem_get DP_EXT_SCAN_CONTROL DP_FROZEN`.

## Choosing parameters
- Spiral: pitch = radius / turns. Match a raster of G x G pixels with `turns = G/2` and `n_samples = G*G`.
  `clv` (constant speed) samples evenly; `cav` oversamples the centre. A spiral covers a disc: the square's
  corners are not scanned (score PSNR inside the disc).
- Lissajous: `fx`, `fy` coprime. Higher frequencies fill the square more evenly but space samples further apart
  along the path (`max step px`); for 65 536 samples, 89:97 to 173:179 all scored about 21-22 dB; 47:53 was clearly worse (19 dB, 41 % cells hit).
- A real scanner is slew limited; the twin does not model that. Keep `max step px` per sample small and say so in results.
- Reconstruction: `linear` (Delaunay) or `bin` (cell mean + nearest fill). Report PSNR against an averaged raster.

## First results (65 536 samples, 500 kS/s, 20 kx, default specimen; untuned)
raster 1 frame 30.5 dB | spiral clv 20.0 dB (96 % cells hit) | lissajous 127:131 21.7 dB (51 % hit).
Sparse paths lose to a full raster at equal sample count with this plain interpolation; the interesting work is in
better reconstruction and in fewer-sample budgets.

## Raw data
Every scan run by `run_scan_demo.py` (-> `results/data/`) or the workbench plugin (-> `~/sem_twin_data/`) is saved as
`<name>.npz` + `.csv`: row/col (frame px), u_um/v_um (specimen), volts, t_s, grey, the averaged `reference` raster and a
JSON `meta`. Load with `scanpatterns.load_scan(path)`; test a reconstruction offline against `reference`.

## Adaptive sparse scanning (`adaptive_scan.py`)
Seed -> reconstruct -> choose next cells -> measure -> repeat, on a G x G cell grid. Strategy = two functions in
`strategies.py` (`reconstruct`, `choose_next`); copy `my_gp_template.py` and pass `--strategy my_gp_template.py`.
Rigs: `--rig replay --data <scan.npz>` (no twin, fast) and `--rig twin`. Dose proxies reported (the twin has NO damage
model). Baselines at 15 % samples (spiral_clv.npz replay): random 16.4, maximin 17.4, edge 17.6 dB.

### Twin quirks found (rig works around them)
- Scattered points in one `TwinDaqScan` call are rendered with a pixel size set by the number of positions in the call
  (~sqrt(area/positions)/1.4), so sparse batches come back blurred. Only dense scans (full raster, 65k spirals) are exact.
- A lone point crashes the renderer; smallest exact call is a 2x2 mini-raster one frame pixel apart (rig uses sample 0).
- Off-centre windows land at the wrong place: the external-scan path ignores the scan calibration's `offset_deg`
  (170.716 here) that the full-frame renderer applies. The rig rotates the window centre to compensate (read from
  `instruments/*_calibration.yaml`). Residual: rmse ~27 grey vs ~8 noise, correlation 0.89 at 1 cell = 1 frame pixel.
- Use `--grid 256 --radius 128` (1 cell = 1 frame px); coarser cells make the reference an area average, so PSNR is pessimistic.

## Files
`scanpatterns.py` (maths, reconstruction, export, twin helpers) | `run_scan_demo.py` | `adaptive_scan.py` |
`strategies.py`, `my_gp_template.py` | `plugins/95_external_scans.py` | `test_offline.py`, `test_plugin.py` |
`deploy_to_twin.ps1`
