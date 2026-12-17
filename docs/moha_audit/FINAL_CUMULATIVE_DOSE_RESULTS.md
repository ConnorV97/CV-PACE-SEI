# PACE-SEI final cumulative-dose validation

Base upstream commit: `3e033845436d9be6dbbbc766b70cd8846edef786`. This is an additive research extension, not a hardware safety controller.

## Results
240 simulated acquisitions and 480 paired postprocessing evaluations, 2 specimens × 4 budgets × 3 noise levels × 5 seeds × 2 policies. No missing values or duplicate evaluation keys. Maximum absolute budget error 1.39e-17. All 240 acquisitions passed the conservative modeled bound. Cap 14.0493 e-/Å², highest upper bounds 14.024873 for Poisson and 8.226548 for raster. Seven source hashes match the supplied upstream archive and packaged scripts.

Signed-input PCA8 errors below are relative to the rank-3 reference, not the noisy recorded cube. Equal-weight means over 10 acquisitions per condition.

| Exposure | Added noise (e RMS) | Raster error (%) | Poisson error (%) |
|---:|---:|---:|---:|
| 1% | 0 | 15.963 | 25.992 |
| 1% | 3 | 44.543 | 26.491 |
| 1% | 6 | 81.596 | 27.878 |
| 2% | 0 | 11.210 | 21.074 |
| 2% | 3 | 24.601 | 21.404 |
| 2% | 6 | 43.704 | 22.367 |
| 5% | 0 | 6.974 | 14.358 |
| 5% | 3 | 11.421 | 14.615 |
| 5% | 6 | 19.353 | 15.394 |
| 10% | 0 | 4.875 | 9.367 |
| 10% | 3 | 6.610 | 9.774 |
| 10% | 6 | 10.427 | 10.915 |

At 1% exposure and 3 e added noise, Poisson improves mean carbon-map correlation from 0.313 to 0.693, oxygen from 0.389 to 0.522, fluorine from 0.170 to 0.383. At 1% and 6 e, relative cube-error reduction is 65.83%. Raster remains better in every zero-added-noise condition. At 5% and 3 e, raster has lower cube error while Poisson has higher mean C/O/F correlation.

## Limitations
Only two previously examined specimens; five seeds, not five independent samples. Simulated Poisson plus hypothetical Gaussian read noise; gain and rank-3 reference derived from recorded data. Dose assumptions not calibrated. Upper bound is model-specific, ignores recovery conservatively and does not represent off-grid exposure or actual instrument safety. The implementation monkey-patches upstream functions temporarily in a single process and is not ready for concurrent acquisition. Point-count expansion is heuristic. No scout or multipass integration or live hardware testing. Reproduction evidence for the separate 50-seed run consists of rounded console errors, not full precision reproduction CSVs. Prior and final runs overlap; do not sum them as independent experiments.

## Integration
Add only the packaged scripts and docs to a branch based on the pinned upstream commit. Review the complete diff and run the existing self-test. Do not replace upstream source. If main has advanced, review compatibility before merging.
