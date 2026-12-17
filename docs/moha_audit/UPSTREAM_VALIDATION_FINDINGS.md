# PACE-SEI: upstream reproduction and noise robustness

Upstream snapshot: `3e033845436d9be6dbbbc766b70cd8846edef786`. Exploratory static-data-derived dynamic damage simulation, not hardware validation.

## Reproduction (50 seeds, 10% nominal exposure, zero added read noise)

From 200 rounded terminal-log acquisition errors: raster 4.87865%, variable dwell 4.48363%. Per specimen: ID1385 5.55968% vs 4.72248%; ID1422 4.19762% vs 4.24478%. Scores against the upstream rank-3 PCA reference. Full reproduction CSVs should accompany the handover.

## Noise pilot

360 acquisitions, 720 paired postprocessing evaluations (2 specimens × 4 exposure budgets × 3 added noise levels × 3 schemes × 5 seeds × 2 treatments). All acquisition budgets met the recorded tolerance. No duplicate keys or missing values in trials.

| Exposure | Added noise (e RMS) | Raster | Variable dwell | Dose-capped Poisson |
|---:|---:|---:|---:|---:|
| 1% | 0 | 15.963% | 14.796% | 25.992% |
| 1% | 3 | 44.543% | 65.524% | 26.491% |
| 1% | 6 | 81.596% | 127.146% | 27.878% |
| 2% | 0 | 11.210% | 10.334% | 21.220% |
| 2% | 3 | 24.601% | 37.301% | 21.545% |
| 2% | 6 | 43.704% | 70.360% | 22.489% |
| 5% | 0 | 6.974% | 6.393% | 15.141% |
| 5% | 3 | 11.421% | 16.130% | 15.331% |
| 5% | 6 | 19.353% | 29.303% | 15.916% |
| 10% | 0 | 4.875% | 4.480% | 12.038% |
| 10% | 3 | 6.610% | 8.894% | 12.170% |
| 10% | 6 | 10.427% | 15.798% | 12.572% |

Signed inputs through PCA8, nonnegative outputs. Errors relative to denoised reference, not absolute chemical accuracy. At 10%, zero added noise, signed mean recorded-reference errors are 16.323% raster and 16.204% variable dwell.

## Deposited dose audit (0.5 Dc = 14.0493 e/Å²)

| Exposure | Scheme | Passed / tested | Maximum deposited (e/Å²) |
|---:|---|---:|---:|
| 1% | low_dwell_raster | 30/30 | 0.61133 |
| 1% | poisson_dose_capped | 30/30 | 13.92041 |
| 1% | variable_dwell_event | 30/30 | 1.71711 |
| 2% | low_dwell_raster | 30/30 | 1.22265 |
| 2% | poisson_dose_capped | 0/30 | 14.14930 |
| 2% | variable_dwell_event | 30/30 | 4.29376 |
| 5% | low_dwell_raster | 30/30 | 3.05664 |
| 5% | poisson_dose_capped | 0/30 | 14.90589 |
| 5% | variable_dwell_event | 30/30 | 10.17638 |
| 10% | low_dwell_raster | 30/30 | 6.11327 |
| 10% | poisson_dose_capped | 0/30 | 17.99322 |
| 10% | variable_dwell_event | 21/30 | 21.93543 |

All 360 acquisitions remained below Dc=28.0986 e/Å² in the deposited-dose model; the stricter cap was not enforced during acquisition. The deposited map excludes transient enhancement. Do not claim physical safety.

## Interpretation

- At 1% and 3 e added noise, signed-input PCA8 errors are 44.543% raster, 65.524% variable dwell, 26.491% Poisson; all ten acquisitions per scheme satisfy the deposited-dose cap in this condition. Mean carbon-map correlation is 0.313, 0.125, 0.693 respectively.
- Variable dwell wins all four zero-added-noise budgets among the three tested schemes, but not any of the eight nonzero-noise conditions.
- The original clipping treatment yielded 141.536% raster error at 1%, 3 e added noise; retaining signed values until PCA output reduces this to 44.543%.
- Proposed next action: enforce spillover-inclusive cumulative dose constraints in coordination with the team; validate with the same noise protocol and per-specimen metrics. Do not tune on these previously examined specimens and call it blind validation.

## Limitations

Noise is hypothetical, with reference-derived gain and rank-3 reference. No detector calibration or new hardware acquisitions. Five-seed pilot only; comparisons are exploratory. The reference differs from the recorded cubes by 15.968% (ID1385) and 15.206% (ID1422) in relative L2. The two reconstruction arms share acquisitions. Reproduction aggregates are derived from rounded console outputs, not full-precision reproduction CSVs.
