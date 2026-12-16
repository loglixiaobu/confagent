# Synthetic accuracy benchmark

This benchmark is intentionally reproducible and deterministic. It is **not** a substitute for ground-truth validation on published paper figures: the plots are generated from known functions, so the expected values are exact. Use the numbers to judge extraction error on in-scope plots, not to claim accuracy on arbitrary real papers.

- Cases: **24**
- Median MAE: **0.0318%** of the y-axis range
- Mean MAE: **0.0337%**
- Worst MAE: **0.1087%**
- Failure rate (MAE > 2% or zero points): **0%**

| # | Case | Format | Requested mode | Resolved | Points | MAE % of y-range | Max % | High-confidence share |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | linear rising line | png | auto | line | 641 | 0.0451 | 0.0777 | 1 |
| 2 | linear falling line | png | auto | line | 641 | 0.0435 | 0.0723 | 1 |
| 3 | quadratic curve | png | auto | line | 641 | 0.025 | 0.1544 | 1 |
| 4 | sine wave | png | auto | line | 641 | 0.0233 | 0.2273 | 1 |
| 5 | damped oscillation | png | auto | line | 641 | 0.024 | 0.079 | 1 |
| 6 | step function | png | auto | line | 641 | 0.1087 | 17.4669 | 0.991 |
| 7 | steep line | png | auto | line | 641 | 0.0449 | 0.0796 | 1 |
| 8 | log y axis | png | auto | line | 341 | 0.0345 | 0.3577 | 0.997 |
| 9 | log-log power law | png | auto | line | 641 | 0.0286 | 0.0849 | 1 |
| 10 | jpeg q92 line | jpeg | auto | line | 641 | 0.046 | 0.0972 | 1 |
| 11 | jpeg q85 line | jpeg | auto | line | 641 | 0.0428 | 0.1068 | 1 |
| 12 | jpeg q92 markers | jpeg | markers | markers | 11 | 0.0118 | 0.0606 | 0.909 |
| 13 | markers linear | png | markers | markers | 11 | 0.0356 | 0.0625 | 0.818 |
| 14 | markers small radius | png | markers | markers | 11 | 0.0037 | 0.0207 | 0 |
| 15 | markers large radius | png | markers | markers | 11 | 0.0316 | 0.1178 | 1 |
| 16 | markers log y | png | markers | markers | 11 | 0.0274 | 0.0611 | 0.909 |
| 17 | markers dense 21 | png | markers | markers | 21 | 0.0319 | 0.1875 | 0.905 |
| 18 | markers sparse 7 | png | markers | markers | 7 | 0.0269 | 0.0703 | 0.714 |
| 19 | legend outside ROI | png | auto | line | 641 | 0.0376 | 0.0662 | 1 |
| 20 | two series red on blue | png | auto | line | 641 | 0.0409 | 0.0749 | 1 |
| 21 | three series red on blue/green | png | auto | line | 641 | 0.0248 | 0.1806 | 1 |
| 22 | two marker series | png | markers | markers | 11 | 0.0338 | 0.0787 | 0.818 |
| 23 | nonlinear saturation | png | auto | line | 641 | 0.0199 | 0.0814 | 1 |
| 24 | linear with flat tail | png | auto | line | 641 | 0.0164 | 0.0751 | 1 |

## Scope and known limits

- Single-panel 2-D Cartesian plots; linear or log10 axes; one solid-color series per extraction.
- PNG and JPEG inputs. JPEG compression shifts edge colors, so the benchmark uses a wider tolerance for JPEG cases.
- Anti-aliased lines are summarized by the weighted centroid of matching pixels in each image column; marker mode uses connected-component centroids.
- Overlapping series, gradients, error bars, multi-panel figures, polar/ternary plots, and heatmaps are out of scope. Manual correction in the workbench is required when the overlay shows a mismatch.
- Real-paper validation with independently digitized ground truth has not been completed. Treat this as a v0.1 benchmark and verify the overlay before using extracted numbers.

Run `npm run benchmark` to regenerate this file and `docs/benchmark-results.json`.
