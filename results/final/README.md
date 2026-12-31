# Final five-fold results

These files summarize the locked within-region experiment completed on 29 December 2026. They were copied from the `table_b.zip` output archive. The main evaluation excludes forest newly disturbed at the forecast boundary. It is a five-fold spatial evaluation with one fit per model per fold; standard deviations are across folds and should not be interpreted as repeated-seed uncertainty.

| File | Contents |
|---|---|
| `table_a.csv` | Aggregate metrics for the main evaluation subset |
| `table_b.csv` | PR-AUC and clearing prevalence by forest-history group |
| `table_c.csv` | PR-AUC with all forest and with newly disturbed forest excluded |
| `differences.csv` | Planned PR-AUC contrasts, block-bootstrap intervals, and fold wins |
| `test_by_fold.csv` | Main test metrics for each model and spatial fold |
| `validation_by_fold.csv` | Validation metrics by model and fold |
| `folds.csv` | Fold-level training and validation sample counts and clearing prevalence |
| `threshold_sensitivity.csv` | Recovery/severity associations at disturbance thresholds 0.10, 0.15, and 0.20 |
| `inflation_by_fold.csv` | Per-fold comparison with and without newly disturbed forest |
| `image_quality.csv` | Annual missing-pixel and stable-forest NBR diagnostics |
| `settings.json` | Recorded training settings and runtime metadata |

The CSV values are reported as exported; raster inputs are not included. The matching checkpoint weights, full run outputs, and figures are archived in [`results/artifacts/radmemnet_full/`](../artifacts/radmemnet_full/). External geographic validation is not represented here because the external raster upload was incomplete.
