# Risk-capture results

These files record the inference-only Kaggle run that added top-area risk-capture metrics to the locked five-fold test evaluation. It reused the existing checkpoints and did not train models.

## Main result

Mean clearing captured in the highest-risk area across five spatial test folds:

| Model | Top 5% of forest area | Top 10% of forest area |
|---|---:|---:|
| XGBoost | 19.7% | 33.1% |
| ConvLSTM | 17.2% | 29.1% |
| ConvLSTM + recovery inputs | 16.8% | 28.8% |
| RAD-MemNet without recovery gate | 17.2% | 29.5% |
| RAD-MemNet | 16.3% | 28.4% |

The risk-capture analysis does not show RAD-MemNet outperforming XGBoost on these measures. It is useful as an operational ranking result and should be discussed as a limitation of the proposed memory mechanism in this experiment.

## Files

- `table_a.csv`: mean and standard deviation of test metrics, including top-5% and top-10% capture.
- `test_by_fold.csv`: corresponding metrics for each spatial test fold.
- `kaggle-run.log`: run log and completion status.
- Notebook: [`../../notebooks/kaggle_risk_capture/radmemnet-risk-capture.ipynb`](../../notebooks/kaggle_risk_capture/radmemnet-risk-capture.ipynb).

The large raw satellite rasters remain in the Kaggle dataset. Existing trained weights are archived under [`../artifacts/radmemnet_full/`](../artifacts/radmemnet_full/).
