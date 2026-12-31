# RAD-MemNet

**Recovery-Aware Disturbance Memory Network** for next-year forest clearing forecasting in Rondônia, Brazil.

> The five-fold within-region evaluation is complete. RAD-MemNet did not outperform the XGBoost baseline or the ConvLSTM with recovery inputs. A separate geographic validation was attempted, but the external raster upload was incomplete; no geographic-transfer results are included.

## Research question

Can a recovery-aware disturbance memory improve next-year forest-clearing forecasts beyond ordinary spatiotemporal inputs and recovery features supplied as input channels?

RAD-MemNet combines a ConvLSTM with a memory that writes disturbance information and uses observed spectral recovery to regulate forgetting. This study evaluates that hypothesis; it does not assume the proposed model will win.

![RAD-MemNet architecture](docs/architecture.png)

## Data and task

- Landsat Collection 2 surface reflectance and NBR time series, 1990–2022.
- MapBiomas Collection 11 land-cover and deforestation/secondary-vegetation products.
- Predict pixel-level clearing in year *t+1* from observations available through year *t*.
- Five spatial folds over a roughly 100 × 100 km study area in Rondônia. Main scores exclude pixels newly disturbed in the forecast year, since clearing may already have begun.

The multi-gigabyte raster data are not stored in this repository. The raw raster dataset remains available through the Kaggle dataset referenced in the notebooks. GitHub stores the code, compact result tables, model checkpoints, and figures so the experiment artifacts can be recovered if a local laptop copy is lost.

## Models

| ID | Model | Role |
|---|---|---|
| M1 | Distance to cleared land | Simple baseline |
| M2 | XGBoost | Machine-learning baseline |
| M3 | ConvLSTM | Deep-learning baseline |
| M4 | ConvLSTM + recovery features as input channels | Main information control |
| M5 | RAD-MemNet without recovery-conditioned forgetting | Memory ablation |
| M6 | RAD-MemNet | Proposed model |

## Within-region results

Mean ± standard deviation across the five spatial folds. PR-AUC is the primary metric. The table uses the main evaluation subset, which excludes newly disturbed forecast-year pixels.

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Clearing in riskiest 5% |
|---|---:|---:|---:|---:|---:|---:|
| M1 Distance | 0.051 ± 0.010 | 0.709 ± 0.053 | 0.056 ± 0.013 | 0.496 ± 0.075 | 0.099 ± 0.018 | 0.128 ± 0.023 |
| M2 XGBoost | **0.071 ± 0.014** | **0.744 ± 0.052** | **0.100 ± 0.026** | 0.177 ± 0.045 | **0.122 ± 0.008** | **0.197 ± 0.038** |
| M3 ConvLSTM | 0.061 ± 0.018 | 0.717 ± 0.049 | 0.089 ± 0.030 | 0.160 ± 0.048 | 0.108 ± 0.018 | 0.172 ± 0.032 |
| M4 ConvLSTM + recovery inputs | 0.061 ± 0.021 | 0.720 ± 0.043 | 0.088 ± 0.037 | 0.162 ± 0.050 | 0.103 ± 0.016 | 0.168 ± 0.020 |
| M5 RAD-MemNet without recovery gate | 0.060 ± 0.016 | 0.720 ± 0.055 | 0.085 ± 0.025 | 0.152 ± 0.033 | 0.106 ± 0.017 | 0.172 ± 0.034 |
| M6 RAD-MemNet | 0.059 ± 0.017 | 0.713 ± 0.051 | 0.081 ± 0.023 | 0.146 ± 0.040 | 0.101 ± 0.020 | 0.163 ± 0.030 |

The primary comparison, M6 − M4, was −0.0028 PR-AUC (95% block-bootstrap interval: −0.0051 to −0.0008); M6 won in 2 of 5 folds. The recovery-gated model therefore did not improve over the same recovery information supplied as ordinary inputs. M2 XGBoost had the highest mean PR-AUC. These findings are reported as observed, without selecting a winning seed or changing the test protocol after evaluation.

Newly disturbed pixels affected scores: for M2, PR-AUC was 0.082 ± 0.015 with all forest and 0.071 ± 0.014 after excluding newly disturbed forest; for M6, the corresponding scores were 0.064 ± 0.020 and 0.059 ± 0.017. Full tables, fold-level results, and sensitivity outputs are in [`results/final/`](results/final/).

The five-fold standard deviations describe variation across spatial folds. There was one fit per model per fold, so they do not isolate variation across independent training seeds. The geographic transfer evaluation is not yet complete.

## Repository map

| Path | Content |
|---|---|
| `notebooks/01_data_and_pilot.ipynb` | Data download, checks, and pilot |
| `notebooks/02_move_data_to_kaggle.ipynb` | Moves the raster data to Kaggle |
| `notebooks/03_full_training_and_test.ipynb` | Locked five-fold training and within-region evaluation |
| `src/` | Model and recovery-feature code |
| `docs/research_plan.md` | Research design, protocol, and interpretation |
| `results/final/` | Final five-fold summary and fold-level CSV outputs |
| `results/artifacts/radmemnet_full/` | Archived Kaggle run outputs, trained checkpoints, and figures |
| `results/artifacts/notebook9f8af39521.log` | Kaggle execution log for the archived run |
| `notebooks/kaggle_risk_capture/` | Inference-only follow-up for top-5% and top-10% risk capture |
| `results/data_check/` | Forest-history and clearing analysis |
| `results/pilot/` | Earlier validation-only pilot results; not final test results |

## Reproducibility

Install the listed dependencies and run the small self-checks:

```bash
pip install -r requirements.txt
python src/models.py
python src/recovery_features.py
```

The full experiment uses Google Earth Engine exports and Kaggle GPU resources. Data access, exact settings, and the locked evaluation protocol are documented in the notebooks and research plan. Do not treat demo-mode outputs as scientific results.

## Data credits

Landsat imagery courtesy of the U.S. Geological Survey. Land-cover and deforestation maps are from MapBiomas Collection 11, CC BY 4.0.
