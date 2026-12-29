# RAD-MemNet

**Recovery-Aware Disturbance Memory Network** for next-year deforestation forecasting in Rondônia, Brazil.

> Work in progress. The final test results are not available yet.

## Idea

Two forests can look alike today but have different histories. One may have recovered from past damage, while the other has not. RAD-MemNet combines a ConvLSTM with a memory that **stores forest disturbance** and **forgets it in proportion to observed recovery**.

![RAD-MemNet architecture](docs/architecture.png)

## Research questions

1. Does disturbance and recovery history improve next-year forecasts beyond satellite images and past clearing?
2. Does a recovery-controlled memory use this history better than plain input channels?

## Data

| Source | Use |
|---|---|
| Landsat Collection 2 surface reflectance, 1990-2022 | Yearly images and history features |
| MapBiomas Collection 11 | Forest mask, clearing labels, distance to cleared land |

The images are not stored here because of their size. `notebooks/01_data_and_pilot.ipynb` downloads them through Google Earth Engine; set `EE_PROJECT` to your own project.

## Models

| ID | Model |
|---|---|
| M1 | Distance to cleared land |
| M2 | XGBoost |
| M3 | ConvLSTM |
| M4 | ConvLSTM + history features as inputs (key control) |
| M5 | RAD-MemNet without the recovery gate |
| M6 | **RAD-MemNet** (proposed) |

All models are scored on the same pixels and years with PR-AUC (main metric), ROC-AUC, precision, recall and F1.

## Design

- Target years: training 2012-2018, validation 2019-2020, test 2021-2023
- Five folds of separate 10 km blocks, so every block is tested once
- Forest newly disturbed in the forecast year is left out, because its clearing may already have begun
- The final protocol was fixed before any test score was calculated: see Section 8.3 of [docs/research_plan.md](docs/research_plan.md)

## Repository

| Path | Content |
|---|---|
| `notebooks/01_data_and_pilot.ipynb` | Data download, data checks and pilot |
| `notebooks/02_move_data_to_kaggle.ipynb` | Copies the images from Google Drive to Kaggle |
| `notebooks/03_full_training_and_test.ipynb` | Full training and final test |
| `src/` | Model and feature code with self-tests |
| `docs/` | Research plan and architecture figure |
| `results/data_check/` | How forest history relates to clearing |
| `results/pilot/` | Validation scores of the pilot. **Not final results** |

## Try it

```
pip install -r requirements.txt
python src/models.py
python src/recovery_features.py
```

To run a notebook without real data, set `DEMO = True`. This uses made-up data and only checks that the code works.

## Data credits

Landsat images courtesy of the U.S. Geological Survey. Land cover and deforestation maps from the [MapBiomas Project](https://mapbiomas.org), Collection 11, CC BY 4.0.
