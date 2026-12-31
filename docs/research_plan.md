# RAD-MemNet: complete research plan

**Working title:** RAD-MemNet: A Recovery-Aware Disturbance Memory Network for Deforestation Forecasting

**Status:** five-fold within-region experiment completed (29 December 2026). External geographic validation is being prepared; its results are not yet available.

## 1. Summary

| Part | Decision |
|---|---|
| Problem | Predict which forest pixels will be cleared next year |
| Idea | Remember past disturbance, and let observed recovery control how much is forgotten |
| Study area | About 100 x 100 km in Rondônia, Brazil |
| Data | Landsat (inputs) and MapBiomas Collection 11 (labels) |
| Models | Two simple baselines, two ConvLSTM models, one ablation, one proposed model |
| Metrics | PR-AUC (primary), ROC-AUC, precision, recall, F1, and clearing captured in the top 5% risk area; the same for every model |
| Key result | M2 XGBoost had the highest mean PR-AUC (0.071 +/- 0.014). M6 scored 0.059 +/- 0.017; M6 did not improve over M4. |

## 2. Research questions and contributions

**Questions**
- **RQ1 (information):** Do disturbance and recovery features improve next-year deforestation forecasting beyond satellite images and past clearing?
- **RQ2 (mechanism):** Does a recovery-gated memory use these features better than plain input channels?

**Hypotheses**
- **H1:** M4 has a higher PR-AUC than M3.
- **H2:** M6 has a higher PR-AUC than M4.

**Observed test outcome:** H1 and H2 were not supported. M4 - M3 was 0.0003 PR-AUC (95% block-bootstrap interval -0.0013 to 0.0020); M6 - M4 was -0.0028 (-0.0051 to -0.0008).

**Contributions**
1. **Method:** a recovery-gated memory for deforestation forecasting. With other gate inputs equal, more recovery always means more forgetting.
2. **Controlled test:** separates the value of recovery *information* from the value of the memory *mechanism*.
3. **Analysis:** results for undisturbed, disturbed and regrown forest, and a measurement of how much clearing was probably already under way when the forecast was made.

**Novelty statement to use**

> We investigate a recovery-gated memory for next-year deforestation forecasting. Unlike providing recovery indicators only as input features, it uses observed recovery to regulate how long past disturbance is retained.

Do not claim a new type of recurrent network, or that nobody has done this before, until a Scopus or Web of Science search is complete.

## 3. Related work to cite

**Deforestation forecasting**

| Work | Relevance |
|---|---|
| Ball et al. (2022) | CNN and ConvLSTM forecasting; input includes time since loss |
| Cué La Rosa et al. (2025), Forest Foresight | ResUNet; relies strongly on past deforestation patterns |
| Pišl et al. (2026) | ConvLSTM forecasting in the Brazilian Amazon; warns that disturbance maps can leak information |
| ForestCast (2025) | Change history alone performed as well as full satellite input |

**Degradation and later clearing:** Bourgoin et al. (2024, Nature).

**Memory mechanisms**

| Work | What controls the memory | Difference from RAD-MemNet |
|---|---|---|
| ConvLSTM | Learned forget gate | No guaranteed effect of recovery |
| GRU-D (Che et al.) | Learned decay driven by elapsed time | Time, not observed recovery |
| Neural Hawkes (Mei & Eisner, 2017) | Events update memory, which then decays with time | Time-based; no maps |
| EA-LSTM (Kratzert et al., 2019) | Fixed site attributes control the input gate | Controls writing, not forgetting |

## 4. Task and data

### 4.1 Task

| Item | Definition |
|---|---|
| Forecast year | *t* = last year of input data |
| Input | 10 yearly steps, from *t-9* to *t* |
| Output | Probability that a 30 m pixel is cleared in year *t+1* |
| Pixels used | Forest in year *t* that was not newly disturbed in year *t* (event e = 0) |
| Label 1 | MapBiomas event code 4 or 6 in year *t+1* |
| Label 0 | Any other code in year *t+1* |

### 4.2 Datasets

| Dataset | Use |
|---|---|
| Landsat Collection 2 Level-2 | One cloud-masked dry-season composite per year, 1990-2022; 6 bands (blue, green, red, NIR, SWIR1, SWIR2) and NBR |
| MapBiomas Collection 11, deforestation and secondary vegetation | Labels, distance to cleared land, and whether a pixel was cleared before |
| MapBiomas Collection 11, land cover | Forest mask |

NBR = (NIR - SWIR2) / (NIR + SWIR2)

**The two MapBiomas products use different codes. Do not mix them.**

| Code | Deforestation product | Land cover product |
|---|---|---|
| 3 | Secondary vegetation | **Forest Formation (use as forest)** |
| 4 | **Primary vegetation clearing (label)** | Savanna Formation |
| 6 | **Secondary vegetation clearing (label)** | **Flooded Forest (use as forest)** |

**Preparation**
- Use Landsat Collection 2 surface reflectance without extra sensor adjustment, following Google's guidance. Check stable forest for a jump in NBR when the sensor changes. Jensen et al. (2026) found remaining differences between Landsat 7 and 8 in Collection 2, so discuss this.
- Drop pixels with reflectance outside 0-1, and report the missing pixels for every year.
- Fill a missing year with the last valid earlier value, never a later one.
- Scale inputs using training data statistics only.

### 4.3 Data split

| Set | Forecast years *t* | Target years *t+1* | Area |
|---|---|---|---|
| Training | 2011-2017 | 2012-2018 | 60% of blocks |
| Validation | 2018-2019 | 2019-2020 | 20% of blocks |
| Test | 2020-2022 | 2021-2023 | 20% of blocks |

Divide the area into 10 x 10 km blocks and assign each whole block at random to one set. Leave out a 1 km strip inside every block edge, so patches from different sets stay at least 2 km apart.

### 4.4 Preventing leakage

- No Landsat image after year *t* is used as input.
- Do not run LandTrendr over the full series to make inputs.
- MapBiomas confirms a clearing in year *y* using year *y+1*. So at yearly step *s*, the distance layer and the cleared-before layer use maps only up to year *s-1*.
- The forest mask only selects pixels; it is not an input. It may still depend on later years, so list this as a limitation.
- Pixels newly disturbed in year *t* are left out of training and evaluation for every model, because their clearing may already have started.
- Make all design choices without looking at test results.

## 5. Disturbance and recovery features

Calculated for each pixel from yearly NBR, starting in 1990. Because three earlier years are needed, the first detectable disturbance is in 1993.

| Symbol | Feature | Definition |
|---|---|---|
| e | Event | 1 if a disturbance starts this year or reaches a new low; otherwise 0 |
| N | Count | Disturbances started up to and including this year |
| n | Repetition | max(N - 1, 0) |
| d | Severity | Pre-disturbance NBR minus lowest NBR of the latest disturbance |
| u | Decline time | Number of years in which the latest disturbance reached a new lowest NBR. It is not the time until recovery; call it "decline time" in the paper, not "duration" |
| r | Recovery | (current NBR - lowest NBR) / (pre-disturbance NBR - lowest NBR), limited to 0-1 |

All are 0 if the pixel was never disturbed. d, u and n keep their values in later years until something changes.

**Detection rules**
1. **Pre-disturbance NBR** is the median of the 3 previous years. After an earlier disturbance, it cannot be higher than the highest NBR reached since that disturbance's low point.
2. **A disturbance starts** when NBR falls more than a threshold below the pre-disturbance NBR.
3. **It continues** while NBR reaches a new low each year, and ends in the first year it does not.

**Threshold:** compare 0.10, 0.15 and 0.20 on about 100 pixels from the training blocks, checked by eye. Choose one and keep it fixed.

**Known limits:** a second drop soon after the first may be counted as the same disturbance. A drop in year *t* cannot be confirmed with later images, so some events will be false alarms.

These rules are coded and tested in `notebooks/01_data_and_pilot.ipynb` and `src/recovery_features.py`.

**Forest groups for analysis, at year *t***

| Group | Rule |
|---|---|
| Undisturbed | No disturbance detected and never cleared before |
| Disturbed, never cleared | Disturbance detected (N > 0), never cleared before |
| Regrown | Cleared before, forest again now |

"Cleared before" means event code 1, 4 or 6 in any MapBiomas year from 1987 to *t-1*. "Undisturbed" does not prove primary forest.

### 5.1 What the data check showed

**Corrected results (28 December 2026, Kaggle).** Training blocks, target years 2012-2018, disturbed forest within 1 km of cleared land, newly disturbed pixels left out, same distance mix. These replace all earlier numbers.

| Feature | Group | Primary: cleared % | Regrown: cleared % |
|---|---|---|---|
| Recovery | 0-0.25 | 3.98 | 7.24 |
| | 0.25-0.5 | 3.92 | 7.56 |
| | 0.5-0.75 | 3.92 | 8.21 |
| | 0.75-1 | 3.30 | 6.62 |
| Severity | < 0.3 | 3.29 | 6.39 |
| | 0.3-0.5 | 4.33 | 7.20 |
| | > 0.5 | 5.97 | 8.74 |
| Earlier disturbances | 0 | 3.56 | 6.92 |
| | 1 | 3.80 | 6.92 |
| | 2 or more | 3.03 | 5.98 |
| Years since last drop | 1-2 | 5.29 | 7.81 |
| | 3-5 | 3.58 | 5.63 |
| | 6-9 | 3.37 | 6.67 |
| | 10 or more | 3.04 | 7.02 |

| Comparison | Primary: ratio (95% interval) | Regrown: ratio (95% interval) |
|---|---|---|
| Recovery below 0.5 vs 0.5 or more | 1.15 (1.06-1.26) | 1.09 (0.94-1.25) |
| Severity 0.3 or more vs below 0.3 | 1.38 (1.28-1.47) | 1.18 (1.04-1.32) |

- Recovery is linked to less clearing in primary forest, mainly above 0.75. No clear link in regrown forest.
- Newly disturbed pixels were 1.4% of training forest but held 9.4% of its clearing.
- Data: training 10,161,506 forest pixels, 186,711 cleared (1.84%); validation 908,927 and 21,147 (2.33%).

**Image quality.** Median NBR of stable forest changed by +0.008 between 2007-2011 and 2013-2017, small against the 0.15 disturbance threshold. Missing pixels were 30.5% in 1990 and 0% in 1991-2018 and 2020. For the pixels missing in 1990, the first detectable disturbance is one year later (1994). Remaining years are in `image_quality.csv`.

**Earlier numbers, kept only as a record. Do not use them.** They used wrongly adjusted images from 2013 onwards.

Training blocks and target years 2012-2018 only.

**First check:** next-year clearing rate, degraded (r < 0.5) vs recovering (r >= 0.5) forest

| Distance to cleared land | All forest | Without forest disturbed in year *t* |
|---|---|---|
| Under 0.1 km | 6.55% vs 5.55% | 4.93% vs 5.55% |
| 0.1-0.3 km | 10.31% vs 4.54% | 5.19% vs 4.54% |
| 0.3-1 km | 6.56% vs 2.28% | 2.17% vs 2.28% |

Within 1 km of cleared land, newly disturbed pixels were 1.3% of the forest but held 9.0% of all clearing.

**Second check:** disturbed forest within 1 km, without newly disturbed pixels, same distance mix

| Feature | Lowest vs highest group | Primary | Regrown |
|---|---|---|---|
| Recovery | 0-0.25 vs 0.75-1 | 4.10% vs 3.24% | 9.13% vs 7.20% |
| Severity | < 0.3 vs > 0.5 | 3.30% vs 5.89% | 7.14% vs 9.41% |
| Earlier disturbances | 0 vs 2 or more | 3.57% vs 3.06% | 7.57% vs 7.06% |
| Years since last drop | 1-2 vs 10 or more | 5.35% vs 3.04% | 9.07% vs 7.54% |

**Decisions made from these training data**
1. Leave out newly disturbed pixels everywhere.
2. Analyse regrown forest separately: it is cleared about twice as often, which had hidden the recovery pattern.
3. Give every deep model and XGBoost a "cleared before" input, so recovery features do not get credit for only identifying regrown forest.
4. Remove repetition from the recovery gate, because no clear pattern supported it. It stays as an input.

The recovery pattern is consistent but modest. These are associations, not causes. Second-check rates used MapBiomas primary and secondary classes, which can depend on later years; the notebook now uses only earlier maps, so its rates will differ slightly.

## 6. Models

**Base inputs (M2-M6):** 6 Landsat bands, NBR, distance to cleared land, and cleared before (yes/no). Cleared land means every pixel that is cleared in the previous year's map: code 1 (already cleared in any earlier year) or codes 4 and 6 (cleared that year). Regrown forest does not count. That makes 9 channels.
**Recovery features (M2, M4, M5, M6):** d, u, n, r and e.

| ID | Model | How recovery features are used | Role |
|---|---|---|---|
| M1 | Distance to cleared land only | Not used | Simple baseline |
| M2 | XGBoost | Values at year *t*, with 10 years of base inputs as columns | Machine learning baseline |
| M3 | ConvLSTM | Not used | Deep learning baseline |
| M4 | ConvLSTM + recovery inputs | Added as plain input channels | **Key control** |
| M5 | RAD-MemNet without recovery gate | Through the memory; ordinary learned forgetting | Ablation |
| M6 | **RAD-MemNet** | Through the recovery-gated memory | **Proposed** |

| Comparison | What it shows |
|---|---|
| M3 vs M1 | Whether deep learning is useful here |
| M4 vs M2 | Whether deep learning beats classical ML with the same kinds of features |
| M4 vs M3 | Whether recovery information helps (H1) |
| **M6 vs M4** | **Whether the memory mechanism helps (H2)** |
| M6 vs M5 | Whether the recovery gate is the reason |

M1 scores each pixel by closeness to cleared land: nearer means higher risk.

## 7. Proposed method

RAD-MemNet has a ConvLSTM, a recovery-gated memory and a prediction layer. Below, *s* is a yearly step from *t-9* to *t*, `*` multiplies element by element, and x_s = [d_s, u_s, n_s, r_s].

**Step 1: ConvLSTM**

    H_s = ConvLSTM(base inputs at s, H_(s-1))

**Step 2: Recovery-gated memory**

First step (s = t-9), which carries in older disturbances:

    M_s = 1[N_s > 0] * tanh(Conv_0(x_s))

Every later step (s = t-8 to t):

    Write gate:     w_s = sigmoid(Conv_w([x_s, H_s]))
    New content:    C_s = tanh(Conv_c([x_s, H_s]))
    Recovery gate:  g_s = r_s * sigmoid(Conv_g([d_s, u_s, H_s]))
    Memory update:  M_s = (1 - g_s) * M_(s-1) + e_s * w_s * C_s

In the convolutions, d, u and n are divided by constants so that zero stays zero.

**Step 3: Prediction**

    p = sigmoid(Conv_p([H_t, M_t]))

| Situation | What the memory does |
|---|---|
| Disturbance (e = 1) | New information is written |
| No recovery (r = 0) | Nothing is forgotten |
| More recovery | More is forgotten |

**Why r is outside the sigmoid:** inside it, the network could learn to cancel or reverse its effect. Outside it, its direction is fixed when the other gate inputs are equal. This controls *forgetting* only; whether risk rises or falls is learned from data.

**M5:** use g_s = sigmoid(Conv_g([d_s, u_s, H_s])). Everything else stays the same as M6.

**Check after training, on validation data:** plot average g against r, separately for severity below 0.3 and 0.3 or more.

## 8. Training

Same settings for M3-M6:

| Setting | Value |
|---|---|
| Patch size | 64 x 64 pixels (1.92 km) |
| Loss | Weighted binary cross-entropy + Dice, on forest pixels only |
| Optimizer | AdamW, learning rate 0.0003, weight decay 0.01 |
| Augmentation | Random rotations and mirror images |
| Tuning | Same number of trials for each model |
| Stopping | Best validation PR-AUC; stop after 8 rounds without improvement |
| Model size | Similar number of parameters |
| Runs | 5 folds, see Section 8.3 |

Tune M2 on the same validation data. M1 needs no training. M2 may train on sampled pixels, but every model is evaluated on all valid pixels.

### 8.1 Pilot 1 (validation data, 1 seed)

**Not valid for conclusions:** it used the same wrongly adjusted images. Kept only as a record.

| Model | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| M1 | 0.038 | 0.043 | 0.320 | 0.076 |
| M2 | 0.077 | 0.120 | 0.190 | 0.147 |
| M3 | 0.070 | 0.094 | 0.229 | 0.134 |
| M4 | 0.070 | 0.098 | 0.196 | 0.130 |
| M5 | 0.072 | 0.111 | 0.180 | 0.137 |
| M6 | 0.070 | 0.096 | 0.241 | 0.137 |

Settings: Adam, learning rate 0.001, no augmentation, patience 6. M3 overfitted after round 5. No support for H1 or H2. XGBoost scored highest. The settings above were then changed once, equally for M3-M6, before pilot 2.

### 8.2 Pilot 2 (corrected images, validation data, 1 run, 28 December 2026)

| Model | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| M1 | 0.038 | 0.043 | 0.319 | 0.076 |
| M2 | 0.077 | 0.118 | 0.179 | 0.142 |
| M3 | 0.069 | 0.110 | 0.204 | 0.143 |
| M4 | 0.069 | 0.095 | 0.245 | 0.137 |
| M5 | 0.072 | 0.113 | 0.205 | 0.146 |
| M6 | 0.082 | 0.126 | 0.231 | 0.163 |

| Comparison | PR-AUC difference | 95% interval |
|---|---|---|
| M4 - M3 | -0.0006 | -0.0102 to 0.0094 |
| M6 - M4 | 0.0133 | 0.0031 to 0.0255 |
| M6 - M5 | 0.0107 | -0.0018 to 0.0234 |
| M4 - M2 | -0.0078 | -0.0223 to 0.0078 |

Pilot only; do not report as the final result. M6's score came from one high round (round 22; the rounds beside it scored 0.068 and 0.055). M4 and M5 had stopped at round 17, so they never reached that round.

### 8.3 Final protocol and completed within-region test

Written before the full training and before any test score was calculated. It replaces the earlier plan of 3 seeds on one split.

| Item | Decision | Reason |
|---|---|---|
| Models, inputs, features, loss | As in the pilot; damage threshold stays 0.15 | No change that could favour one model |
| Areas | 5 folds: 60 blocks train, 20 validate, 20 test. Every block is tested once | Pilot tested one area only |
| Years | Unchanged: train 2012-2018, validate 2019-2020, test 2021-2023 | Real forecasting |
| Runs | One run per model and fold; the fold number is the random seed | Fold variation mixes spatial differences and initialization; it is not repeated-seed robustness |
| Rounds | Exactly 20 for M3-M6, no early stopping | Every model gets the same number |
| Learning rate | Starts at 0.0003 and falls smoothly to 0 (cosine) | Reduces jumping scores |
| Final model | Running average of the weights (decay 0.999) after round 20 | No lucky round can be picked |
| Decision threshold | Best F1 on that fold's validation data | Same rule for all |
| Main test | M6 - M4, PR-AUC, mean over 5 folds | H2 |
| Secondary tests | M4 - M3 (H1), M6 - M5, M6 - M2 | Not corrected for multiple tests; say so |
| Interval | 95%, resampling test blocks inside each fold; supported only if entirely above 0. Also report in how many folds the model wins | Areas differ |
| Metrics for every model | PR-AUC (main), ROC-AUC, precision, recall, F1, and the share of clearing found in the riskiest 5% of forest | ROC-AUC matches earlier papers; the last one is practical |
| Extra check 1 | Score the same models with and without newly disturbed forest | Shows how much clearing already under way inflates scores |
| Extra check 2 | Repeat the recovery and severity ratios with thresholds 0.10 and 0.20 | Sensitivity only; the models keep 0.15 |

The locked within-region test has now been run. The protocol was not changed to favor a model after seeing the test results. Results and contrasts are reported below, including the outcome that M6 did not outperform M4 or M2.

Design choices were made with the pilot's training and validation areas in 2012-2020. Some of these areas become test areas in other folds, but only for 2021-2023, which were not used for any choice. The one exception to mention: the notebook displayed the total share of forest cleared in 2021 (2.53%) and its map as an image check.

## 9. Evaluation

The same metrics, pixels and years are used for **every model**.

| Metric | Meaning |
|---|---|
| **PR-AUC (primary)** | How well risky pixels are ranked above safe ones when clearing is rare; calculated as average precision |
| Precision | Of the pixels predicted as cleared, the share that were cleared |
| Recall | Of the pixels that were cleared, the share that were predicted |
| F1 | Balance of precision and recall |

**Rules**
- Choose each model's decision threshold by best F1 on validation data, then fix it for testing.
- Report mean and standard deviation over the 5 folds (Section 8.3).
- For M4 - M3, M6 - M4 and M6 - M5, report the PR-AUC difference with a 95% interval, by resampling whole test blocks. The intervals use PR-AUC calculated from score bins; the differences themselves are exact. With only 20 test blocks, intervals will be wide.
- Treat a hypothesis as supported only if its interval is entirely above 0.
- Do not use accuracy: predicting "no clearing" everywhere would score very high.
- Run the test set once, after everything is fixed.

**Table A: main results**

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Clearing found in riskiest 5% |
|---|---:|---:|---:|---:|---:|---:|
| M1 Distance | 0.051 +/- 0.010 | 0.709 +/- 0.053 | 0.056 +/- 0.013 | 0.496 +/- 0.075 | 0.099 +/- 0.018 | 0.128 +/- 0.023 |
| M2 XGBoost | **0.071 +/- 0.014** | **0.744 +/- 0.052** | **0.100 +/- 0.026** | 0.177 +/- 0.045 | **0.122 +/- 0.008** | **0.197 +/- 0.038** |
| M3 ConvLSTM | 0.061 +/- 0.018 | 0.717 +/- 0.049 | 0.089 +/- 0.030 | 0.160 +/- 0.048 | 0.108 +/- 0.018 | 0.172 +/- 0.032 |
| M4 ConvLSTM + recovery inputs | 0.061 +/- 0.021 | 0.720 +/- 0.043 | 0.088 +/- 0.037 | 0.162 +/- 0.050 | 0.103 +/- 0.016 | 0.168 +/- 0.020 |
| M5 RAD-MemNet without recovery gate | 0.060 +/- 0.016 | 0.720 +/- 0.055 | 0.085 +/- 0.025 | 0.152 +/- 0.033 | 0.106 +/- 0.017 | 0.172 +/- 0.034 |
| **M6 RAD-MemNet** | 0.059 +/- 0.017 | 0.713 +/- 0.051 | 0.081 +/- 0.023 | 0.146 +/- 0.040 | 0.101 +/- 0.020 | 0.163 +/- 0.030 |

Values are mean +/- standard deviation over five spatial folds. The main evaluation excludes forest newly disturbed in the forecast year. Full tables and fold-level results are in [`results/final/`](../results/final/).

**Primary and secondary PR-AUC contrasts**

| Comparison | Difference | 95% block-bootstrap interval | Folds won | Interpretation |
|---|---:|---:|---:|---|
| M6 - M4 (primary) | -0.0028 | -0.0051 to -0.0008 | 2/5 | Recovery-gated memory did not improve over recovery inputs; the observed difference favors M4 |
| M4 - M3 | 0.0003 | -0.0013 to 0.0020 | 3/5 | No clear evidence that adding recovery inputs improved PR-AUC |
| M6 - M5 | -0.0014 | -0.0027 to -0.0001 | 1/5 | The recovery-conditioned gate did not improve over the ungated memory |
| M6 - M2 | -0.0123 | -0.0167 to -0.0079 | 0/5 | M6 underperformed XGBoost on this evaluation |

The pre-registered improvement hypotheses were not supported. The intervals were not adjusted for multiple comparisons, as specified in the locked protocol. The block-bootstrap interval is an approximate interval based on binned PR-AUC scores; interpret it with that limitation.

**Table B: PR-AUC by forest group**

| Model | Disturbed, never cleared | Regrown | Undisturbed |
|---|---:|---:|---:|
| Share of pixels cleared | 0.048 +/- 0.011 | 0.059 +/- 0.013 | 0.019 +/- 0.009 |
| M2 XGBoost | 0.078 +/- 0.014 | 0.104 +/- 0.025 | 0.051 +/- 0.012 |
| M3 ConvLSTM | 0.081 +/- 0.020 | 0.089 +/- 0.027 | 0.049 +/- 0.017 |
| M4 ConvLSTM + recovery inputs | 0.082 +/- 0.026 | 0.093 +/- 0.034 | 0.049 +/- 0.019 |
| M5 RAD-MemNet without recovery gate | 0.078 +/- 0.022 | 0.091 +/- 0.030 | 0.046 +/- 0.013 |
| M6 RAD-MemNet | 0.076 +/- 0.021 | 0.088 +/- 0.030 | 0.046 +/- 0.014 |

Compare models down a column, not across. PR-AUC depends on how common clearing is, and that differs between groups.

**Newly disturbed pixels.** Mean PR-AUC with all forest versus after excluding newly disturbed forest was 0.082 +/- 0.015 versus 0.071 +/- 0.014 for M2, and 0.064 +/- 0.020 versus 0.059 +/- 0.017 for M6. The full comparison for all models is in [`results/final/table_c.csv`](../results/final/table_c.csv). This sensitivity check shows that the evaluation subset changes the scores; it does not establish that the excluded pixels were already certain to clear.

## 10. Work plan

| Stage | Work | Continue when |
|---|---|---|
| 1 | Search Scopus or Web of Science | No paper has the same mechanism and task |
| 2 | Build the dataset | Images, features and labels look correct on maps |
| 3 | Data check (Section 5.1) | **Done:** modest recovery signal, stronger severity signal |
| 4 | Pilot experiments on validation data | **Done:** pilot results retained separately and not used as final test results |
| 5 | Train all six models on five spatial folds with the locked settings | **Done** |
| 6 | Evaluate the within-region held-out test and report all model outcomes | **Done:** M2 led on mean PR-AUC; the RAD-MemNet improvement hypotheses were not supported |
| 7 | Run external geographic validation on a separate tile | In progress; no external result is available yet |
| 8 | Write and check the paper, including limitations and negative findings | Next |

**If results are not as hoped**

| Result | Paper angle |
|---|---|
| M6 beats M4 | The recovery-gated memory helps (main plan) |
| M4 beats M3, but M6 does not beat M4 | Recovery information helps; plain inputs are enough |
| Gains only in some forest groups | When recovery history matters |
| No gain anywhere | Recovery history adds little beyond past clearing; harder to publish |

M6 may not beat M4. In Kratzert et al. (2019), an LSTM with plain static inputs scored slightly higher than the gated EA-LSTM (mean NSE 0.69 vs 0.67 in their better setup).

## 11. Paper outline

| Section | Pages | Content from this plan |
|---|---|---|
| Abstract | 0.25 | Write last |
| 1. Introduction | 0.75 | Section 2 |
| 2. Related work | 1 | Section 3 |
| 3. Study area and data | 1.25 | Sections 4, 5 |
| 4. Proposed method | 1.5 | Section 7 |
| 5. Experimental setup | 0.75 | Sections 6, 8, 9 |
| 6. Results | 1.25 | Tables A, B |
| 7. Discussion and limitations | 0.5 | Below |
| 8. Conclusion | 0.25 | Answers to RQ1 and RQ2 |
| References | 0.75 | - |
| **Total** | **8.25** | Adjust to the conference limit |

**Figures:** (1) study area and blocks, (2) model architecture, (3) predicted risk and actual clearing.

**Limitations to state**
- One study region.
- Labels come from maps, not field checks.
- The forest mask may depend on later years.
- Very recent disturbances may be false alarms.
- Forest newly disturbed in the forecast year is left out, so results do not cover it.
- About two-thirds of the area was not forest in 2020, so results describe an already heavily cleared region.
- Dry-season images miss clearing later in the same year.
- Policy and market changes are not modelled.

## 12. Still to verify before submission

| Item | Status |
|---|---|
| MapBiomas codes and event-year rule | Confirmed on the MapBiomas website |
| MapBiomas asset IDs | Both confirmed in Earth Engine |
| Landsat sensor adjustment | Removed: the values were applied in the wrong direction, and Google does not recommend them for Collection 2 |
| Bourgoin et al. (2024) | Full text not read; read before citing |
| ForestCast | Only Google's blog post was read; read the preprint |
| Pišl, Ball, Cué La Rosa | Partly read; confirm details before citing |
| Zhang, Liu, Xu, Singh | Not checked; read before citing |
| Novelty | Focused web search only; Scopus or Web of Science still needed |

## 13. Experiment log

| Date | Experiment | Protocol | Result files | Notes |
|---|---|---|---|---|
| 2026-12-29 | M1-M6 within-region test | Five spatial folds; one fit per model per fold; locked settings | `results/final/` | M2 led on mean PR-AUC; neither recovery-information nor recovery-gate improvement hypothesis was supported. External geographic validation remains pending. |
