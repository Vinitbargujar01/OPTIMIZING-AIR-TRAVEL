# Optimizing Air Travel: Flight Delay Analysis and Prediction

An analysis of **179,338 monthly carrier–airport records** covering **29 carriers, 396 airports, and 58.68 million reported arrivals** from 2015 through 2023. The project examines when delays accumulate, where they are concentrated, and which reported causes account for the most minutes. It also evaluates a Random Forest classifier for flagging groups with elevated delay rates.

[Explore the notebook](final_notebook.ipynb) · [Key findings](#key-findings) · [Model evaluation](#model-evaluation) · [Run locally](#run-locally)

## Key findings

| Question | What the notebook shows |
| --- | --- |
| Which months carried the most delay? | **July** led in total arrival delay minutes and number of arrivals delayed 15 minutes or more, followed by **June** and **August**, pooling all nine years. |
| What changed over time? | Reported arrivals fell from **8.09M in 2019** to **5.02M in 2020** (−37.9%), then recovered to **7.28M in 2023**, still 10.0% below 2019. |
| Where did the most delay minutes accumulate? | **ORD** (39.45M), **DFW** (32.89M), and **ATL** (30.64M) had the highest airport totals. **WN**, **AA**, and **OO** led the carrier totals. The delayed-arrival count chart put **DL** third, ahead of **OO**. |
| Which causes accounted for the most minutes? | **Late-arriving aircraft (38.9%)** and **carrier issues (34.3%)** together accounted for **73.2%** of recorded arrival delay minutes. |

| Reported cause | Share of arrival delay minutes |
| --- | ---: |
| Late-arriving aircraft | 38.9% |
| Carrier | 34.3% |
| National Airspace System (NAS) | 21.2% |
| Weather | 5.4% |
| Security | 0.2% |

The cause shares are derived from the notebook’s saved descriptive statistics. The cause-minute fields and `arr_delay` have the same non-null count, so dividing their reported means gives the ratio of their sums. These are recorded attributions and do not estimate the effect of an intervention.

The notebook’s total-minute rankings measure **delay burden**. To compare punctuality across carriers, airports, or months, also calculate **`sum(arr_del15) / sum(arr_flights)`** on paired, valid rows. For delay intensity, calculate **`sum(arr_delay) / sum(arr_flights)`**. The notebook’s grouped `mean(arr_delay)` instead gives mean total delay minutes **per carrier–airport–month record**. The correlation heatmap shows that `arr_delay` and `arr_del15` move closely together (Pearson `r ≈ 0.97`); both are same-period outcomes.

## Dataset and workflow

The notebook loads `Airline_Delay_Cause.csv`. A row is an aggregate for one carrier, one airport, and one calendar month. The supplied notebook and README do not identify the exact download or snapshot.

| Fields | Meaning |
| --- | --- |
| `year`, `month`, `carrier`, `airport` | Reporting period and group identifiers |
| `arr_flights`, `arr_del15` | Arrival count and the number delayed by at least 15 minutes |
| `arr_delay` | Total recorded arrival delay minutes for the group |
| `*_ct`, `*_delay` | Cause-attributed counts and minutes for carrier, weather, NAS, security, and late-arriving aircraft |
| `arr_cancelled`, `arr_diverted` | Cancellation and diversion counts |

1. **Audit.** Inspect the original 21 columns, missing values, exact duplicates, and descriptive statistics. The saved audit found zero exact duplicate rows. Filtering to positive arrival counts leaves **178,997 rows**.
2. **Explore.** Plot flight volume, delay counts, and minutes by year, month, carrier, and airport. Calculate airport cancellation and diversion rates, and inspect numeric correlations.
3. **Engineer inputs.** Encode the month with sine and cosine to preserve the December–January transition. Add arrival volume, five same-month cause counts, and one-hot encodings of carrier and airport. Fit median imputation and categorical encoding on training data, then transform the held-out data using the fitted preprocessor.
4. **Train.** Randomly split the data 75/25 with seed 42. Apply SMOTE to the transformed training data only, then fit a class-weighted Random Forest classifier with 300 trees, depth capped at 15, and a minimum of three rows per leaf.

## Model evaluation

### Classification

A group is labeled **1** if **more than 5%** of its arrivals were at least **15 minutes late** (`arr_del15 / arr_flights > 0.05`). A group with a known rate at or below 5% is labeled **0**. The exploratory `delay_status` plot and heatmap use a separate label based on **total minutes > 15**. They should not be used to interpret the classifier’s target distribution.

| Saved test-set measure | Result |
| --- | ---: |
| ROC-AUC | 0.9637 |
| Accuracy | 91.67% |
| Always predict class 1 | 90.73% accuracy |
| Balanced accuracy | 89.30% |
| Macro F1 | 0.81 |

| Actual class (44,750 test rows) | Predicted 0 | Predicted 1 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 — at/below threshold or missing rate | 3,583 | 565 | 0.53 | 0.86 | 0.66 |
| 1 — above threshold | 3,161 | 37,441 | 0.99 | 0.92 | 0.95 |

The model gains **0.94 percentage points** in accuracy over an always-positive baseline. The confusion matrix shows the practical trade-off: it correctly identifies **3,583 class-0 rows** that the baseline would flag, while missing **3,161 class-1 rows** that the baseline would catch. Here, “class 0” includes rows whose delay-rate label is unknown because the current threshold expression converts missing ratios to zero.

This evaluation uses same-month realized arrival volumes and cause counts. Those counts are closely related to the outcome, and the random split mixes reporting periods. The scores describe **retrospective classification**. Future-month forecasting requires an evaluation with data available at the prediction cutoff.

### Regression

The regression section defines `Y = df["arr_delay"]`, but passes lowercase `y` into `train_test_split`. That variable holds the **binary classification label**. The saved R², MAE, and MSE values therefore describe a regressor fitted to a 0/1 target. They cannot be presented as delay-minute performance.

The regression inputs also include `avg_delay_per_flight = arr_delay / arr_flights`. Together with `arr_flights`, that feature reveals the intended target. A valid delay-minute model requires both the correct target and a feature set that excludes current-period outcome information. The supplied notebook contains no SHAP analysis.

## How to validate a forecast

1. **Set the cutoff.** Predict the next month for each carrier–airport pair using only information available at the end of the previous month. Construct lagged and rolling features within each pair after chronological sorting. Keep future periods out of preprocessing and tuning.
2. **Repair the targets.** Exclude or resolve missing `arr_del15` before assigning a classification label. Set `arr_delay` as the regression target, and exclude current-month delay counts, cause counts, and target-derived rates from forecast inputs.
3. **Validate in time order.** For example, use 2015–2021 for development, 2022 for validation and threshold selection, and 2023 for the final holdout. Compare the classifier against majority-class and historical delay-rate baselines. Compare the regressor against a historical carrier–airport baseline with a fallback for sparse groups.
4. **Check the imbalance strategy.** Compare class weighting alone against the current SMOTE setup, using identical time splits. Ordinary SMOTE after one-hot encoding can create fractional category indicators, and the current SMOTE call does not fix its random seed.
5. **Report decision-relevant errors.** For classification, report per-class precision and recall, macro F1, and PR-AUC with the positive class specified. For regression, report MAE and RMSE in minutes, with results broken out by traffic volume and season.

## Run locally

Place the matching CSV beside the notebook:

```text
README.md
final_notebook.ipynb
Airline_Delay_Cause.csv
```

The notebook metadata records Python 3.12.7. From the project folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyter pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
python -m jupyter notebook final_notebook.ipynb
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. Run the cells in order. Dense one-hot encoding and SMOTE can use substantial memory. The figures and results above were checked against the notebook’s saved outputs. A fresh run requires the matching CSV.
