# APS Failure Prediction: Comparing Data Preprocessing Techniques

Predict Air Pressure System (APS) failures in heavy Scania trucks and measure how much different data preprocessing techniques change the cost of the predictions.

## Overview

The dataset comes from the IDA 2016 Industrial Challenge. It is highly imbalanced, has many missing values, and is scored with an asymmetric cost metric. This project keeps the model and evaluation protocol fixed and changes **one preprocessing step at a time**, so the effect of each technique can be isolated.

- 6 preprocessing techniques, each tested with 2 classifiers (12 experiments)
- Leakage-free evaluation: every step is fitted inside a pipeline, on training folds only
- Decision threshold tuned on the actual challenge cost, not left at 0.5
- Training and test sets are kept in separate files; the test set is scored once and never used for any choice

## The problem

A missed faulty truck costs 50 times more than an unnecessary workshop check:

```
Total cost = 10 × (false positives) + 500 × (false negatives)
```

Plain accuracy is useless here (always predicting "no failure" is 98.3% accurate on the training set). For a well-calibrated model, a truck should be flagged when P(failure) > 10/510 ≈ 0.02.

## Dataset

APS Failure at Scania Trucks (Scania CV AB, 2016), from the UCI Machine Learning Repository.

| | Training file | Test file |
|---|---|---|
| Rows | 60,000 | 16,000 |
| Positive (APS failure) | 1,000 | 375 |
| Features | 170 anonymized (single counters and 7 histograms) | same |

Missing values are written as `na`. The dataset is **not** included in this repository (see [Getting started](#getting-started)).

## Preprocessing techniques compared

| # | Technique | Steps |
|---|---|---|
| 1 | Baseline | Median imputation, standardization |
| 2 | Drop missing + indicators | Drop columns >70% missing, median imputation with missing-value flags, standardization |
| 3 | Log + robust scaling | log(1+x), median imputation, robust (median/IQR) scaling |
| 4 | Histogram features | Bin counts to proportions plus a log-total per histogram, then log, impute, standardize |
| 5 | PCA | Log, impute, standardize, PCA keeping 95% of the variance |
| 6 | SMOTE | Log, impute, standardize, SMOTE oversampling (training folds only) |

Classifiers: logistic regression and a 200-tree random forest, both with default-style settings (not tuned).

## Evaluation protocol

For each technique and classifier:

1. 5-fold stratified cross-validation on the **training file** produces out-of-fold probabilities.
2. The threshold (500 candidates between 0.001 and 0.5) with the lowest total cost is selected.
3. The pipeline is refitted on the full training file and the **test file** is scored once.

## Results

Total cost on the test set (lower is better):

| Technique | Random forest | Logistic regression |
|---|---|---|
| 1 Baseline | 9,790 | 16,680 |
| 2 Drop missing + indicators | **9,460** | 16,450 |
| 3 Log + robust scaling | 9,720 | 13,860 |
| 4 Histogram features | 10,150 | **12,880** |
| 5 PCA | 12,520 | 15,050 |
| 6 SMOTE | 9,600 | 16,340 |

Key findings:

- **The classifier mattered more than the preprocessing.** Best random forest: 9,460; best logistic regression: 12,880.
- **Logistic regression depends strongly on preprocessing.** Log transform cut its cost by 17% and histogram features by 23% versus the baseline.
- **Random forest is insensitive to most steps.** Five of six techniques fall within 9,460 to 10,150, a gap of roughly one missed truck.
- **PCA hurts** the random forest (+28% cost versus baseline).
- **SMOTE is not worth it here:** it looked best in cross-validation, but test cost and PR-AUC were not better, and training took about 2.5 times longer.

These results come from a single run with a single seed and only 375 test positives, so small differences should not be treated as conclusive (see [Limitations](#limitations)).

## Repository structure

```
.
├── data/raw/                  # put the two CSV files here (not tracked)
├── docs/
│   └── aps_preprocessing_presentation.pptx   # 10-slide project summary
├── notebooks/
│   └── 01_data_exploration.ipynb             # exploratory data analysis only
├── results/                   # comparison.csv is written here
├── src/
│   ├── config.py              # paths, costs, CV folds, models
│   ├── data_loader.py         # reads the train and test files
│   ├── transformers.py        # custom steps: drop high-missing, log1p, histogram features
│   ├── pipelines.py           # the six techniques and the models
│   └── evaluation.py          # cost metric, threshold search, metrics
├── run_experiments.py         # runs all technique × model experiments
└── requirements.txt
```

## Getting started

1. Clone the repository and install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Download the APS Failure at Scania Trucks dataset from the UCI Machine Learning Repository and place the two files in `data/raw/`:

   ```
   data/raw/aps_failure_training_set.csv
   data/raw/aps_failure_test_set.csv
   ```

3. Run the experiments:

   ```bash
   python run_experiments.py
   ```

   The script prints a table sorted by test cost and saves it to `results/comparison.csv`. The random forest runs take a few minutes each; set `MODELS = ["logistic"]` in `src/config.py` for a fast first pass.

4. (Optional) Explore the data first with `notebooks/01_data_exploration.ipynb`. It covers class balance, missing values, skewness, correlations, feature-class relationships, histogram structure and a train/test comparison.

## Adding a technique

Write one function in `src/pipelines.py` that returns a list of pipeline steps, and register it in the `TECHNIQUES` dictionary. It is then included in the next run automatically.

## Limitations

- Single run: one cross-validation split and one random seed, so no variance estimates.
- Only 375 test positives: one missed truck changes the cost by 500.
- Models were not hyperparameter-tuned, and gradient boosting was not included.
- Only median imputation was used; techniques were tested one at a time, not combined.
- Histogram columns are detected from the `Identifier_Bin` naming pattern.

## Possible next steps

- Repeated cross-validation and bootstrap confidence intervals on the test cost
- Gradient boosting models and hyperparameter tuning
- Combining the helpful steps for linear models
- KNN or iterative imputation and probability calibration

## Data license and citation

The dataset is © 2016 Scania CV AB and distributed under the GNU General Public License v3.0 (see the license text at the top of the original data files). Donors: Tony Lindgren and Jonas Biteus. It was used in the Industrial Challenge at the 15th International Symposium on Intelligent Data Analysis (IDA 2016).
