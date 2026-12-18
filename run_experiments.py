"""Runs every preprocessing technique with every model and saves a comparison table.

For each combination:
  1. 5-fold stratified CV on the TRAINING file gives out-of-fold probabilities.
  2. The cost-minimizing threshold is chosen from those probabilities.
  3. The pipeline is refit on the full training file and scored once on the TEST file.
The test file is never used for any choice, so its score is an honest estimate.
"""
import time

import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn import set_config
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import MODELS, N_FOLDS, RANDOM_STATE, RESULTS_DIR
from data_loader import load_data
from evaluation import best_threshold, evaluate
from pipelines import TECHNIQUES, make_model

set_config(transform_output="pandas")   # keep column names through the pipeline


def main():
    X_train, y_train, X_test, y_test = load_data()
    print(f"Train: {X_train.shape}, positives: {y_train.sum()}")
    print(f"Test:  {X_test.shape}, positives: {y_test.sum()}\n")

    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for model_name in MODELS:
        for tech_name, make_steps in TECHNIQUES.items():
            start = time.time()
            pipe = Pipeline(make_steps() + [("model", make_model(model_name))])

            oof = cross_val_predict(pipe, X_train, y_train, cv=cv,
                                    method="predict_proba")[:, 1]
            threshold, cv_cost = best_threshold(y_train, oof)

            pipe.fit(X_train, y_train)
            test_proba = pipe.predict_proba(X_test)[:, 1]

            result = {"model": model_name, "technique": tech_name,
                      "cv_cost": int(cv_cost)}
            result.update(evaluate(y_test, test_proba, threshold))
            result["seconds"] = round(time.time() - start, 1)
            rows.append(result)
            print(f"{model_name:14s} {tech_name:28s} "
                  f"test cost = {result['test_cost']:6d}  ({result['seconds']}s)")

    table = pd.DataFrame(rows).sort_values("test_cost")
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / "comparison.csv"
    table.to_csv(out, index=False)
    print("\n" + table.to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
