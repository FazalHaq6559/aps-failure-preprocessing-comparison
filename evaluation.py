"""Cost metric, threshold tuning and evaluation metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix

from config import COST_FN, COST_FP


def total_cost(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return COST_FP * fp + COST_FN * fn


def best_threshold(y_true, proba):
    """Finds the probability threshold that minimizes the challenge cost."""
    thresholds = np.linspace(0.001, 0.5, 500)
    costs = [total_cost(y_true, (proba >= t).astype(int)) for t in thresholds]
    i = int(np.argmin(costs))
    return thresholds[i], costs[i]


def evaluate(y_true, proba, threshold):
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "test_cost": int(COST_FP * fp + COST_FN * fn),
        "false_pos": int(fp),
        "false_neg": int(fn),
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "pr_auc": round(average_precision_score(y_true, proba), 4),
    }
