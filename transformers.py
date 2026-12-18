"""Custom preprocessing steps. Each one learns only from the data passed to fit(),
so inside a pipeline it never sees validation or test rows."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class DropHighMissing(BaseEstimator, TransformerMixin):
    """Drops columns whose share of missing values exceeds `threshold`."""

    def __init__(self, threshold=0.7):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.keep_ = X.columns[X.isna().mean() <= self.threshold]
        return self

    def transform(self, X):
        return pd.DataFrame(X)[self.keep_]


class Log1pTransformer(BaseEstimator, TransformerMixin):
    """Applies log(1 + x) to reduce the heavy right skew of the counters."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.log1p(pd.DataFrame(X).clip(lower=0))


class HistogramFeatures(BaseEstimator, TransformerMixin):
    """Turns each histogram's bin counts into proportions and adds its total count.

    Histogram columns are detected as identifiers with several bins
    (e.g. ag_000 ... ag_009); single counters have only one column.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        prefixes = X.columns.str.split("_").str[0]
        counts = prefixes.value_counts()
        self.groups_ = {p: list(X.columns[prefixes == p])
                        for p in counts[counts > 1].index}
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for prefix, cols in self.groups_.items():
            total = X[cols].sum(axis=1, min_count=1)
            X[cols] = X[cols].div(total.where(total > 0, 1), axis=0)
            X[f"{prefix}_total"] = np.log1p(total)
        return X
