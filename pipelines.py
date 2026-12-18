"""The preprocessing techniques being compared, plus the models.

Each technique is a function returning a fresh list of pipeline steps.
To add a technique, write one more function and register it in TECHNIQUES.
"""
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, StandardScaler

from config import MISSING_THRESHOLD, RANDOM_STATE
from transformers import DropHighMissing, HistogramFeatures, Log1pTransformer


def baseline():
    """1. Median imputation + standardization."""
    return [("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())]


def drop_missing_with_indicators():
    """2. Drop mostly-empty columns, impute, and flag where values were missing."""
    return [("drop", DropHighMissing(MISSING_THRESHOLD)),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler())]


def log_robust():
    """3. Log transform for skewed counters + robust (median/IQR) scaling."""
    return [("log", Log1pTransformer()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", RobustScaler())]


def histogram_engineering():
    """4. Histogram bins as proportions + total counts."""
    return [("hist", HistogramFeatures()),
            ("log", Log1pTransformer()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())]


def pca_reduction():
    """5. PCA keeping 95% of the variance."""
    return [("log", Log1pTransformer()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE))]


def smote_oversampling():
    """6. SMOTE oversampling of the positive class (training folds only)."""
    return [("log", Log1pTransformer()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE))]


TECHNIQUES = {
    "1_baseline": baseline,
    "2_drop_missing_indicators": drop_missing_with_indicators,
    "3_log_robust": log_robust,
    "4_histogram_features": histogram_engineering,
    "5_pca": pca_reduction,
    "6_smote": smote_oversampling,
}


def make_model(name):
    if name == "logistic":
        return LogisticRegression(max_iter=2000)
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                      random_state=RANDOM_STATE)
    raise ValueError(f"Unknown model: {name}")
