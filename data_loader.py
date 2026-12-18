"""Loads the separate training and test CSV files."""
import pandas as pd

from config import TRAIN_FILE, TEST_FILE


def _find_header_row(path):
    """The original CSVs start with license text; find the line holding the column names."""
    with open(path, encoding="latin-1") as f:
        for i, line in enumerate(f):
            if line.startswith("class"):
                return i
    raise ValueError(f"No header row starting with 'class' found in {path}")


def load_file(path):
    df = pd.read_csv(path, skiprows=_find_header_row(path),
                     na_values="na", encoding="latin-1")
    y = (df.pop("class").str.strip() == "pos").astype(int)
    return df.astype(float), y



def load_data():
    X_train, y_train = load_file("Data/aps_failure_training_set.csv")
    X_test, y_test = load_file("Data/aps_failure_test_set.csv")
    X_test = X_test[X_train.columns]   # guarantee identical column order
    return X_train, y_train, X_test, y_test
