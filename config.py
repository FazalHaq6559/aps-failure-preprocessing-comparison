"""Central settings: file paths, costs and experiment options."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Data" 
TRAIN_FILE = DATA_DIR / "aps_failure_training_set.csv"
TEST_FILE = DATA_DIR / "aps_failure_test_set.csv"
RESULTS_DIR = ROOT / "results"

# Challenge cost metric
COST_FP = 10    # unnecessary workshop check
COST_FN = 500   # missed faulty truck

RANDOM_STATE = 42
N_FOLDS = 5
MISSING_THRESHOLD = 0.7   # drop columns missing more than 70% of values

# Models used to compare techniques. Logistic regression is sensitive to
# preprocessing; random forest shows whether that still matters for trees.
MODELS = ["logistic", "random_forest"]
