"""Shared data loading, partitioning and evaluation helpers.

Both notebooks import this module so that they use *exactly* the same data,
the same train/validation/test partitions and the same metric definitions.
This file contains no models -- only data handling and evaluation utilities.
"""
from pathlib import Path
import io
import json
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
ZIP_PATH = DATA_DIR / "drybean.zip"
SPLIT_PATH = DATA_DIR / "splits.csv"
URL = "https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip"
XLSX_MEMBER = "DryBeanDataset/Dry_Bean_Dataset.xlsx"

SPLIT_SEED = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.60, 0.20, 0.20


def load_raw():
    """Return the original UCI Dry Bean table (13,611 rows), downloading it once."""
    DATA_DIR.mkdir(exist_ok=True)
    if not ZIP_PATH.exists():
        urllib.request.urlretrieve(URL, ZIP_PATH)
    with zipfile.ZipFile(ZIP_PATH) as z:
        return pd.read_excel(io.BytesIO(z.read(XLSX_MEMBER)))


def load_clean():
    """Remove exact duplicate rows (all 16 features and the label identical).

    Duplicates would otherwise be able to fall into both the training and the
    evaluation partitions, which leaks information and inflates scores.
    """
    df = load_raw()
    df = df.drop_duplicates().reset_index(drop=True)
    df = df.rename(columns={"AspectRation": "AspectRatio", "roundness": "Roundness"})
    return df


def make_splits(df):
    """Stratified 60/20/20 split, deterministic given SPLIT_SEED."""
    idx = np.arange(len(df))
    y = df["Class"].to_numpy()
    idx_train, idx_tmp = train_test_split(
        idx, test_size=VAL_FRAC + TEST_FRAC, stratify=y, random_state=SPLIT_SEED)
    idx_val, idx_test = train_test_split(
        idx_tmp, test_size=TEST_FRAC / (VAL_FRAC + TEST_FRAC), stratify=y[idx_tmp],
        random_state=SPLIT_SEED)
    split = np.empty(len(df), dtype=object)
    split[idx_train], split[idx_val], split[idx_test] = "train", "val", "test"
    return split


def get_data(verbose=True):
    """Load the cleaned data and the fixed partitions.

    The partition of every row is stored in data/splits.csv the first time it
    is created; later calls (e.g. from the second notebook) verify that the
    recomputed split is identical to the stored one.
    """
    df = load_clean()
    split = make_splits(df)
    if SPLIT_PATH.exists():
        stored = pd.read_csv(SPLIT_PATH)["split"].to_numpy()
        assert len(stored) == len(split) and (stored == split).all(), \
            "Partitions differ from data/splits.csv"
    else:
        pd.DataFrame({"row": np.arange(len(df)), "split": split}).to_csv(SPLIT_PATH, index=False)

    class_names = np.array(sorted(df["Class"].unique()))
    y_all = np.searchsorted(class_names, df["Class"].to_numpy())
    X_all = df.drop(columns="Class")
    out = {"feature_names": list(X_all.columns), "class_names": class_names, "df": df,
           "split": split}
    for part in ["train", "val", "test"]:
        m = split == part
        out[f"X_{part}"] = X_all[m].reset_index(drop=True)
        out[f"y_{part}"] = y_all[m]
    if verbose:
        print(f"{len(df)} rows after removing duplicates | "
              + " | ".join(f"{p}: {len(out['y_' + p])}" for p in ["train", "val", "test"]))
    return out


# ---------------------------------------------------------------- metrics
def macro_f1(y_true, y_pred):
    return f1_score(y_true, y_pred, average="macro")


def scores(y_true, y_pred):
    return {"macro_f1": macro_f1(y_true, y_pred), "accuracy": accuracy_score(y_true, y_pred)}


def bootstrap_ci(y_true, y_pred, metric=macro_f1, n_boot=2000, seed=0, level=0.95):
    """Percentile bootstrap CI of a metric over evaluation examples."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    stats = np.array([metric(y_true[b], y_pred[b])
                      for b in (rng.integers(0, n, n) for _ in range(n_boot))])
    a = (1 - level) / 2
    return metric(y_true, y_pred), np.quantile(stats, a), np.quantile(stats, 1 - a)


def paired_bootstrap(y_true, pred_a, pred_b, metric=macro_f1, n_boot=2000, seed=0, level=0.95):
    """Bootstrap the difference metric(a) - metric(b) on the same resampled examples.

    Returns (difference, CI low, CI high, fraction of resamples where a <= b).
    """
    rng = np.random.default_rng(seed)
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    n = len(y_true)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        b = rng.integers(0, n, n)
        diffs[i] = metric(y_true[b], pred_a[b]) - metric(y_true[b], pred_b[b])
    a = (1 - level) / 2
    return (metric(y_true, pred_a) - metric(y_true, pred_b),
            np.quantile(diffs, a), np.quantile(diffs, 1 - a), float((diffs <= 0).mean()))


def save_json(obj, name):
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / name, "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def load_json(name):
    with open(RESULTS_DIR / name) as f:
        return json.load(f)
