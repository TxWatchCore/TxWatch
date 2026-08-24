"""
Regenerate the SHAP background reference set from the IEEE-CIS data.

The background set is a sample of real encoded training rows, so it cannot be
committed — Kaggle's competition rules prohibit redistributing the dataset.
This script rebuilds it locally, deterministically, without retraining:

    python training/make_background.py            # write models/background_v3.npy
    python training/make_background.py --verify   # check an existing file matches

Determinism is what keeps the published SHAP benchmark reproducible. The sample
is drawn with np.random.RandomState(42) from the same stratified split
(random_state=42) that train_v3.py uses, so the regenerated file is byte-identical
to the one the thesis measured. Verified bit-for-bit. Do not change either seed.

train_v3.py also writes this file as part of a full retrain; this script exists
so you can obtain it in ~1 minute without spending the training run.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
OUTPUT = "background_v3.npy"

TARGET = "isFraud"
N_BACKGROUND = 1000
SPLIT_SEED = 42    # must match train_v3.py
SAMPLE_SEED = 42   # must match the RandomState train_v3.py samples with

# v3 feature contract — mirrors train_v3.py exactly, including order.
RAW = [
    "TransactionDT", "TransactionAmt", "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2", "dist1", "dist2",
    "P_emaildomain", "R_emaildomain",
]
MATCH = [f"M{i}" for i in range(1, 10)]
RECENCY = [f"D{i}" for i in range(1, 16)]
FEATURES = RAW + MATCH + RECENCY
CATEGORICAL = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + MATCH


def load_merged() -> pd.DataFrame:
    if not (DATA_DIR / "train_transaction.csv").exists():
        raise SystemExit(
            f"IEEE-CIS data not found in {DATA_DIR}.\n"
            "Download it from https://www.kaggle.com/competitions/ieee-fraud-detection/data\n"
            "and place train_transaction.csv and train_identity.csv there. The dataset is "
            "not redistributable, which is why it is not in this repository."
        )
    tx = pd.read_csv(DATA_DIR / "train_transaction.csv")
    idn = pd.read_csv(DATA_DIR / "train_identity.csv")
    return tx.merge(idn, on="TransactionID", how="left")


def build(df: pd.DataFrame) -> np.ndarray:
    """Replicate train_v3.py preprocessing, then take the identical background sample."""
    df = df[FEATURES + [TARGET]].copy()
    for col in CATEGORICAL:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str).fillna("unknown"))
    df = df.fillna(-999)

    X_train, _, _, _ = train_test_split(
        df[FEATURES], df[TARGET], test_size=0.2,
        random_state=SPLIT_SEED, stratify=df[TARGET],
    )
    idx = np.random.RandomState(SAMPLE_SEED).choice(
        len(X_train), size=min(N_BACKGROUND, len(X_train)), replace=False
    )
    return X_train.iloc[idx].to_numpy(dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--verify", action="store_true",
                    help="compare against the existing file instead of overwriting it")
    args = ap.parse_args()

    print("Loading IEEE-CIS data...")
    df = load_merged()
    print(f"Merged shape: {df.shape}")

    arr = build(df)
    path = MODELS_DIR / OUTPUT

    if args.verify:
        if not path.exists():
            raise SystemExit(f"{path} does not exist — run without --verify to create it.")
        existing = np.load(path)
        same = existing.shape == arr.shape and np.array_equal(existing, arr)
        print(f"{OUTPUT}: shape {arr.shape} | byte-identical: {same}")
        raise SystemExit(0 if same else 1)

    MODELS_DIR.mkdir(exist_ok=True)
    np.save(path, arr)
    print(f"Wrote {path} shape={arr.shape}")
    print("This file is gitignored — regenerate it, never commit it.")


if __name__ == "__main__":
    main()
