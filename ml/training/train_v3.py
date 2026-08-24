"""
TxWatch v3 — production-realistic fraud model.

Trained ONLY on features that are (a) present in the IEEE-CIS training data AND
(b) actually available at inference time from the /score request. No obfuscated
Vesta C*/V* features (which cannot be supplied live), no zero-padding.

Feature groups (39 total):
  - 15 raw transaction / card / address / email fields
  - M1-M9  : match flags (billing/shipping/name matches)   [categorical T/F]
  - D1-D15 : recency timedeltas (days since prior events)   [numeric]

Saves: txwatch_v3.onnx, txwatch_v3_lgbm.pkl, encoders_v3.pkl, background_v3.npy
"""
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score, precision_score, recall_score

from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# ── Feature contract ───────────────────────────────────────────────────────────
RAW = [
    "TransactionDT", "TransactionAmt", "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2", "dist1", "dist2",
    "P_emaildomain", "R_emaildomain",
]
MATCH = [f"M{i}" for i in range(1, 10)]        # M1..M9  — categorical T/F
RECENCY = [f"D{i}" for i in range(1, 16)]      # D1..D15 — numeric timedeltas
FEATURES = RAW + MATCH + RECENCY               # 39 features, fixed order

# Categorical columns that need label encoding (must be encoded identically at serving time)
CATEGORICAL = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"] + MATCH
TARGET = "isFraud"
OPERATING_THRESHOLD = 0.90  # high-precision auto-block (see threshold analysis)

print("Loading data...")
tx = pd.read_csv(DATA_DIR / "train_transaction.csv")
idn = pd.read_csv(DATA_DIR / "train_identity.csv")
df = tx.merge(idn, on="TransactionID", how="left")
print(f"Dataset shape: {df.shape}, fraud rate: {df[TARGET].mean():.4%}")

# ── Preprocessing ────────────────────────────────────────────────────────────
print("Preprocessing...")
df = df[FEATURES + [TARGET]].copy()

encoders = {}
for col in CATEGORICAL:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str).fillna("unknown"))
    # Store a plain {class -> index} mapping (not the sklearn object) so the
    # serving layer can encode without importing sklearn.
    encoders[col] = {cls: int(i) for i, cls in enumerate(le.classes_)}

df = df.fillna(-999)

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

# ── Training ───────────────────────────────────────────────────────────────────
print("Training model...")
scale = (y_train == 0).sum() / (y_train == 1).sum()
model = lgb.LGBMClassifier(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    scale_pos_weight=scale,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)])

# ── Evaluation (honest held-out) ───────────────────────────────────────────────
print("\nEvaluating on held-out test set...")
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= OPERATING_THRESHOLD).astype(int)
print(classification_report(y_test, y_pred, target_names=["legit", "fraud"]))
print(f"ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")
print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred, zero_division=0):.4f}  (threshold={OPERATING_THRESHOLD})")

# ── Artifacts ────────────────────────────────────────────────────────────────
print("\nSaving artifacts...")
MODELS_DIR.mkdir(exist_ok=True)

initial_type = [("float_input", FloatTensorType([None, len(FEATURES)]))]
onnx_model = convert_lightgbm(model, initial_types=initial_type, target_opset=12)
with open(MODELS_DIR / "txwatch_v3.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())
print("  txwatch_v3.onnx")

with open(MODELS_DIR / "txwatch_v3_lgbm.pkl", "wb") as f:
    pickle.dump(model, f)
print("  txwatch_v3_lgbm.pkl")

with open(MODELS_DIR / "encoders_v3.pkl", "wb") as f:
    pickle.dump(encoders, f)
print("  encoders_v3.pkl")

# Background for SHAP: representative sample of encoded training rows (39-wide)
bg_idx = np.random.RandomState(42).choice(len(X_train), size=min(1000, len(X_train)), replace=False)
background = X_train.iloc[bg_idx].to_numpy(dtype=np.float32)
np.save(MODELS_DIR / "background_v3.npy", background)
print(f"  background_v3.npy  shape={background.shape}")

# Feature order manifest — the serving layer must build vectors in THIS order
with open(MODELS_DIR / "feature_order_v3.txt", "w") as f:
    f.write("\n".join(FEATURES) + "\n")
print("  feature_order_v3.txt")

print("\nDone.")
