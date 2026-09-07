"""
Evaluate the trained models on a common held-out split.

Each version is scored on the SAME stratified test rows (random_state=42, the
split used in training) so the numbers are directly comparable. Each version is
reported at its own operating threshold. v3 is encoded with the saved production
encoders so its metrics match what the deployed service actually serves.

Three groups of numbers per version, because no single one of them is honest on
its own at this class balance:

  threshold-free   ROC-AUC and PR-AUC. ROC-AUC is reported for continuity with
                   the literature, but at ~3.5% fraud it is dominated by the
                   negative class and flatters every model; PR-AUC is the one to
                   read. Its floor is the prevalence, not 0.5, so the no-skill
                   baseline is printed next to it.
  BLOCK tier       precision/recall/F1 at the version's own operating threshold
                   — the transactions the system refuses outright.
  FLAG tier        capture rate at FLAG_THRESHOLD: the fraction of true fraud
                   that receives *some* intervention. Recall at the BLOCK
                   threshold understates the system, because a transaction
                   scoring 0.7 is reviewed, not ignored. Reported with the
                   flagged volume, since a capture rate quoted without its
                   review cost is the same kind of half-truth as ROC-AUC here.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import onnxruntime as rt
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
TARGET = "isFraud"

# The lower tier the service actually implements: scores at or above this are
# reviewed rather than blocked. Mirrors FLAG_THRESHOLD in
# services/inference/main.py — the two must be kept in step, or the reported
# capture rate describes a tier the deployed system does not have.
FLAG_THRESHOLD = 0.50

print("Loading data...")
tx = pd.read_csv(DATA_DIR / "train_transaction.csv")
idn = pd.read_csv(DATA_DIR / "train_identity.csv")
df = tx.merge(idn, on="TransactionID", how="left")
y = df[TARGET].values

# One split, shared across all versions (same seed/stratify as training).
idx = np.arange(len(df))
_, test_idx = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
y_test = y[test_idx]
# Constant across versions (one shared split), so the PR-AUC baseline is too.
PREVALENCE = y_test.mean()
print(f"Held-out test rows: {len(test_idx)} ({PREVALENCE:.3%} fraud)\n")


def _encode_fresh(frame, cat_cols):
    """Replicate v1/v2 training-time encoding (fresh LabelEncoder per column)."""
    out = frame.copy()
    for col in cat_cols:
        le = LabelEncoder()
        out[col] = le.fit_transform(out[col].astype(str).fillna("unknown"))
    return out.fillna(-999)


def build_v1():
    feats = ["TransactionAmt", "ProductCD", "card4", "card6", "P_emaildomain",
             "R_emaildomain", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8",
             "V1", "V2", "V3", "TransactionDT"]
    cat = ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    return _encode_fresh(df[feats], cat)[feats].astype(np.float32).values


def build_v2():
    feats = [c for c in df.columns if c not in ("isFraud", "TransactionID")]
    cat = [c for c in feats if not pd.api.types.is_numeric_dtype(df[c])]
    return _encode_fresh(df[feats], cat)[feats].astype(np.float32).values


def build_v3():
    raw = ["TransactionDT", "TransactionAmt", "ProductCD", "card1", "card2", "card3",
           "card4", "card5", "card6", "addr1", "addr2", "dist1", "dist2",
           "P_emaildomain", "R_emaildomain"]
    feats = raw + [f"M{i}" for i in range(1, 10)] + [f"D{i}" for i in range(1, 16)]
    cat = {"ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
           *[f"M{i}" for i in range(1, 10)]}
    with open(MODELS_DIR / "encoders_v3.pkl", "rb") as f:
        enc = pickle.load(f)  # {feature: {class -> index}} — the deployed encoders
    cols = {}
    for feat in feats:
        s = df[feat] if feat in df.columns else pd.Series(np.nan, index=df.index)
        if feat in cat:
            m = enc[feat]
            cols[feat] = s.map(lambda v, m=m: m.get("unknown" if pd.isna(v) else str(v),
                                                     m.get("unknown", 0)))
        else:
            cols[feat] = pd.to_numeric(s, errors="coerce").fillna(-999.0)
    return pd.DataFrame(cols)[feats].astype(np.float32).values


# (builder, operating threshold) per version
CONFIGS = {
    "v1": (build_v1, 0.83),
    "v2": (build_v2, 0.83),
    "v3": (build_v3, 0.90),
}

for version, (builder, threshold) in CONFIGS.items():
    model_path = MODELS_DIR / f"txwatch_{version}.onnx"
    if not model_path.exists():
        print(f"--- {version}: model not found, skipping ---")
        continue
    try:
        X_test = builder()[test_idx]
        sess = rt.InferenceSession(str(model_path))
        preds = sess.run(None, {sess.get_inputs()[0].name: X_test})
        y_prob = np.array([p[1] for p in preds[1]])
        y_pred = (y_prob >= threshold).astype(int)
        y_flag = (y_prob >= FLAG_THRESHOLD).astype(int)

        print(f"--- {version} ---")
        # Threshold-free. average_precision_score, not auc(recall, precision):
        # the trapezoidal reading of a PR curve interpolates between operating
        # points that no threshold produces and is optimistically biased.
        print("  ranking quality (threshold-free)")
        print(f"    ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")
        print(f"    PR-AUC:    {average_precision_score(y_test, y_prob):.4f}"
              f"   (no-skill baseline {PREVALENCE:.4f})")

        print(f"  BLOCK tier — threshold {threshold}")
        print(f"    Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
        print(f"    Recall:    {recall_score(y_test, y_pred, zero_division=0):.4f}")
        print(f"    F1:        {f1_score(y_test, y_pred, zero_division=0):.4f}")

        print(f"  FLAG tier — threshold {FLAG_THRESHOLD} (any intervention)")
        print(f"    Capture:   {recall_score(y_test, y_flag, zero_division=0):.4f}"
              f"   (true fraud receiving review or block)")
        print(f"    Precision: {precision_score(y_test, y_flag, zero_division=0):.4f}")
        print(f"    Volume:    {y_flag.mean():.3%} of transactions"
              f"   ({int(y_flag.sum())} of {len(y_flag)} to review)\n")
    except Exception as e:
        print(f"Could not evaluate {version}: {e}\n")

# v1 and v2 predate the two-tier scheme: they were trained and thresholded as
# single-cutoff blockers, and their operating threshold above (0.83) is a BLOCK
# cutoff with no review tier behind it. Their FLAG-tier rows are therefore a
# retrospective measurement — what capture rate those models *would* have
# reached had they been deployed under v3's tiering — not a property of how they
# ran. Say so wherever these numbers are quoted.
print(f"FLAG tier at {FLAG_THRESHOLD} matches the deployed v3 configuration; for v1/v2 "
      "it is retrospective (they shipped as single-cutoff blockers).")
