# TxWatch ML

This directory contains all model training and evaluation code.
The services consume the deployed artifact: `models/txwatch_v3.onnx` (plus
`txwatch_v3_lgbm.pkl` for SHAP, `encoders_v3.pkl`, and `background_v3.npy`).

## Dataset
IEEE-CIS Fraud Detection (Kaggle)
Download from: https://www.kaggle.com/competitions/ieee-fraud-detection/data
Place `train_transaction.csv` and `train_identity.csv` in `data/`.

`data/` is gitignored and stays that way: Kaggle's competition rules prohibit
redistributing the dataset, so it can never be committed here. You need it only
to retrain or re-evaluate — the tracked artifacts in `models/` are enough to run
the services.

## Setup
Python 3.13 (see ../.python-version). All dependencies are pinned exactly.

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

## Training
python training/train.py        # v1 — curated 18 features
python training/train_full.py   # v2 — full 432 features
python training/train_v3.py     # v3 — deployed 39-feature model

## Evaluation (deployed v3, held-out test)
Dataset:             IEEE-CIS Fraud Detection (590,540 transactions, 3.5% fraud rate)
Features:            39 (real, available at inference time)
ROC-AUC:             0.928
Operating threshold: 0.90
Precision at 0.90:   0.71
Recall at 0.90:      0.35
