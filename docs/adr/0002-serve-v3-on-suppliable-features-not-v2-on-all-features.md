# ADR-0002: Serve v3 on 39 suppliable features rather than v2 on all 432

- **Status:** Accepted
- **Anchored at:** `29cb8e4` (2026-08-24) — v3 artifacts published as the deployed model
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose; the PR-AUC
  evidence below was added when `evaluate.py` was extended on 2026-09-07

## Context

Three model versions were trained on the IEEE-CIS Fraud Detection dataset (590,540
transactions, 3.5% fraud base rate), all LightGBM with `scale_pos_weight` at the
negative/positive ratio, all exported to ONNX:

| Version | Features | ROC-AUC | Threshold | Precision | Recall |
|---|---|---|---|---|---|
| v1 | 18 curated, including obfuscated C/V columns | 0.896 | 0.83 | 0.632 | 0.449 |
| v2 | full IEEE-CIS, 432 | 0.948 | 0.83 | 0.724 | 0.598 |
| v3 | 39 real, suppliable | 0.928 | 0.90 | 0.707 | 0.347 |

Read as a leaderboard, v2 wins and the decision is obvious. It is the wrong reading. A live
payment authorisation request carries roughly 19 of v2's 432 features; the remaining 413
are Vesta's engineered aggregates, which exist in the competition CSVs and nowhere in a
real request. Scoring v2 in production means zero-padding those 413 columns, and the
padded model degrades to approximately 0.66 AUC and 5% precision. v2's 0.948 is an offline
number describing a model that cannot be served.

There is a second reason, specific to this project's subject. The sidecar's output is a
ranked list of SHAP reason codes. An explanation that cites `V258` — an unnamed,
undocumented aggregate that was zero-padded anyway — is not an explanation.

## Decision

Deploy **v3**, trained only on features the `/score` request actually supplies: raw
transaction/card/email fields, the M-match flags, and the D-recency columns. Keep v1 and
v2 in `ml/models/` as tracked artifacts and report all three on one shared held-out split
(`random_state=42`), so the comparison stays reproducible and the reason for the choice
stays visible.

## Consequences

- v3's held-out accuracy is what it delivers in production, because its feature set is
  available at serving time. This is the entire point of the decision.
- The headline offline number goes down (0.928 against v2's 0.948). Any external reading
  that ranks by offline ROC-AUC will score this project's deployed model second.
- Every SHAP explanation cites a real, present signal.
- v3's recall at its operating threshold (0.347) is low enough to look alarming in
  isolation. See [ADR-0003](0003-two-tier-decision-thresholds-in-the-inference-sidecar.md),
  which is why the FLAG tier is reported alongside it.

## Evidence

Extending `evaluate.py` to report PR-AUC — the appropriate ranking metric at 3.5%
prevalence — reordered the versions and sharpened this decision rather than weakening it:

| Version | ROC-AUC | PR-AUC | (no-skill baseline 0.0350) |
|---|---|---|---|
| v1 | 0.8963 | 0.5228 | |
| v2 | 0.9479 | **0.6933** | |
| v3 | 0.9284 | 0.5306 | |

Under PR-AUC, v3 sits essentially level with v1 and well behind v2, a gap ROC-AUC hides.
This does **not** reverse the decision, because v2's margin rests on the 413 features that
do not exist at scoring time — the padded-model figure of ~0.66 AUC is the relevant
comparison, not 0.9479. But it does mean **v3 must not be described as a detection
improvement over v2**. Its case is feature-set discipline, deployability, and explanations
that name present signals. The accuracy claim is only that v3's numbers are honest, not
that they are higher.

One consequence still to check: `build_v2` in `evaluate.py` uses every column except
`isFraud` and `TransactionID`, so part of v2's PR-AUC advantage may be feature availability
that no deployment would have. Quantifying that would strengthen this ADR further.

## References

- [README.md](../../README.md) — "Model", "Why v3, not v2?"
- [ml/training/evaluate.py](../../ml/training/evaluate.py)
- [ml/training/train_v3.py](../../ml/training/train_v3.py)
- [ADR-0003](0003-two-tier-decision-thresholds-in-the-inference-sidecar.md) — the tiering that reads v3's recall correctly
