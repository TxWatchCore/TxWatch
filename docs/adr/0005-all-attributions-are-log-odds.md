# ADR-0005: Every SHAP strategy attributes the raw margin (log-odds), never the probability

- **Status:** Accepted
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

TreeSHAP's native output for a LightGBM binary classifier is the raw margin:
`sum(attributions) + expected_value` reconstructs it, and a sigmoid over that gives the
risk score the decision policy thresholds on. KernelSHAP is model-agnostic and explains
whatever its prediction function returns — and it was wrapped around `predict_proba`.

So the tree strategies explained log-odds while the kernel strategies explained
probability, and every error metric computed between them was a subtraction across
incompatible units. The two spaces differ by roughly the slope of the sigmoid at the
prediction, so probability-space attributions are simply *smaller numbers*.

This is the worst possible kind of bug, because it does not look like one. Attributions
from the two spaces have the same shape, the same sign pattern, and the same top features;
both look entirely plausible. Its only visible symptom was a flattering conclusion:
`kernel` appeared to have the lowest error of any strategy, on a scale where its values
were smaller by construction.

## Decision

**One output space for every strategy: the raw margin (log-odds).**

- `load_strategy` hands the kernel strategies `logit(p)` rather than `p`. This keeps
  KernelSHAP genuinely model-agnostic and pointed at the served ONNX artifact, while
  explaining the space TreeSHAP explains. The wrapper is verified equal to LightGBM's own
  `raw_score` output to within float32 precision.
- Every strategy declares its space in `config()["output_space"]`.
- The benchmark harness refuses to run a set of strategies that disagree.
- `fidelity.check_same_space()` refuses to compute metrics for a recorded run that
  predates the alignment, rather than scoring it and producing a number.

## Consequences

- **An MAE in these units is not an error in risk score.** It is an error in log-odds,
  which is why *relative* MAE — normalised by the mean absolute exact attribution for that
  transaction — is the headline fidelity metric rather than raw MAE.
- The previously published conclusion that `kernel` was the least accurate strategy was an
  artefact. Between this and [ADR-0006](0006-kernelshap-configuration-is-pinned.md),
  `kernel_500` moves to 0.140 relative MAE, competitive with `reduced_tree_100`.
- Older recorded runs are not merely suspect, they are unscorable: they cannot be
  re-analysed, only re-measured. `--allow-no-fidelity` exists as the explicit recorded
  waiver for handling them, so a run's invalidity is stated rather than inferred.
- The declaration-and-refusal machinery is load-bearing and permanent. A future strategy
  that quietly explains probability would be caught at run time rather than in the results.

## References

- [services/inference/shap_strategies.py](../../services/inference/shap_strategies.py) — `load_strategy`, `config()`
- [services/inference/fidelity.py](../../services/inference/fidelity.py) — `check_same_space`
- [services/inference/tests/test_shap_strategies.py](../../services/inference/tests/test_shap_strategies.py) — output-space suite
- [README.md](../../README.md) — "Output space: all attributions are log-odds"
