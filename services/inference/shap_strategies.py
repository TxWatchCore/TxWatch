"""SHAP strategies for the v3 model, all explaining one output space.

**Every strategy here attributes the model's RAW MARGIN (log-odds), not its
probability.** That is TreeSHAP's native space for a LightGBM binary classifier:
`sum(shap_values) + expected_value` reconstructs the raw margin, and applying a
sigmoid to it gives the risk score the decision policy thresholds on.

The alignment matters because SHAP values from different output spaces are not
comparable and differ by roughly the slope of the sigmoid at the prediction.
KernelSHAP is model-agnostic — it explains whatever its prediction function
returns — so wrapping it around a `predict_proba` would have it explain
probability while every tree strategy explains log-odds, making any error metric
between them meaningless. `load_strategy` therefore hands the kernel strategies a
log-odds view of the prediction function (see `to_raw_margin`), and every
strategy states its space in `config()["output_space"]` so an analysis can refuse
to compare across spaces rather than silently doing it.
"""
import hashlib
import time
import numpy as np
import shap

# The one output space every strategy in this module attributes.
RAW_MARGIN = "raw_margin_log_odds"

# Clip applied before the logit, so a saturated probability cannot become an
# infinite raw margin. float32 ONNX output saturates well before this bound.
LOGIT_EPS = 1e-9


def _indices_digest(indices: np.ndarray) -> str:
    """SHA-256 of a drawn index array.

    A seed only pins the sub-sample given the same pool and numpy version. The
    digest of the indices actually drawn is what proves two runs explained
    against the same background rows.
    """
    return hashlib.sha256(np.ascontiguousarray(indices, dtype=np.int64).tobytes()).hexdigest()


def to_raw_margin(predict_proba_fn, eps: float = LOGIT_EPS):
    """Turn a P(fraud) prediction function into a raw-margin (log-odds) one.

    For a binary LightGBM model the raw margin is exactly `logit(p)` — verified
    against `model.predict(X, raw_score=True)` to within float32 precision — so
    this keeps KernelSHAP model-agnostic and pointed at the served ONNX artifact
    while still explaining the space TreeSHAP explains.
    """
    def _raw_margin(X):
        p = np.clip(np.asarray(predict_proba_fn(X), dtype=np.float64), eps, 1.0 - eps)
        return np.log(p / (1.0 - p))

    return _raw_margin


def summarize_background(background_data: np.ndarray, k: int, method: str = "subsample",
                         seed: int = 42):
    """Reduce a background pool to k reference points, describing what it did.

    Two methods, both recorded:

    - "subsample" (default): a seeded draw of k real rows. Every reference point
      is a transaction that actually occurred, and it is the same construction
      the tree strategies' Independent masker uses — so background stops being a
      confound when kernel and tree results are compared.
    - "kmeans": shap.kmeans centroids, the library's standard advice. Cheaper per
      evaluation at the same k, but 14 of these 39 features are label-encoded
      categoricals, and the centroid of category codes 3 and 8 is 5.5 — a value
      no transaction can have. Available and recorded, not the default, for that
      reason.
    """
    if method == "subsample":
        indices = np.random.RandomState(seed).choice(len(background_data), size=k,
                                                     replace=False)
        return background_data[indices], {
            "background_summary": "subsample",
            "background_k": int(k),
            "background_pool_rows": int(len(background_data)),
            "background_seed": int(seed),
            "background_indices_sha256": _indices_digest(indices),
        }
    if method == "kmeans":
        summary = shap.kmeans(background_data, k)
        return summary, {
            "background_summary": "kmeans",
            "background_k": int(k),
            "background_pool_rows": int(len(background_data)),
            "background_centroids_sha256": hashlib.sha256(
                np.ascontiguousarray(summary.data, dtype=np.float64).tobytes()).hexdigest(),
            "background_caveat": "centroids of label-encoded categoricals are not "
                                 "realisable feature values",
        }
    raise ValueError(f"unknown background summary method: {method!r}. "
                     "Choose 'subsample' or 'kmeans'.")


class SHAPStrategyBase:
    """Base class for all SHAP strategies."""

    # Overridden nowhere at present: every strategy attributes the raw margin,
    # and a strategy that did not would have to say so here.
    output_space = RAW_MARGIN

    def compute(self, features: np.ndarray) -> tuple[dict, float]:
        """
        Returns:
            - shap_values: dict of feature_index -> shap_value
            - computation_ms: time taken in milliseconds
        """
        raise NotImplementedError

    def config(self) -> dict:
        """Resolved parameters of this instance, for a run manifest.

        Read off the instance rather than restated by the caller, so a manifest
        cannot claim a configuration the strategy did not actually run under.
        """
        return {
            "class": type(self).__name__,
            # Stated per strategy, so a fidelity metric can verify two sets of
            # attributions live in the same space before differencing them.
            "output_space": self.output_space,
            "params": dict(getattr(self, "_params", {})),
        }


class ExactTreeSHAP(SHAPStrategyBase):
    """Exact TreeSHAP with full background dataset (ground truth)."""

    def __init__(self, model, background_data: np.ndarray, max_background_samples: int = 1000):
        print(f"Initialising ExactTreeSHAP with {len(background_data)} background samples...")
        self._params = {
            "background_pool_rows": int(len(background_data)),
            "max_background_samples": int(max_background_samples),
            "feature_perturbation": "interventional",
        }
        self.explainer = shap.TreeExplainer(
            model,
            data=shap.maskers.Independent(background_data, max_samples=max_background_samples),
            feature_perturbation="interventional"
        )
        print("ExactTreeSHAP ready.")

    def compute(self, features: np.ndarray) -> tuple[dict, float]:
        start = time.perf_counter()
        shap_values = self.explainer.shap_values(features)
        ms = (time.perf_counter() - start) * 1000

        # shap_values is list [legit_shap, fraud_shap] — take fraud class
        fraud_shap = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
        return {str(i): float(v) for i, v in enumerate(fraud_shap)}, round(ms, 3)


class ReducedBackgroundTreeSHAP(SHAPStrategyBase):
    """TreeSHAP with sub-sampled background dataset."""

    def __init__(self, model, background_data: np.ndarray, n_background: int, seed: int = 42):
        print(f"Initialising ReducedBackgroundTreeSHAP with {n_background} background samples...")
        # Seeded, and drawn through the same helper the kernel strategies use, so
        # "which background rows did this explain against?" is answered the same
        # way for every strategy that reduces one. An unseeded draw would make
        # the reported fidelity unrepeatable run to run.
        reduced_background, background_params = summarize_background(
            background_data, n_background, method="subsample", seed=seed)
        self._params = {
            "n_background": int(n_background),
            "seed": int(seed),
            "feature_perturbation": "interventional",
            **background_params,
        }
        self.explainer = shap.TreeExplainer(
            model,
            data=shap.maskers.Independent(reduced_background, max_samples=n_background),
            feature_perturbation="interventional"
        )
        print(f"ReducedBackgroundTreeSHAP ({n_background}) ready.")

    def compute(self, features: np.ndarray) -> tuple[dict, float]:
        start = time.perf_counter()
        shap_values = self.explainer.shap_values(features)
        ms = (time.perf_counter() - start) * 1000
        fraud_shap = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
        return {str(i): float(v) for i, v in enumerate(fraud_shap)}, round(ms, 3)


class FeatureSampledSHAP(SHAPStrategyBase):
    """TreeSHAP reported only for the top-k features by global importance.

    **This strategy cannot be faster than exact_tree, by construction.** top-k is
    a reporting reduction applied to a finished explanation: `compute` runs the
    full interventional TreeSHAP and then overwrites the non-top-k entries with
    zero. Interventional TreeSHAP costs roughly 60 microseconds per background
    row per transaction and the number of features *reported* is not a term in
    that cost — measured latency is flat in top_k (60.4 ms at top_k=1 versus
    64.2 ms at top_k=39, i.e. noise) and linear in background rows (1.9 ms at 25
    rows rising to 60.4 ms at 1000). The strategy is retained as the measured
    demonstration of that: a reduction in what an explanation *reports* buys
    nothing unless it also reduces what the explainer *computes*.
    """

    def __init__(self, model, background_data: np.ndarray, top_k: int = 20,
                 importance_rows: int = 100, max_background_samples: int = 1000):
        print(f"Initialising FeatureSampledSHAP with top {top_k} features...")
        self.explainer = shap.TreeExplainer(
            model,
            data=shap.maskers.Independent(background_data, max_samples=max_background_samples),
            feature_perturbation="interventional"
        )
        self.top_k = top_k
        self.n_features = background_data.shape[1]

        # Global importance is used only to RANK features, and a ranking does not
        # need the interventional estimand. Ranking against the 1000-row masker
        # cost 6.3s of construction; the background-free path-dependent explainer
        # takes 0.39s and selects a bit-identical top-20 set. The explainer used
        # on the hot path above is unchanged, so this affects init time only.
        ranker = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
        sample_shap = ranker.shap_values(background_data[:importance_rows])
        sample_fraud = sample_shap[1] if isinstance(sample_shap, list) else sample_shap
        mean_abs = np.abs(sample_fraud).mean(axis=0)
        self.top_indices = set(np.argsort(mean_abs)[-top_k:].tolist())
        # Which features survive is a result of this init, not a knob — but it
        # determines every attribution the strategy emits, so it is recorded.
        self._params = {
            "top_k": int(top_k),
            "importance_rows": int(importance_rows),
            "max_background_samples": int(max_background_samples),
            "background_pool_rows": int(len(background_data)),
            "top_indices": sorted(int(i) for i in self.top_indices),
            "feature_perturbation": "interventional",
            # The ranking estimand differs from the explaining one, and only the
            # ranking is affected — worth stating so the difference is not
            # mistaken for the attributions having changed.
            "importance_ranking_perturbation": "tree_path_dependent",
            # Profiled, not asserted: top-k is applied after the full
            # explanation, so it reduces the report and not the work.
            "top_k_is_post_hoc_mask": True,
        }
        print(f"FeatureSampledSHAP ready. Top {top_k} features identified.")

    def compute(self, features: np.ndarray) -> tuple[dict, float]:
        start = time.perf_counter()
        shap_values = self.explainer.shap_values(features)
        ms = (time.perf_counter() - start) * 1000
        fraud_shap = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]

        # Zero out non-top-k features
        result = {
            str(i): float(v) if i in self.top_indices else 0.0
            for i, v in enumerate(fraud_shap)
        }
        return result, round(ms, 3)


class KernelSHAP(SHAPStrategyBase):
    """Model-agnostic KernelSHAP against a summarised background.

    Two things are pinned here rather than left to the caller, because both
    change the numbers and neither has a defensible default:

    - `nsamples`, the number of coalitions sampled per transaction. Registered as
      two named configurations (kernel_200, kernel_500) so the accuracy/latency
      trade-off is a measured curve rather than one arbitrary point.
    - the background, reduced to `background_k` reference points by
      `summarize_background` and recorded with its digest.

    `predict_fn` must return the RAW MARGIN, not a probability. `load_strategy`
    guarantees that; constructing this class directly does not.
    """

    def __init__(self, predict_fn, background_data: np.ndarray, background_k: int = 100,
                 seed: int = 42, nsamples: int = 200, background_summary: str = "subsample",
                 l1_reg: float | str = 0.0):
        print(f"Initialising KernelSHAP (nsamples={nsamples}, background_k={background_k}, "
              f"{background_summary}, l1_reg={l1_reg})...")
        summary, background_params = summarize_background(background_data, background_k,
                                                          method=background_summary, seed=seed)
        self.seed = seed
        self.nsamples = nsamples
        # shap 0.52 defaults l1_reg to "num_features(10)", which silently returns a
        # SPARSE explanation: 10 of 39 features get a value and the other 29 are
        # exactly zero. Against dense exact TreeSHAP that is not an approximation
        # error, it is a different estimand, and it flattered nothing — measured
        # on one transaction, the default cost relative MAE 0.41 vs 0.16 dense,
        # Spearman 0.69 vs 0.95 and sign agreement 0.26 vs 0.92, because a zeroed
        # attribution matches no direction. Pinned to 0.0 (no feature selection)
        # so every strategy explains all 39 features, as the interface requires.
        self.l1_reg = l1_reg
        self._params = {
            "nsamples": int(nsamples),
            "seed": int(seed),
            "l1_reg": l1_reg,
            # Total model evaluations per transaction, which is what actually
            # determines the runtime budget for a full run.
            "model_evaluations_per_transaction": int(nsamples) * int(background_k),
            "prediction_transform": "logit(clip(p, eps, 1-eps))",
            "logit_eps": LOGIT_EPS,
            **background_params,
        }
        self.explainer = shap.KernelExplainer(predict_fn, summary)
        print("KernelSHAP ready.")

    def compute(self, features: np.ndarray) -> tuple[dict, float]:
        start = time.perf_counter()
        # KernelExplainer draws its coalition sample from numpy's GLOBAL RNG, so
        # seeding the background alone leaves results irreproducible. Seed around
        # the call and restore the previous state, so the benchmark is repeatable
        # without the strategy silently reseeding the process it runs inside.
        rng_state = np.random.get_state()
        np.random.seed(self.seed)
        try:
            shap_values = self.explainer.shap_values(features, nsamples=self.nsamples,
                                                     l1_reg=self.l1_reg, silent=True)
        finally:
            np.random.set_state(rng_state)
        ms = (time.perf_counter() - start) * 1000

        # A raw-margin prediction function is single-output, so KernelExplainer
        # returns one array. The list form only appears for multi-output
        # functions such as predict_proba, which this strategy must not be given.
        fraud_shap = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]

        return {str(i): float(v) for i, v in enumerate(fraud_shap)}, round(ms, 3)


class AsyncPostHocSHAP(SHAPStrategyBase):
    """
    Returns zero SHAP values immediately.
    Actual computation is dispatched as a FastAPI background task.
    """

    def __init__(self, model, background_data: np.ndarray, background_rows: int = 100):
        print("Initialising AsyncPostHocSHAP...")
        self._params = {
            "background_rows": int(background_rows),
            "max_background_samples": int(background_rows),
            "background_pool_rows": int(len(background_data)),
            "feature_perturbation": "interventional",
            # The hot path returns zeros by design; the real values come from
            # compute_background() after the response is sent.
            "defers_to_background_task": True,
        }
        self.explainer = shap.TreeExplainer(
            model,
            data=shap.maskers.Independent(background_data[:background_rows],
                                          max_samples=background_rows),
            feature_perturbation="interventional"
        )
        print("AsyncPostHocSHAP ready.")

    def compute(self, features: np.ndarray) -> tuple[dict, float]:
        # Returns immediately — no SHAP on hot path
        n_features = features.shape[1]
        return {str(i): 0.0 for i in range(n_features)}, 0.0

    def compute_background(self, features: np.ndarray) -> dict:
        """Called from FastAPI BackgroundTasks after response is sent."""
        shap_values = self.explainer.shap_values(features)
        fraud_shap = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
        return {str(i): float(v) for i, v in enumerate(fraud_shap)}


SUBSAMPLE_SEED = 42  # default; the seed actually used is recorded in each run manifest

# Reference points KernelSHAP explains against. Fixed across both kernel configs
# so nsamples is the only thing that varies between them.
KERNEL_BACKGROUND_K = 100


def load_strategy(strategy_name: str, model, background_data: np.ndarray, predict_fn=None,
                  seed: int = SUBSAMPLE_SEED, background_summary: str = "subsample"):
    """Factory function — loads the configured SHAP strategy.

    `seed` fixes the background sub-sample for the strategies that draw one
    (reduced_tree_*, kernel_*), so their reported latency and fidelity are
    reproducible.

    `predict_fn` is expected to return P(fraud) — the same callable the sidecar
    already has. The kernel strategies are handed `to_raw_margin(predict_fn)`
    rather than `predict_fn` itself, so that every strategy this factory returns
    attributes the model's raw margin. Doing it here rather than at each call
    site means no caller can accidentally compare probability-space attributions
    against log-odds ones.
    """
    if predict_fn is not None:
        raw_margin_fn = to_raw_margin(predict_fn)
    else:
        # Only the kernel strategies need it; the tree strategies read the model
        # directly. Fail at construction rather than deep inside SHAP.
        def raw_margin_fn(_X):
            raise ValueError(f"{strategy_name} needs predict_fn to build a raw-margin "
                             "prediction function; none was supplied")

    strategies = {
        "exact_tree": lambda: ExactTreeSHAP(model, background_data),
        "reduced_tree_50": lambda: ReducedBackgroundTreeSHAP(model, background_data, 50, seed=seed),
        "reduced_tree_100": lambda: ReducedBackgroundTreeSHAP(model, background_data, 100, seed=seed),
        "reduced_tree_200": lambda: ReducedBackgroundTreeSHAP(model, background_data, 200, seed=seed),
        "feature_sampled": lambda: FeatureSampledSHAP(model, background_data),
        "kernel_200": lambda: KernelSHAP(raw_margin_fn, background_data, nsamples=200,
                                         background_k=KERNEL_BACKGROUND_K, seed=seed,
                                         background_summary=background_summary),
        "kernel_500": lambda: KernelSHAP(raw_margin_fn, background_data, nsamples=500,
                                         background_k=KERNEL_BACKGROUND_K, seed=seed,
                                         background_summary=background_summary),
        "async_posthoc": lambda: AsyncPostHocSHAP(model, background_data),
    }

    if strategy_name not in strategies:
        raise ValueError(f"Unknown SHAP strategy: {strategy_name}. Choose from {list(strategies.keys())}")

    return strategies[strategy_name]()
