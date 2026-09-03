import hashlib
import time
import numpy as np
import shap


def _indices_digest(indices: np.ndarray) -> str:
    """SHA-256 of a drawn index array.

    A seed only pins the sub-sample given the same pool and numpy version. The
    digest of the indices actually drawn is what proves two runs explained
    against the same background rows.
    """
    return hashlib.sha256(np.ascontiguousarray(indices, dtype=np.int64).tobytes()).hexdigest()


class SHAPStrategyBase:
    """Base class for all SHAP strategies."""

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
        return {"class": type(self).__name__, "params": dict(getattr(self, "_params", {}))}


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
        # Seeded: the sub-sample determines the reported MAE, so an unseeded draw
        # would make the published benchmark irreproducible run to run.
        indices = np.random.RandomState(seed).choice(
            len(background_data), size=n_background, replace=False
        )
        reduced_background = background_data[indices]
        self._params = {
            "n_background": int(n_background),
            "seed": int(seed),
            "background_pool_rows": int(len(background_data)),
            "subsample_indices_sha256": _indices_digest(indices),
            "feature_perturbation": "interventional",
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
    """TreeSHAP computed only for top-k features by global importance."""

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

        # Get global feature importance to identify top-k
        sample = background_data[:importance_rows]
        sample_shap = self.explainer.shap_values(sample)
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
    """Model-agnostic KernelSHAP — slowest but framework-independent."""

    def __init__(self, predict_fn, background_data: np.ndarray, n_background: int = 50,
                 seed: int = 42, nsamples: int = 100):
        print(f"Initialising KernelSHAP with {n_background} background samples...")
        indices = np.random.RandomState(seed).choice(
            len(background_data), size=n_background, replace=False
        )
        reduced_background = background_data[indices]
        self.seed = seed
        self.nsamples = nsamples
        self._params = {
            "n_background": int(n_background),
            "seed": int(seed),
            "nsamples": int(nsamples),
            "background_pool_rows": int(len(background_data)),
            "subsample_indices_sha256": _indices_digest(indices),
        }
        self.explainer = shap.KernelExplainer(predict_fn, reduced_background)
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
            shap_values = self.explainer.shap_values(features, nsamples=self.nsamples, silent=True)
        finally:
            np.random.set_state(rng_state)
        ms = (time.perf_counter() - start) * 1000

        # KernelSHAP returns a list [class_0_shap, class_1_shap] or single array
        if isinstance(shap_values, list):
            fraud_shap = shap_values[1][0]  # fraud class
        else:
            fraud_shap = shap_values[0]     # single output

        # Verify non-zero
        print(f"  [kernel] non-zero values: {np.count_nonzero(fraud_shap)}/{len(fraud_shap)}")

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


def load_strategy(strategy_name: str, model, background_data: np.ndarray, predict_fn=None,
                  seed: int = SUBSAMPLE_SEED):
    """Factory function — loads the configured SHAP strategy.

    `seed` fixes the background sub-sample for the strategies that draw one
    (reduced_tree_*, kernel), so their reported latency/MAE is reproducible.
    """
    strategies = {
        "exact_tree": lambda: ExactTreeSHAP(model, background_data),
        "reduced_tree_50": lambda: ReducedBackgroundTreeSHAP(model, background_data, 50, seed=seed),
        "reduced_tree_100": lambda: ReducedBackgroundTreeSHAP(model, background_data, 100, seed=seed),
        "reduced_tree_200": lambda: ReducedBackgroundTreeSHAP(model, background_data, 200, seed=seed),
        "feature_sampled": lambda: FeatureSampledSHAP(model, background_data),
        "kernel": lambda: KernelSHAP(predict_fn, background_data, seed=seed),
        "async_posthoc": lambda: AsyncPostHocSHAP(model, background_data),
    }

    if strategy_name not in strategies:
        raise ValueError(f"Unknown SHAP strategy: {strategy_name}. Choose from {list(strategies.keys())}")

    return strategies[strategy_name]()
