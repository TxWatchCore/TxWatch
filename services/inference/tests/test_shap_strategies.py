"""SHAP strategy interface contract.

Seven strategies are benchmarked against each other in the thesis, which is only
meaningful if they are actually interchangeable. Every strategy must return one
attribution per model feature plus a timing figure, in the same shape, so the
sidecar can swap them via SHAP_STRATEGY without any other code changing.

These tests assert that contract, not accuracy. Accuracy versus exact TreeSHAP is
what benchmark.py measures.
"""
import numpy as np
import pytest

from shap_strategies import load_strategy

ALL_STRATEGIES = [
    "exact_tree",
    "reduced_tree_50",
    "reduced_tree_100",
    "reduced_tree_200",
    "feature_sampled",
    "kernel",
    "async_posthoc",
]

# Strategies that deliberately return zeros on the hot path.
DEFERRED = {"async_posthoc"}


@pytest.fixture(scope="module")
def _cache():
    return {}


@pytest.fixture
def make_strategy(_cache, synthetic_model, background, predict_fn):
    """Build (and memoise) a strategy — explainer construction is expensive."""
    def _make(name):
        if name not in _cache:
            _cache[name] = load_strategy(
                name,
                model=synthetic_model,
                background_data=background,
                predict_fn=predict_fn,
            )
        return _cache[name]
    return _make


@pytest.fixture
def one_row(synthetic_data):
    X, _ = synthetic_data
    return X[:1]


# ── The contract ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", ALL_STRATEGIES)
def test_returns_values_and_timing(make_strategy, one_row, name):
    result = make_strategy(name).compute(one_row)
    assert isinstance(result, tuple) and len(result) == 2, (
        f"{name}.compute must return (shap_values, milliseconds)"
    )


@pytest.mark.parametrize("name", ALL_STRATEGIES)
def test_returns_one_attribution_per_feature(make_strategy, one_row, name, n_features):
    """39 features in, 39 attributions out — for every strategy."""
    values, _ = make_strategy(name).compute(one_row)
    assert isinstance(values, dict)
    assert len(values) == n_features, (
        f"{name} returned {len(values)} attributions, expected {n_features}"
    )


@pytest.mark.parametrize("name", ALL_STRATEGIES)
def test_keys_are_contiguous_feature_indices(make_strategy, one_row, name, n_features):
    """Keys index into the feature vector, so main.py can map them to real names."""
    values, _ = make_strategy(name).compute(one_row)
    assert set(values.keys()) == {str(i) for i in range(n_features)}


@pytest.mark.parametrize("name", ALL_STRATEGIES)
def test_attributions_are_finite_floats(make_strategy, one_row, name):
    """NaN or inf would serialise to invalid JSON and poison the audit trail."""
    values, _ = make_strategy(name).compute(one_row)
    for key, value in values.items():
        assert isinstance(value, float), f"{name}[{key}] is {type(value).__name__}"
        assert np.isfinite(value), f"{name}[{key}] is not finite: {value}"


@pytest.mark.parametrize("name", ALL_STRATEGIES)
def test_timing_is_non_negative_float(make_strategy, one_row, name):
    _, ms = make_strategy(name).compute(one_row)
    assert isinstance(ms, float)
    assert ms >= 0.0


# ── Strategy-specific behaviour ───────────────────────────────────────────────

@pytest.mark.parametrize("name", [s for s in ALL_STRATEGIES if s not in DEFERRED])
def test_hot_path_strategies_actually_explain(make_strategy, one_row, name):
    """A strategy returning all zeros explains nothing — only async_posthoc may."""
    values, _ = make_strategy(name).compute(one_row)
    assert any(v != 0.0 for v in values.values()), f"{name} returned all zeros"


def test_async_posthoc_defers_with_zeros(make_strategy, one_row, n_features):
    """Documented trade-off: no SHAP on the hot path, so zeros and 0ms."""
    values, ms = make_strategy("async_posthoc").compute(one_row)
    assert all(v == 0.0 for v in values.values())
    assert ms == 0.0
    assert len(values) == n_features


def test_async_posthoc_computes_real_values_in_background(make_strategy, one_row, n_features):
    """The deferred work must still produce a full, real attribution set."""
    values = make_strategy("async_posthoc").compute_background(one_row)
    assert len(values) == n_features
    assert any(v != 0.0 for v in values.values())


def test_feature_sampled_zeroes_all_but_top_k(make_strategy, one_row):
    """feature_sampled trades coverage for speed by keeping only top-k features."""
    strategy = make_strategy("feature_sampled")
    values, _ = strategy.compute(one_row)
    non_zero = [k for k, v in values.items() if v != 0.0]
    assert len(non_zero) <= strategy.top_k


# ── Registry ──────────────────────────────────────────────────────────────────

def test_unknown_strategy_is_rejected(synthetic_model, background):
    with pytest.raises(ValueError, match="Unknown SHAP strategy"):
        load_strategy("does_not_exist", model=synthetic_model, background_data=background)


def test_registry_matches_benchmarked_strategies():
    """The seven strategies the thesis compares must be the seven that exist."""
    import ast
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "benchmark.py").read_text()
    tree = ast.parse(source)
    benchmarked = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            getattr(t, "id", None) == "STRATEGIES" for t in node.targets
        ):
            benchmarked = [el.value for el in node.value.elts]
    assert benchmarked is not None, "could not find STRATEGIES in benchmark.py"
    assert sorted(benchmarked) == sorted(ALL_STRATEGIES)
