"""SHAP strategy interface contract.

Eight strategy configurations are compared against each other in the thesis,
which is only meaningful if they are actually interchangeable. Every one must
return one attribution per model feature plus a timing figure, in the same
shape, so the sidecar can swap them via SHAP_STRATEGY without any other code
changing — and every one must attribute the same output space, or the errors
between them are arithmetic on incompatible units.

These tests assert those two contracts, not accuracy. Accuracy versus exact
TreeSHAP is what fidelity.py measures.
"""
import numpy as np
import pytest

from shap_strategies import RAW_MARGIN, load_strategy, to_raw_margin

ALL_STRATEGIES = [
    "exact_tree",
    "reduced_tree_50",
    "reduced_tree_100",
    "reduced_tree_200",
    "feature_sampled",
    "kernel_200",
    "kernel_500",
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


def test_compute_background_returns_values_only_not_a_timing_pair(make_strategy, one_row):
    """Unlike compute(), the deferred call returns attributions and nothing else.

    main.py used to unpack it as `values, ms = compute_background(...)`, which
    raised on every deferred explanation — so async_posthoc never produced one.
    The timing now comes from the lag recorder, which times the whole
    dispatch-to-completion interval rather than the call alone.
    """
    result = make_strategy("async_posthoc").compute_background(one_row)
    assert isinstance(result, dict) and not isinstance(result, tuple)


def test_feature_sampled_zeroes_all_but_top_k(make_strategy, one_row):
    """feature_sampled trades coverage for speed by keeping only top-k features."""
    strategy = make_strategy("feature_sampled")
    values, _ = strategy.compute(one_row)
    non_zero = [k for k, v in values.items() if v != 0.0]
    assert len(non_zero) <= strategy.top_k


# ── Output space ──────────────────────────────────────────────────────────────
# The correctness item this suite exists to protect. TreeSHAP's native output for
# a LightGBM binary classifier is the raw margin (log-odds); KernelSHAP explains
# whatever its prediction function returns. Wrapped around predict_proba it
# explained probability, so every error metric between kernel and tree was
# differencing log-odds attributions against probability attributions — numbers
# of the same shape in incompatible units.

@pytest.mark.parametrize("name", ALL_STRATEGIES)
def test_every_strategy_declares_the_same_output_space(make_strategy, name):
    assert make_strategy(name).config()["output_space"] == RAW_MARGIN


def test_raw_margin_wrapper_reproduces_the_models_raw_score(synthetic_model, synthetic_data):
    """logit(P(fraud)) is the raw margin for a binary LightGBM model.

    Pinning it against the model's own raw_score output is what lets KernelSHAP
    stay model-agnostic — pointed at the served probability endpoint — while
    still explaining the space TreeSHAP explains.
    """
    X, _ = synthetic_data

    def predict_proba(A):
        return synthetic_model.predict_proba(np.asarray(A, dtype=np.float32))[:, 1]

    wrapped = to_raw_margin(predict_proba)(X[:25])
    expected = synthetic_model.predict(X[:25], raw_score=True)
    assert np.allclose(wrapped, expected, atol=1e-9)


def test_raw_margin_wrapper_survives_saturated_probabilities():
    """A probability of exactly 0 or 1 must clip, not produce infinity."""
    values = to_raw_margin(lambda A: np.array([0.0, 1.0, 0.5]))(np.zeros((3, 2)))
    assert np.all(np.isfinite(values))
    assert values[0] < 0 < values[1] and values[2] == pytest.approx(0.0)


@pytest.mark.parametrize("name", ["exact_tree", "kernel_200", "kernel_500"])
def test_attributions_reconstruct_the_raw_margin_not_the_probability(
        make_strategy, synthetic_model, one_row, name):
    """The additivity check, and the regression test for the space bug.

    sum(attributions) + expected_value must equal the model's raw margin. Before
    the fix the kernel strategies satisfied this against the *probability*
    instead, which is what made their error against TreeSHAP meaningless.
    """
    strategy = make_strategy(name)
    values, _ = strategy.compute(one_row)
    base = float(np.ravel(strategy.explainer.expected_value)[-1])
    reconstructed = sum(values.values()) + base

    margin = float(synthetic_model.predict(one_row, raw_score=True)[0])
    probability = float(synthetic_model.predict_proba(one_row)[0, 1])

    assert reconstructed == pytest.approx(margin, abs=1e-4)
    assert reconstructed != pytest.approx(probability, abs=1e-2), (
        f"{name} appears to explain probability space, not log-odds"
    )


# ── Pinned KernelSHAP configuration ───────────────────────────────────────────

@pytest.mark.parametrize("name, nsamples", [("kernel_200", 200), ("kernel_500", 500)])
def test_kernel_configs_pin_nsamples_and_record_the_cost(make_strategy, name, nsamples):
    """nsamples is the knob that trades kernel accuracy for time, so it is named.

    Recording the evaluation count matters for run planning: it is the number
    that turns "kernel is slow" into an hours estimate before an overnight run
    is committed to.
    """
    params = make_strategy(name).config()["params"]
    assert params["nsamples"] == nsamples
    assert params["model_evaluations_per_transaction"] == nsamples * params["background_k"]


@pytest.mark.parametrize("name", ["kernel_200", "kernel_500"])
def test_kernel_records_the_background_it_explained_against(make_strategy, name):
    params = make_strategy(name).config()["params"]
    assert params["background_summary"] == "subsample"
    assert params["background_k"] == 100
    assert len(params["background_indices_sha256"]) == 64
    assert params["prediction_transform"].startswith("logit(")


@pytest.mark.parametrize("name", ["kernel_200", "kernel_500"])
def test_kernel_explains_every_feature_not_a_sparse_subset(make_strategy, one_row, name):
    """shap's l1_reg default returns 10 of 39 attributions and zeroes the rest.

    That is a different estimand from dense exact TreeSHAP, not an approximation
    of it: the zeroed features match no direction, so sign agreement collapses
    and the strategy is scored for sparsity it was never asked for. l1_reg is
    pinned to 0.0 and recorded.
    """
    strategy = make_strategy(name)
    assert strategy.config()["params"]["l1_reg"] == 0.0
    values, _ = strategy.compute(one_row)
    non_zero = sum(1 for v in values.values() if v != 0.0)
    assert non_zero > 10, (
        f"{name} returned only {non_zero} non-zero attributions, which is the "
        "signature of l1_reg feature selection"
    )


def test_kernel_configs_differ_only_in_nsamples(make_strategy):
    """Otherwise the pair measures two changes at once and neither is isolated."""
    a = make_strategy("kernel_200").config()["params"]
    b = make_strategy("kernel_500").config()["params"]
    differing = {k for k in a.keys() | b.keys()
                 if a.get(k) != b.get(k)}
    assert differing == {"nsamples", "model_evaluations_per_transaction"}


def test_kmeans_background_is_available_and_flags_its_caveat(synthetic_model, background,
                                                             predict_fn):
    """Offered because it is the library's standard advice, defaulted off because
    a centroid of label-encoded category codes is not a realisable transaction."""
    from shap_strategies import summarize_background

    _, params = summarize_background(background, 10, method="kmeans")
    assert params["background_summary"] == "kmeans"
    assert params["background_k"] == 10
    assert "categoricals" in params["background_caveat"]


def test_unknown_background_summary_is_rejected(background):
    from shap_strategies import summarize_background

    with pytest.raises(ValueError, match="unknown background summary"):
        summarize_background(background, 10, method="pca")


# ── Registry ──────────────────────────────────────────────────────────────────

def test_kernel_strategies_require_a_prediction_function(synthetic_model, background):
    """Without one there is no raw-margin view to explain, so fail at construction.

    KernelExplainer evaluates the function while computing its expected value, so
    the failure lands at load time rather than on the first explained
    transaction — which is where a missing dependency should surface.
    """
    with pytest.raises(ValueError, match="needs predict_fn"):
        load_strategy("kernel_200", model=synthetic_model, background_data=background,
                      predict_fn=None)


def test_unknown_strategy_is_rejected(synthetic_model, background):
    with pytest.raises(ValueError, match="Unknown SHAP strategy"):
        load_strategy("does_not_exist", model=synthetic_model, background_data=background)


def test_registry_matches_benchmarked_strategies():
    """The strategy configurations the thesis compares must be the ones that exist."""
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
