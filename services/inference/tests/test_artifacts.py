"""Consistency of the shipped v3 artifacts.

The serving layer builds a 39-wide vector by position. If the ONNX graph, the
LightGBM pickle, and feature_order_v3.txt ever disagree about what sits at each
index, the service will still return a confident score — silently explaining the
wrong features. That failure is invisible at runtime, so it is pinned here.

Uses only tracked artifacts; needs no dataset.
"""
import pickle
import warnings

import numpy as np
import onnxruntime as rt
import pytest

from conftest import MODELS_DIR

CATEGORICAL = {
    "ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain",
    *[f"M{i}" for i in range(1, 10)],
}


@pytest.fixture(scope="module")
def lgbm_model():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(MODELS_DIR / "txwatch_v3_lgbm.pkl", "rb") as f:
            return pickle.load(f)


@pytest.fixture(scope="module")
def onnx_session():
    return rt.InferenceSession(str(MODELS_DIR / "txwatch_v3.onnx"))


@pytest.fixture(scope="module")
def encoders():
    with open(MODELS_DIR / "encoders_v3.pkl", "rb") as f:
        return pickle.load(f)


def test_feature_manifest_is_39_features(feature_order):
    assert len(feature_order) == 39
    assert len(set(feature_order)) == 39, "duplicate feature name in manifest"


def test_onnx_input_width_matches_manifest(onnx_session, feature_order):
    shape = onnx_session.get_inputs()[0].shape
    assert shape[1] == len(feature_order), (
        f"ONNX expects {shape[1]} features, manifest declares {len(feature_order)}"
    )


def test_lgbm_feature_order_matches_manifest_exactly(lgbm_model, feature_order):
    """Order, not just count — SHAP attributions are mapped back by index."""
    assert list(lgbm_model.booster_.feature_name()) == feature_order


def test_onnx_and_lgbm_agree_on_feature_count(onnx_session, lgbm_model):
    assert onnx_session.get_inputs()[0].shape[1] == lgbm_model.n_features_


def test_encoders_cover_exactly_the_categorical_features(encoders):
    assert set(encoders.keys()) == CATEGORICAL


@pytest.mark.xfail(
    strict=True,
    reason=(
        "KNOWN GAP: ProductCD has no 'unknown' class. train_v3.py builds each "
        "vocabulary with .astype(str).fillna('unknown'), so the class only exists "
        "for columns that had nulls in training. ProductCD has zero nulls across "
        "all 590,540 rows, so an unseen product code at serving time falls through "
        "_encode_categorical's last resort — next(iter(mapping)) — and is silently "
        "encoded as 'C' (index 0). See test_encoding.py for the pinned behaviour. "
        "Fixing it means seeding the vocabulary with 'unknown' in training and "
        "retraining, which shifts the published metrics; that is a deliberate "
        "decision, not a drive-by change."
    ),
)
def test_every_encoder_has_an_unknown_class(encoders):
    """Serving maps unseen categories to 'unknown'; without it, encoding falls
    back to an arbitrary class and the score is quietly wrong."""
    missing = [feat for feat, mapping in encoders.items() if "unknown" not in mapping]
    assert missing == [], f"encoders without an 'unknown' class: {missing}"


def test_thirteen_of_fourteen_encoders_have_unknown(encoders):
    """Pins the current extent of the gap above, so it cannot silently widen."""
    without = {feat for feat, mapping in encoders.items() if "unknown" not in mapping}
    assert without == {"ProductCD"}, (
        f"expected only ProductCD to lack an 'unknown' class, got {without}"
    )


def test_encoder_indices_are_plain_ints(encoders):
    """The feature service unpickles these without sklearn, so they must be a
    plain {class: int} mapping, not sklearn LabelEncoder objects."""
    for feat, mapping in encoders.items():
        assert isinstance(mapping, dict), f"{feat} is {type(mapping).__name__}"
        for cls, idx in mapping.items():
            assert isinstance(cls, str)
            assert isinstance(idx, int)


def test_onnx_scores_a_zero_vector_into_unit_interval(onnx_session, feature_order):
    """Smoke test that the graph runs and emits a probability."""
    name = onnx_session.get_inputs()[0].name
    X = np.zeros((1, len(feature_order)), dtype=np.float32)
    preds = onnx_session.run(None, {name: X})
    score = float([p[1] for p in preds[1]][0])
    assert 0.0 <= score <= 1.0


def test_onnx_and_lgbm_produce_the_same_score(onnx_session, lgbm_model, feature_order):
    """The ONNX export must agree with the pickle it came from, or the served
    score and the SHAP explanation describe different models."""
    rng = np.random.RandomState(7)
    X = rng.rand(8, len(feature_order)).astype(np.float32) * 100

    name = onnx_session.get_inputs()[0].name
    onnx_scores = np.array(
        [p[1] for p in onnx_session.run(None, {name: X})[1]], dtype=np.float64
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lgbm_scores = lgbm_model.predict_proba(X)[:, 1]

    np.testing.assert_allclose(onnx_scores, lgbm_scores, rtol=1e-5, atol=1e-6)
