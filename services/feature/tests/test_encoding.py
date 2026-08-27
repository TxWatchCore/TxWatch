"""Categorical encoding and the missing-value sentinel.

Training label-encodes categoricals and fills missing numerics with -999. Serving
must reproduce both exactly: an encoding mismatch shifts every downstream score
without raising anything.
"""
import pytest

import main


# ── Known values encode to their trained index ────────────────────────────────

def test_known_category_encodes_to_trained_index(real_encoders):
    expected = real_encoders["card4"]["visa"]
    assert main._encode_categorical("card4", "visa") == float(expected)


def test_encoding_returns_a_float(real_encoders):
    """The vector is float32; an int here would still work but is not the contract."""
    assert isinstance(main._encode_categorical("card4", "visa"), float)


def test_match_flag_true_false_encode_distinctly():
    t = main._encode_categorical("M1", "T")
    f = main._encode_categorical("M1", "F")
    assert t != f


# ── Unseen values fall back to 'unknown' ──────────────────────────────────────

@pytest.mark.parametrize("feature", ["card4", "card6", "P_emaildomain", "R_emaildomain"])
def test_unseen_value_falls_back_to_unknown(feature, real_encoders):
    """A card brand or email domain the model never saw must map to 'unknown',
    not to an arbitrary neighbouring class."""
    assert "unknown" in real_encoders[feature]
    result = main._encode_categorical(feature, "definitely-not-in-training-data")
    assert result == float(real_encoders[feature]["unknown"])


@pytest.mark.parametrize("feature", ["card4", "card6", "P_emaildomain", "R_emaildomain"])
def test_none_falls_back_to_unknown(feature, real_encoders):
    """An absent optional field is semantically unknown, not an empty string."""
    assert main._encode_categorical(feature, None) == float(real_encoders[feature]["unknown"])


@pytest.mark.parametrize("feature", [f"M{i}" for i in range(1, 10)])
def test_absent_match_flag_falls_back_to_unknown(feature, real_encoders):
    """M1-M9 are optional in the request; absence must be a real class."""
    assert main._encode_categorical(feature, None) == float(real_encoders[feature]["unknown"])


def test_numeric_lookalike_is_encoded_as_a_string(real_encoders):
    """Values arrive as strings from JSON; encoding must stringify consistently."""
    mapping = real_encoders["card4"]
    # 12345 is not a card brand, so it must land on 'unknown' rather than raising.
    assert main._encode_categorical("card4", 12345) == float(mapping["unknown"])


# ── The ProductCD gap, pinned ─────────────────────────────────────────────────

def test_unseen_product_cd_silently_encodes_as_first_class(real_encoders):
    """KNOWN GAP, pinned deliberately.

    ProductCD has no 'unknown' class (it had zero nulls in training), so
    _encode_categorical's last resort — next(iter(mapping)) — applies. That means
    an unrecognised product code is scored as if it were 'C'.

    This test documents real behaviour rather than desired behaviour. When the
    encoders are rebuilt with a seeded 'unknown' class, this test should be
    replaced by the parametrised fallback test above, and the xfail in
    ../../inference/tests/test_artifacts.py removed.
    """
    mapping = real_encoders["ProductCD"]
    assert "unknown" not in mapping

    result = main._encode_categorical("ProductCD", "NOT_A_REAL_PRODUCT")
    first_class = next(iter(mapping))

    assert result == float(mapping[first_class])
    assert first_class == "C", "fallback target changed — vocabulary order shifted"
    assert result == 0.0


# ── The -999 sentinel ─────────────────────────────────────────────────────────

def test_absent_numeric_uses_sentinel(minimal_request):
    """D1-D15 are optional; absent ones must be -999, matching training's fillna."""
    vector = main.build_feature_vector(minimal_request)
    order = main.FEATURE_ORDER
    for name in [f"D{i}" for i in range(1, 16)]:
        assert vector[order.index(name)] == main.MISSING


def test_sentinel_value_is_negative_999():
    """Pinned because training used df.fillna(-999); any drift silently changes
    what the model reads as 'missing'."""
    assert main.MISSING == -999.0


def test_present_numeric_is_passed_through_unchanged(minimal_request):
    vector = main.build_feature_vector(minimal_request)
    order = main.FEATURE_ORDER
    assert vector[order.index("TransactionAmt")] == pytest.approx(99.99)
    assert vector[order.index("card1")] == pytest.approx(1234.0)
    assert vector[order.index("dist1")] == pytest.approx(10.0)


def test_explicit_zero_is_not_treated_as_missing(minimal_request):
    """0.0 is a legitimate value for a recency delta and must survive as 0.0,
    not be coerced to the sentinel."""
    minimal_request.d1 = 0.0
    vector = main.build_feature_vector(minimal_request)
    assert vector[main.FEATURE_ORDER.index("D1")] == 0.0


def test_caller_supplied_sentinel_is_preserved(minimal_request):
    """demo_v3.py sends -999 explicitly for unavailable fields; that must be
    indistinguishable from absence, as training cannot tell them apart either."""
    minimal_request.dist2 = -999.0
    vector = main.build_feature_vector(minimal_request)
    assert vector[main.FEATURE_ORDER.index("dist2")] == -999.0


def test_no_value_is_ever_none_or_nan(minimal_request):
    """ONNX would reject a None and silently propagate a NaN score."""
    import math

    vector = main.build_feature_vector(minimal_request)
    assert all(v is not None for v in vector)
    assert not any(math.isnan(v) for v in vector)
