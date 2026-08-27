"""The 39-feature serving contract.

The feature service builds a positional vector and the inference sidecar feeds it
straight into ONNX. Nothing at runtime validates that position i means the same
feature on both sides — a reordering would produce confident, wrong scores with
plausible-looking SHAP explanations. feature_order_v3.txt is the single source of
truth, so these tests assert the service agrees with it exactly.
"""
import main


def test_feature_order_matches_the_shipped_manifest(feature_order):
    """Order, element by element — not just membership."""
    assert main.FEATURE_ORDER == feature_order


def test_manifest_declares_39_features(feature_order):
    assert len(feature_order) == 39


def test_vector_length_matches_manifest(minimal_request, feature_order):
    vector = main.build_feature_vector(minimal_request)
    assert len(vector) == len(feature_order)


def test_vector_length_is_stable_when_optional_fields_are_absent(minimal_request):
    """No padding, no truncation: absent optional fields still occupy their slot."""
    assert len(main.build_feature_vector(minimal_request)) == 39

    minimal_request.m1 = "T"
    minimal_request.d1 = 5.0
    assert len(main.build_feature_vector(minimal_request)) == 39


def test_feature_groups_compose_the_full_contract():
    """The 15 + 9 + 15 decomposition the thesis describes."""
    assert len(main.RAW_FEATURES) == 15
    assert len(main.MATCH_FEATURES) == 9
    assert len(main.RECENCY_FEATURES) == 15
    assert main.FEATURE_ORDER == main.RAW_FEATURES + main.MATCH_FEATURES + main.RECENCY_FEATURES


def test_no_duplicate_features():
    assert len(set(main.FEATURE_ORDER)) == len(main.FEATURE_ORDER)


def test_categorical_set_is_a_subset_of_the_contract():
    assert main.CATEGORICAL.issubset(set(main.FEATURE_ORDER))


def test_categorical_set_matches_the_shipped_encoders(real_encoders):
    """Every categorical the service encodes must have a trained vocabulary, and
    every trained vocabulary must be used."""
    assert main.CATEGORICAL == set(real_encoders.keys())


def test_every_vector_element_is_a_float(minimal_request):
    vector = main.build_feature_vector(minimal_request)
    assert all(isinstance(v, float) for v in vector)


def test_categorical_slots_hold_encoded_indices(minimal_request, real_encoders):
    """Categorical positions must carry the trained index, not a raw string."""
    vector = main.build_feature_vector(minimal_request)
    for feature in main.CATEGORICAL:
        value = vector[main.FEATURE_ORDER.index(feature)]
        valid = {float(i) for i in real_encoders[feature].values()}
        assert value in valid, f"{feature} encoded to {value}, not a trained index"


def test_vector_is_reproducible_for_identical_input(minimal_request):
    """No hidden state or ordering nondeterminism between calls."""
    assert main.build_feature_vector(minimal_request) == main.build_feature_vector(minimal_request)


def test_changing_one_field_changes_exactly_one_slot(minimal_request):
    """Guards against a mapping bug that writes a value into the wrong position."""
    before = main.build_feature_vector(minimal_request)
    minimal_request.card1 = 4321.0
    after = main.build_feature_vector(minimal_request)

    differing = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
    assert differing == [main.FEATURE_ORDER.index("card1")]
