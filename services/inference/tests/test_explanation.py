"""Reason-code construction.

build_explanation turns raw SHAP attributions into the ranked, human-readable
factors that appear in the API response and the audit trail. It is the part of
the system a domain reviewer reads, so its ranking and direction semantics need
to be exactly right.
"""
import pytest

import main


@pytest.fixture(autouse=True)
def named_features(monkeypatch):
    """build_explanation maps indices to names via a module global."""
    monkeypatch.setattr(
        main, "feature_names", ["TransactionAmt", "card1", "dist1", "D1", "M4"]
    )


def test_returns_none_when_no_shap_values():
    assert main.build_explanation(None) is None


def test_returns_none_for_empty_dict():
    assert main.build_explanation({}) is None


def test_maps_indices_to_real_feature_names():
    result = main.build_explanation({"0": 0.5, "1": -0.2})
    assert [f["feature"] for f in result["top_factors"]] == ["TransactionAmt", "card1"]


def test_ranks_by_absolute_contribution():
    """A strongly negative factor outranks a weakly positive one."""
    result = main.build_explanation({"0": 0.10, "1": -0.90, "2": 0.30})
    assert [f["feature"] for f in result["top_factors"]] == ["card1", "dist1", "TransactionAmt"]


def test_direction_reflects_sign():
    result = main.build_explanation({"0": 0.5, "1": -0.5})
    directions = {f["feature"]: f["direction"] for f in result["top_factors"]}
    assert directions["TransactionAmt"] == "increases_risk"
    assert directions["card1"] == "decreases_risk"


def test_zero_contributions_are_excluded():
    """feature_sampled zeroes non-top-k features; those carry no signal and must
    not appear as reason codes."""
    result = main.build_explanation({"0": 0.5, "1": 0.0, "2": 0.0})
    assert [f["feature"] for f in result["top_factors"]] == ["TransactionAmt"]
    assert result["num_features_considered"] == 1


def test_respects_top_k_limit():
    values = {"0": 0.5, "1": 0.4, "2": 0.3, "3": 0.2, "4": 0.1}
    result = main.build_explanation(values, top_k=2)
    assert len(result["top_factors"]) == 2
    assert [f["feature"] for f in result["top_factors"]] == ["TransactionAmt", "card1"]


def test_num_features_considered_counts_all_non_zero_not_just_returned():
    """The count documents how much signal existed, not how much was shown."""
    values = {"0": 0.5, "1": 0.4, "2": 0.3, "3": 0.2}
    result = main.build_explanation(values, top_k=2)
    assert len(result["top_factors"]) == 2
    assert result["num_features_considered"] == 4


def test_index_beyond_known_names_falls_back_to_placeholder():
    """Guards against a silent IndexError if the model widens but names lag."""
    result = main.build_explanation({"99": 0.5})
    assert result["top_factors"][0]["feature"] == "feature_99"


def test_contributions_are_rounded_for_transport():
    result = main.build_explanation({"0": 0.1234567891})
    assert result["top_factors"][0]["contribution"] == 0.123457


def test_all_zero_input_yields_no_factors():
    """async_posthoc returns all zeros on the hot path — that must produce an
    empty factor list, not a fabricated explanation."""
    result = main.build_explanation({str(i): 0.0 for i in range(5)})
    assert result["top_factors"] == []
    assert result["num_features_considered"] == 0
