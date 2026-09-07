"""Fidelity metrics against exact TreeSHAP.

Every case here is hand-computed on a tiny vector and the expected value is
worked out in the docstring or a comment, so a failure says which metric is
wrong rather than that two implementations disagree. Nothing here needs the
model, the dataset or a benchmark run.
"""
import pytest

import fidelity
from exact_cache import ExactShapCache


# ── MAE and relative MAE ──────────────────────────────────────────────────────

def test_identical_explanations_have_zero_error():
    exact = [1.0, -2.0, 0.5]
    result = fidelity.compare(exact, exact)
    assert result["mae"] == 0.0
    assert result["relative_mae"] == 0.0
    assert result["top5_overlap"] == 1.0
    assert result["sign_agreement"] == 1.0


def test_mae_is_the_mean_absolute_deviation():
    """|1-1| + |0-(-2)| + |1.5-0.5| = 0 + 2 + 1 = 3, over 3 features = 1.0."""
    result = fidelity.compare([1.0, 0.0, 1.5], [1.0, -2.0, 0.5])
    assert result["mae"] == pytest.approx(1.0)


def test_relative_mae_divides_by_the_mean_absolute_exact_value():
    """mean|exact| = (1 + 2 + 0.5)/3 = 1.1667; MAE 1.0 → 1.0/1.1667 = 0.857."""
    result = fidelity.compare([1.0, 0.0, 1.5], [1.0, -2.0, 0.5])
    assert result["mean_abs_exact"] == pytest.approx(3.5 / 3)
    assert result["relative_mae"] == pytest.approx(1.0 / (3.5 / 3))


def test_relative_mae_makes_two_scales_comparable():
    """The point of the metric: 10% off is 10% off at any magnitude.

    Absolute MAE calls the second transaction 100x worse; relative MAE calls
    them equally good, which is the honest reading when the second transaction's
    explanation is simply 100x larger.
    """
    small = fidelity.compare([0.11, -0.09], [0.10, -0.10])
    large = fidelity.compare([11.0, -9.0], [10.0, -10.0])
    assert large["mae"] == pytest.approx(100 * small["mae"])
    assert large["relative_mae"] == pytest.approx(small["relative_mae"])


def test_relative_mae_is_undefined_against_an_all_zero_explanation():
    """No exact signal means nothing to be relatively wrong about."""
    result = fidelity.compare([0.1, -0.2], [0.0, 0.0])
    assert result["mae"] == pytest.approx(0.15)
    assert result["relative_mae"] is None


# ── Top-k overlap ─────────────────────────────────────────────────────────────

def test_top5_overlap_counts_shared_members_not_shared_order():
    """Exact top-5 by |value| is features 0-4; approx has them in a different
    order but the same set, so overlap is 5/5."""
    exact = [10.0, 9.0, 8.0, 7.0, 6.0, 0.1, 0.2, 0.3]
    approx = [6.0, 7.0, 8.0, 9.0, 10.0, 0.1, 0.2, 0.3]
    assert fidelity.compare(approx, exact)["top5_overlap"] == 1.0


def test_top5_overlap_is_a_fraction_of_five():
    """Exact top-5 = {0,1,2,3,4}. Approx promotes 5 and 6 over 3 and 4, so the
    intersection is {0,1,2} → 3/5."""
    exact = [10.0, 9.0, 8.0, 7.0, 6.0, 0.1, 0.2]
    approx = [10.0, 9.0, 8.0, 0.0, 0.0, 7.0, 6.0]
    assert fidelity.compare(approx, exact)["top5_overlap"] == pytest.approx(0.6)


def test_top5_overlap_ranks_by_magnitude_ignoring_sign():
    """A strategy that gets the size right and the direction wrong still puts the
    same features in front of the analyst — which sign agreement then penalises
    separately.

    mean|exact| = 12.35/6 = 2.058, so epsilon = 0.0206 and all six features
    clear it. The first three have flipped signs and the last three match, so
    sign agreement is 3/6 while top-5 overlap is untouched at 1.0.
    """
    exact = [5.0, -4.0, 3.0, 0.1, 0.2, 0.05]
    approx = [-5.0, 4.0, -3.0, 0.1, 0.2, 0.05]
    result = fidelity.compare(approx, exact)
    assert result["top5_overlap"] == 1.0
    assert result["sign_features_compared"] == 6
    assert result["sign_agreement"] == pytest.approx(0.5)


def test_top5_overlap_handles_fewer_than_five_features():
    """Three features, so k collapses to 3 and a perfect match is still 1.0."""
    assert fidelity.top_k_overlap([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 1.0


def test_zeroed_features_fall_out_of_the_top_k():
    """This is exactly feature_sampled's behaviour: it zeroes all but its top-k,
    so any exact top-5 feature outside that set is lost.

    Exact's top 5 are features 0-4. The approximation drops 0 and 1, so its own
    top 5 is {2,3,4,6,7} and the intersection is {2,3,4} → 3/5.
    """
    exact = [10.0, 9.0, 8.0, 7.0, 6.0, 1.0, 2.0, 3.0]
    approx = [0.0, 0.0, 8.0, 7.0, 6.0, 1.0, 2.0, 3.0]
    assert fidelity.compare(approx, exact)["top5_overlap"] == pytest.approx(0.6)


# ── Spearman over magnitudes ──────────────────────────────────────────────────

def test_spearman_is_one_for_a_preserved_magnitude_ranking():
    """Magnitudes 1,2,3,4 vs 10,20,30,40 — same order, so rho = 1."""
    assert fidelity.spearman_rho([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) == \
        pytest.approx(1.0)


def test_spearman_is_minus_one_for_a_reversed_ranking():
    assert fidelity.spearman_rho([1.0, 2.0, 3.0, 4.0], [40.0, 30.0, 20.0, 10.0]) == \
        pytest.approx(-1.0)


def test_spearman_handles_ties_by_averaging_ranks():
    """a = [1,1,2] → ranks [1.5, 1.5, 3]; b = [5,5,9] → ranks [1.5, 1.5, 3]. rho = 1."""
    assert fidelity.spearman_rho([1.0, 1.0, 2.0], [5.0, 5.0, 9.0]) == pytest.approx(1.0)


def test_spearman_matches_a_hand_computed_value():
    """a ranks [1,2,3,4], b ranks [1,2,4,3]. With n=4, one adjacent swap gives
    rho = 1 - 6*sum(d^2)/(n(n^2-1)) = 1 - 6*2/60 = 0.8."""
    assert fidelity.spearman_rho([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 4.0, 3.0]) == \
        pytest.approx(0.8)


def test_spearman_is_undefined_for_a_constant_vector():
    """Zero rank variance: the correlation does not exist, and reporting 0 would
    read as "unrelated" instead of "unanswerable"."""
    assert fidelity.spearman_rho([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None


def test_compare_correlates_magnitudes_not_signed_values():
    """The documented choice. Signed values here are perfectly anti-correlated
    (rho = -1) while their magnitudes are identical (rho = +1); the metric
    reports the magnitude answer because reason codes are ranked by |value|."""
    exact = [1.0, 2.0, 3.0, 4.0]
    approx = [-1.0, -2.0, -3.0, -4.0]
    assert fidelity.compare(approx, exact)["spearman_abs"] == pytest.approx(1.0)


# ── Sign agreement ────────────────────────────────────────────────────────────

def test_sign_agreement_is_the_fraction_of_matching_directions():
    """exact = [2, -2, 2, -2], approx flips the last one → 3/4."""
    result = fidelity.compare([2.0, -2.0, 2.0, 2.0], [2.0, -2.0, 2.0, -2.0])
    assert result["sign_agreement"] == pytest.approx(0.75)
    assert result["sign_features_compared"] == 4


def test_sign_agreement_ignores_features_below_epsilon():
    """mean|exact| = (10 + 10 + 0.001 + 0.001)/4 = 5.0005, so epsilon at 1% is
    0.05: the two near-zero features are excluded and their flipped signs do not
    count against the approximation. Only the two large features are compared,
    and both match → 1.0 over 2 features.
    """
    exact = [10.0, -10.0, 0.001, -0.001]
    approx = [9.5, -9.8, -0.002, 0.002]
    result = fidelity.compare(approx, exact)
    assert result["sign_features_compared"] == 2
    assert result["sign_agreement"] == pytest.approx(1.0)
    assert result["sign_epsilon"] == pytest.approx(0.01 * (20.002 / 4))


def test_without_the_epsilon_the_same_case_looks_half_wrong():
    """Demonstrates why the restriction exists: the identical approximation
    scores 0.5 when noise-level features are allowed to vote."""
    exact = [10.0, -10.0, 0.001, -0.001]
    approx = [9.5, -9.8, -0.002, 0.002]
    result = fidelity.compare(approx, exact, epsilon=0.0)
    assert result["sign_features_compared"] == 4
    assert result["sign_agreement"] == pytest.approx(0.5)


def test_sign_agreement_is_undefined_when_nothing_clears_epsilon():
    agreement, n_compared, _ = fidelity.sign_agreement([0.0, 0.0], [0.0, 0.0])
    assert agreement is None and n_compared == 0


def test_epsilon_can_be_given_absolutely():
    """exact = [1, 2, 3]; epsilon 1.5 keeps features 1 and 2, both matching."""
    agreement, n_compared, used = fidelity.sign_agreement(
        [-1.0, 2.0, 3.0], [1.0, 2.0, 3.0], epsilon=1.5)
    assert (agreement, n_compared, used) == (1.0, 2, 1.5)


def test_a_zeroed_attribution_counts_as_a_sign_mismatch():
    """np.sign(0) is 0, which matches no direction — so a strategy that drops a
    feature is marked wrong on it rather than credited."""
    agreement, n_compared, _ = fidelity.sign_agreement([0.0, 2.0], [1.0, 2.0],
                                                       epsilon=0.5)
    assert n_compared == 2 and agreement == pytest.approx(0.5)


# ── Input handling ────────────────────────────────────────────────────────────

def test_accepts_index_keyed_dicts_as_the_strategies_emit_them():
    values = {"0": 1.0, "1": -2.0, "2": 0.5}
    assert fidelity.compare(values, values)["mae"] == 0.0


def test_dict_and_list_forms_agree():
    exact_list = [1.0, -2.0, 0.5]
    exact_dict = {"0": 1.0, "1": -2.0, "2": 0.5}
    approx = [1.0, 0.0, 1.5]
    assert fidelity.compare(approx, exact_dict)["mae"] == \
        fidelity.compare(approx, exact_list)["mae"]


def test_dict_ordering_follows_the_feature_index_not_insertion():
    """A dict built out of order must still map onto the right features."""
    scrambled = {"2": 0.5, "0": 1.0, "1": -2.0}
    assert fidelity.as_vector(scrambled).tolist() == [1.0, -2.0, 0.5]


def test_mismatched_widths_are_rejected():
    with pytest.raises(ValueError, match="differ in width"):
        fidelity.compare([1.0, 2.0], [1.0, 2.0, 3.0])


def test_empty_vectors_are_rejected():
    with pytest.raises(ValueError, match="empty"):
        fidelity.compare([], [])


# ── Output-space guard ────────────────────────────────────────────────────────

def test_matching_output_spaces_are_accepted():
    manifest = {"strategies": {"exact_tree": {"output_space": "raw_margin_log_odds"},
                               "kernel_200": {"output_space": "raw_margin_log_odds"}}}
    assert fidelity.check_same_space(manifest) == "raw_margin_log_odds"


def test_mixed_output_spaces_are_refused():
    """The bug this guard exists for: log-odds attributions differenced against
    probability ones produce a plausible-looking, meaningless number."""
    manifest = {"strategies": {"exact_tree": {"output_space": "raw_margin_log_odds"},
                               "kernel_200": {"output_space": "probability"}}}
    with pytest.raises(ValueError, match="different output spaces"):
        fidelity.check_same_space(manifest)


def test_a_run_predating_the_alignment_is_refused():
    """Old runs declare no space, so their kernel numbers cannot be trusted."""
    with pytest.raises(ValueError, match="predates output-space alignment"):
        fidelity.check_same_space({"strategies": {"exact_tree": {"class": "ExactTreeSHAP"}}})


def test_the_guard_can_be_narrowed_to_the_strategies_being_compared():
    manifest = {"strategies": {"exact_tree": {"output_space": "raw_margin_log_odds"},
                               "legacy": {"output_space": "probability"}}}
    assert fidelity.check_same_space(manifest, strategies=["exact_tree"]) == \
        "raw_margin_log_odds"


# ── Ground-truth cache ────────────────────────────────────────────────────────

def test_cache_round_trips_a_vector(tmp_path):
    cache = ExactShapCache(tmp_path / "c.parquet", "modelhash", "raw_margin_log_odds")
    cache.put(12345, [1.0, -2.0, 0.5], "run-a")
    cache.save()

    reopened = ExactShapCache(tmp_path / "c.parquet", "modelhash", "raw_margin_log_odds")
    assert 12345 in reopened
    assert reopened.get(12345) == [1.0, -2.0, 0.5]


def test_cache_misses_for_a_different_model(tmp_path):
    """Ground truth belongs to a model. Retrain and every entry must miss rather
    than silently redefine what "exact" means."""
    cache = ExactShapCache(tmp_path / "c.parquet", "model-a", "raw_margin_log_odds")
    cache.put(1, [1.0, 2.0], "run-a")
    cache.save()

    other = ExactShapCache(tmp_path / "c.parquet", "model-b", "raw_margin_log_odds")
    assert 1 not in other and len(other) == 0


def test_saving_preserves_another_models_entries(tmp_path):
    path = tmp_path / "c.parquet"
    first = ExactShapCache(path, "model-a", "raw_margin_log_odds")
    first.put(1, [1.0, 2.0], "run-a")
    first.save()

    second = ExactShapCache(path, "model-b", "raw_margin_log_odds")
    second.put(1, [9.0, 9.0], "run-b")
    second.save()

    assert ExactShapCache(path, "model-a", "raw_margin_log_odds").get(1) == [1.0, 2.0]
    assert ExactShapCache(path, "model-b", "raw_margin_log_odds").get(1) == [9.0, 9.0]


def test_cache_refuses_to_mix_output_spaces(tmp_path):
    path = tmp_path / "c.parquet"
    cache = ExactShapCache(path, "model-a", "raw_margin_log_odds")
    cache.put(1, [1.0, 2.0], "run-a")
    cache.save()

    with pytest.raises(ValueError, match="rather than mixing output spaces"):
        ExactShapCache(path, "model-a", "probability")


def test_get_or_compute_computes_once_then_caches(tmp_path):
    cache = ExactShapCache(tmp_path / "c.parquet", "model-a", "raw_margin_log_odds")
    calls = []

    def explain(features):
        calls.append(features)
        return {"0": 1.0, "1": -2.0}

    first = cache.get_or_compute(7, "features", explain)
    second = cache.get_or_compute(7, "features", explain)
    assert first == second == [1.0, -2.0]
    assert len(calls) == 1, "exact TreeSHAP must not be recomputed for a cached tx"


def test_cache_populates_from_a_runs_exact_records(tmp_path):
    """The normal path: the run already computed exact TreeSHAP, so reuse those
    vectors instead of recomputing them."""
    import pyarrow as pa

    import benchmark

    rows = [
        {"strategy": "exact_tree", "tx_id": 1, "shap_values": [1.0, 2.0], "error": None},
        {"strategy": "exact_tree", "tx_id": 2, "shap_values": [3.0, 4.0], "error": None},
        {"strategy": "kernel_200", "tx_id": 3, "shap_values": [5.0, 6.0], "error": None},
        {"strategy": "exact_tree", "tx_id": 4, "shap_values": None, "error": "boom"},
    ]
    batch = {field.name: [row.get(field.name) for row in rows]
             for field in benchmark.RECORD_SCHEMA}
    table = pa.table(batch, schema=benchmark.RECORD_SCHEMA)

    cache = ExactShapCache(tmp_path / "c.parquet", "model-a", "raw_margin_log_odds")
    added = cache.update_from_records(table, run_id="run-a")
    assert added == 2, "only successful exact_tree rows are ground truth"
    assert cache.get(1) == [1.0, 2.0] and 3 not in cache and 4 not in cache


def test_existing_entries_are_not_overwritten_by_a_later_run(tmp_path):
    """Exact TreeSHAP is deterministic, so a second vector for the same
    transaction and model should be identical — and if it is not, the first one
    recorded stays authoritative rather than being silently replaced."""
    import pyarrow as pa

    import benchmark

    cache = ExactShapCache(tmp_path / "c.parquet", "model-a", "raw_margin_log_odds")
    cache.put(1, [1.0, 2.0], "run-a")

    rows = [{"strategy": "exact_tree", "tx_id": 1, "shap_values": [9.9, 9.9],
             "error": None}]
    batch = {field.name: [row.get(field.name) for row in rows]
             for field in benchmark.RECORD_SCHEMA}
    added = cache.update_from_records(pa.table(batch, schema=benchmark.RECORD_SCHEMA),
                                      run_id="run-b")
    assert added == 0
    assert cache.get(1) == [1.0, 2.0]
