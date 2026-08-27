"""Decision tier boundaries.

The thesis quotes a three-tier policy: BLOCK at >= 0.90, FLAG in 0.50-0.90,
APPROVE below 0.50. What that leaves unsaid is which side of each boundary the
edge value lands on, and that is exactly what a reviewer will ask. These tests
pin it down: both boundaries are inclusive at the lower edge of the higher tier.

Thresholds are passed explicitly rather than read from the environment, so the
suite tests the documented policy and not whatever a local .env happens to say.
"""
import pytest

from main import classify

BLOCK_AT = 0.90
FLAG_AT = 0.50


def decide(score: float) -> str:
    return classify(score, block_at=BLOCK_AT, flag_at=FLAG_AT)


# ── The two boundaries, exactly ───────────────────────────────────────────────

def test_exactly_block_threshold_blocks():
    """0.90 is inclusive: a score of exactly the threshold BLOCKs, not FLAGs."""
    assert decide(0.90) == "BLOCK"


def test_exactly_flag_threshold_flags():
    """0.50 is inclusive: a score of exactly the threshold FLAGs, not APPROVEs."""
    assert decide(0.50) == "FLAG"


def test_just_below_block_threshold_flags():
    assert decide(0.8999999) == "FLAG"


def test_just_below_flag_threshold_approves():
    assert decide(0.4999999) == "APPROVE"


# ── Tier coverage ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, "APPROVE"),
        (0.25, "APPROVE"),
        (0.4999, "APPROVE"),
        (0.50, "FLAG"),
        (0.75, "FLAG"),
        (0.8999, "FLAG"),
        (0.90, "BLOCK"),
        (0.99, "BLOCK"),
        (1.0, "BLOCK"),
    ],
)
def test_tier_assignment(score, expected):
    assert decide(score) == expected


def test_every_tier_is_reachable():
    """A policy with an unreachable tier would be a silent misconfiguration."""
    assert {decide(0.1), decide(0.7), decide(0.95)} == {"APPROVE", "FLAG", "BLOCK"}


def test_decision_is_monotonic_in_risk():
    """Risk ordering must never invert: higher score can only mean same or stricter."""
    severity = {"APPROVE": 0, "FLAG": 1, "BLOCK": 2}
    scores = [i / 200 for i in range(201)]
    tiers = [severity[decide(s)] for s in scores]
    assert tiers == sorted(tiers)


# ── Configuration invariants ──────────────────────────────────────────────────

def test_service_defaults_order_thresholds_correctly():
    """FLAG band must sit strictly below BLOCK, or the FLAG tier vanishes."""
    import main

    assert main.FLAG_THRESHOLD < main.THRESHOLD, (
        "FLAG_THRESHOLD >= THRESHOLD would collapse the review band"
    )


def test_scores_outside_unit_interval_still_classify():
    """Defensive: ONNX float rounding can emit marginally out-of-range values."""
    assert decide(1.0000001) == "BLOCK"
    assert decide(-0.0000001) == "APPROVE"
