"""Sliding-window velocity counters and their eviction boundary.

VelocityStore keeps per-user Redis sorted sets scored by timestamp. Entries leave
a window two ways: evicted on write (zremrangebyscore) and excluded on read (the
zcount range). Both are exercised here, including the exact-cutoff boundary.

Timestamps are injected rather than taken from the clock, so these tests are
deterministic. fakeredis is used instead of a live server; it implements the
sorted-set range semantics the eviction depends on, including the inclusive upper
bound of zremrangebyscore. The compose smoke test covers real Redis.
"""
import fakeredis.aioredis as fakeredis
import pytest

from velocity import VELOCITY_WINDOWS, VelocityStore

T0 = 1_700_000_000.0  # fixed reference epoch
HOUR = 3600.0


@pytest.fixture
def redis_client():
    # decode_responses=False mirrors main.py, so members come back as bytes.
    return fakeredis.FakeRedis(decode_responses=False)


@pytest.fixture
def store(redis_client):
    return VelocityStore(redis_client)


# ── Recording ─────────────────────────────────────────────────────────────────

async def test_single_transaction_counts_in_every_window(store):
    await store.record_transaction("u1", "t1", 50.0, timestamp=T0)
    features = await store.get_velocity_features("u1", timestamp=T0)

    for window in VELOCITY_WINDOWS:
        assert features[f"velocity_count_{window}"] == 1


async def test_amounts_are_summed_per_window(store):
    await store.record_transaction("u1", "t1", 100.0, timestamp=T0)
    await store.record_transaction("u1", "t2", 250.50, timestamp=T0 + 60)
    features = await store.get_velocity_features("u1", timestamp=T0 + 120)

    assert features["velocity_count_1h"] == 2
    assert features["velocity_amount_1h"] == pytest.approx(350.50)


async def test_windows_are_isolated_per_user(store):
    await store.record_transaction("u1", "t1", 10.0, timestamp=T0)
    await store.record_transaction("u2", "t2", 20.0, timestamp=T0)

    u1 = await store.get_velocity_features("u1", timestamp=T0)
    u2 = await store.get_velocity_features("u2", timestamp=T0)

    assert u1["velocity_count_1h"] == 1
    assert u1["velocity_amount_1h"] == pytest.approx(10.0)
    assert u2["velocity_amount_1h"] == pytest.approx(20.0)


async def test_repeating_a_transaction_id_does_not_double_count(store):
    """The count window keys members by transaction_id, so a retry or duplicate
    delivery updates the score rather than inflating the count."""
    await store.record_transaction("u1", "t1", 10.0, timestamp=T0)
    await store.record_transaction("u1", "t1", 10.0, timestamp=T0 + 10)

    features = await store.get_velocity_features("u1", timestamp=T0 + 20)
    assert features["velocity_count_1h"] == 1


# ── Eviction ──────────────────────────────────────────────────────────────────

async def test_transaction_older_than_window_leaves_it(store):
    """Two hours later, the 1h window holds only the new transaction; the wider
    windows still hold both."""
    await store.record_transaction("u1", "old", 10.0, timestamp=T0)
    await store.record_transaction("u1", "new", 20.0, timestamp=T0 + 2 * HOUR)

    features = await store.get_velocity_features("u1", timestamp=T0 + 2 * HOUR)

    assert features["velocity_count_1h"] == 1
    assert features["velocity_count_6h"] == 2
    assert features["velocity_count_24h"] == 2


async def test_entry_exactly_one_window_old_is_evicted(store):
    """The eviction boundary is inclusive: at cutoff == score, the entry goes.

    zremrangebyscore(key, 0, cutoff) is inclusive of cutoff, so a transaction
    exactly 1h old is outside the 1h window rather than on its edge.
    """
    await store.record_transaction("u1", "boundary", 10.0, timestamp=T0)
    await store.record_transaction("u1", "trigger", 20.0, timestamp=T0 + HOUR)

    features = await store.get_velocity_features("u1", timestamp=T0 + HOUR)

    assert features["velocity_count_1h"] == 1, "entry at exactly the cutoff must be evicted"
    assert features["velocity_amount_1h"] == pytest.approx(20.0)


async def test_entry_just_inside_window_survives(store):
    """One second under the boundary is still inside the window."""
    await store.record_transaction("u1", "inside", 10.0, timestamp=T0)
    await store.record_transaction("u1", "trigger", 20.0, timestamp=T0 + HOUR - 1)

    features = await store.get_velocity_features("u1", timestamp=T0 + HOUR - 1)
    assert features["velocity_count_1h"] == 2


async def test_read_excludes_stale_entries_even_without_a_write(store):
    """Eviction normally happens on write. A user who goes quiet gets no writes,
    so the read range must exclude stale entries on its own."""
    await store.record_transaction("u1", "t1", 10.0, timestamp=T0)

    # No further writes; query two hours later.
    features = await store.get_velocity_features("u1", timestamp=T0 + 2 * HOUR)

    assert features["velocity_count_1h"] == 0
    assert features["velocity_amount_1h"] == 0.0
    assert features["velocity_count_6h"] == 1


async def test_amount_window_drops_evicted_amounts(store):
    await store.record_transaction("u1", "old", 500.0, timestamp=T0)
    await store.record_transaction("u1", "new", 25.0, timestamp=T0 + 2 * HOUR)

    features = await store.get_velocity_features("u1", timestamp=T0 + 2 * HOUR)
    assert features["velocity_amount_1h"] == pytest.approx(25.0)
    assert features["velocity_amount_6h"] == pytest.approx(525.0)


# ── Key hygiene ───────────────────────────────────────────────────────────────

async def test_keys_carry_a_ttl(store, redis_client):
    """Without an expiry, quiet users accumulate keys forever."""
    await store.record_transaction("u1", "t1", 10.0, timestamp=T0)

    for window, seconds in VELOCITY_WINDOWS.items():
        ttl = await redis_client.ttl(f"velocity:u1:count:{window}")
        assert 0 < ttl <= seconds * 2


# ── Graceful degradation ──────────────────────────────────────────────────────

async def test_reads_fall_back_to_zeros_when_redis_is_down():
    """NFR3: a velocity-store outage must not block fraud scoring."""
    class BrokenRedis:
        def pipeline(self):
            raise ConnectionError("redis is down")

    store = VelocityStore(BrokenRedis())
    features = await store.get_velocity_features("u1", timestamp=T0)

    assert features == {
        f"velocity_{kind}_{window}": zero
        for window in VELOCITY_WINDOWS
        for kind, zero in (("count", 0), ("amount", 0.0))
    }


async def test_all_expected_feature_keys_are_present(store):
    """The shape is a contract even in the empty case."""
    features = await store.get_velocity_features("u_none", timestamp=T0)

    expected = {
        f"velocity_{kind}_{window}"
        for window in VELOCITY_WINDOWS
        for kind in ("count", "amount")
    }
    assert set(features) == expected


def test_window_definitions_are_the_documented_three():
    assert VELOCITY_WINDOWS == {"1h": 3600, "6h": 21600, "24h": 86400}
