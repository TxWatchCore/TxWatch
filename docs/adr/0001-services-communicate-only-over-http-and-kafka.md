# ADR-0001: Services communicate only over HTTP and Kafka, with no shared Python package

- **Status:** Accepted
- **Anchored at:** `52e01bf` (2026-02-16), reshaped by `29cb8e4` (2026-08-24)
- **Recorded:** 2026-09-07 — retrospective, extracted from README prose

## Context

TxWatch is five components: gateway, feature assembly, inference, decision, audit. All
five are Python, all five need the same notions of a transaction and a decision, and the
obvious economy is a shared `txwatch_common` package holding the dataclasses, the feature
order, and the encoders.

That economy has a cost that only shows up later. A shared package makes the components
deploy as a unit: bumping `scikit-learn` for the feature service also bumps it inside the
inference sidecar, where the v3 LightGBM pickle was written by an exact version and will
not load under another. It also makes the boundaries untestable — a function call across a
module boundary cannot drop a message, time out, or arrive twice, so integration bugs that
a real deployment will hit are invisible in the test suite.

## Decision

Each service is a standalone FastAPI application with its own virtualenv and its own
exactly pinned `requirements.txt`. They are wired together **only** over HTTP and Kafka.
There is no shared Python package, and duplicated notions (the feature order, the encoders)
are duplicated deliberately, with tests asserting the copies agree rather than a single
import making them agree by construction.

Each service also has its own test suite in its own environment. There is no shared test
environment, which matches how the components are deployed.

## Consequences

- Dependency pins are per-service, so `scikit-learn` can be held at 1.8.0 in `ml/` and
  `services/inference/` for the v3 pickle without constraining the feature service.
- Duplication is real and must be policed by tests, not by the type system. The feature
  vector's length and order are pinned against `feature_order_v3.txt`, and artifact
  consistency is asserted across the ONNX width, the LightGBM feature order and the
  manifest.
- The service boundaries are exercisable: CI runs a compose-based smoke test driving one
  transaction through feature → inference → Kafka → audit → PostgreSQL.
- Setup is more tedious than a monorepo with one virtualenv — three shells and three
  `pip install` steps to run the stack locally. This is the main cost, and it lands on
  anyone reproducing the work.
- Compose publishes deliberately non-default ports (Redis 6380, PostgreSQL 5433) so the
  stack does not collide with local installs; `b08f58d` fixed the service defaults that
  still pointed at the standard ones.

## References

- [README.md](../../README.md) — "Services"
- [docker-compose.yml](../../docker-compose.yml)
- [services/feature/tests/test_feature_vector.py](../../services/feature/tests/test_feature_vector.py)
- [services/inference/tests/test_artifacts.py](../../services/inference/tests/test_artifacts.py)
