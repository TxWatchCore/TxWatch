"""Shared fixtures for the inference sidecar test suite.

The SHAP strategy tests deliberately use a small synthetic LightGBM model rather
than the trained v3 artifact. Two reasons:

  1. They assert the strategy *interface contract* (shape, types, timing), which
     is independent of what the model learned.
  2. background_v3.npy is a sample of real IEEE-CIS rows and is therefore not in
     the repository, so a test depending on it could never run in CI.

Tests that genuinely need the shipped artifacts (test_artifacts.py) use the
tracked ONNX / pickle / feature-order files, none of which contain dataset rows.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

SERVICE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVICE_DIR.parent.parent
MODELS_DIR = REPO_ROOT / "ml" / "models"

# The service modules are flat (main.py does `from shap_strategies import ...`),
# so the service directory has to be importable.
sys.path.insert(0, str(SERVICE_DIR))


@pytest.fixture(scope="session")
def feature_order() -> list[str]:
    """The deployed feature contract, read from the tracked manifest."""
    text = (MODELS_DIR / "feature_order_v3.txt").read_text()
    return [line.strip() for line in text.splitlines() if line.strip()]


@pytest.fixture(scope="session")
def n_features(feature_order) -> int:
    return len(feature_order)


@pytest.fixture(scope="session")
def synthetic_data(n_features):
    """Deterministic synthetic feature matrix with the deployed width."""
    rng = np.random.RandomState(0)
    X = rng.rand(400, n_features).astype(np.float32)
    # A learnable signal, so the trees are not degenerate stumps.
    y = ((X[:, 0] * 2 + X[:, 1] - X[:, 2]) > 1.0).astype(int)
    assert set(np.unique(y)) == {0, 1}, "fixture must produce both classes"
    return X, y


@pytest.fixture(scope="session")
def synthetic_model(synthetic_data):
    import lightgbm as lgb

    X, y = synthetic_data
    model = lgb.LGBMClassifier(
        n_estimators=15, num_leaves=7, random_state=0, verbose=-1
    )
    model.fit(X, y)
    return model


@pytest.fixture(scope="session")
def background(synthetic_data):
    """Synthetic background. Sized >= 200 so reduced_tree_200 can subsample it."""
    X, _ = synthetic_data
    return X[:300]


@pytest.fixture(scope="session")
def predict_fn(synthetic_model):
    """Probability callable in the shape KernelSHAP expects."""
    def _predict(X):
        return synthetic_model.predict_proba(np.asarray(X, dtype=np.float32))[:, 1]
    return _predict
