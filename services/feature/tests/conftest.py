"""Shared fixtures for the feature service test suite.

These tests load the real tracked encoders (ml/models/encoders_v3.pkl) rather
than synthetic ones, because the encoding contract between training and serving
is precisely what is worth testing. That file is a plain {class: index} mapping
and contains no dataset rows, so it is safe to ship and usable in CI.
"""
import pickle
import sys
from pathlib import Path

import pytest

SERVICE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = SERVICE_DIR.parent.parent
MODELS_DIR = REPO_ROOT / "ml" / "models"

# main.py does `from velocity import VelocityStore`, so the service dir must be
# importable as a flat module namespace.
sys.path.insert(0, str(SERVICE_DIR))


@pytest.fixture(scope="session")
def real_encoders() -> dict:
    with open(MODELS_DIR / "encoders_v3.pkl", "rb") as f:
        return pickle.load(f)


@pytest.fixture(scope="session")
def feature_order() -> list[str]:
    text = (MODELS_DIR / "feature_order_v3.txt").read_text()
    return [line.strip() for line in text.splitlines() if line.strip()]


@pytest.fixture(autouse=True)
def loaded_encoders(monkeypatch, real_encoders):
    """_encode_categorical reads a module global that the lifespan normally fills."""
    import main

    monkeypatch.setattr(main, "encoders", real_encoders)
    return real_encoders


@pytest.fixture
def minimal_request():
    """A TransactionRequest with only the required fields set.

    Every optional field (M1-M9, D1-D15) is left absent, which is the realistic
    case for a live payment request and exercises the missing-value path.
    """
    import main

    return main.TransactionRequest(
        transaction_id="txn_test_001",
        user_id="user_001",
        amount=99.99,
        product_cd="W",
        card4="visa",
        card6="debit",
        p_emaildomain="gmail.com",
        r_emaildomain="gmail.com",
        transaction_dt=86400.0,
        card1=1234.0,
        card2=321.0,
        card3=150.0,
        card5=226.0,
        addr1=299.0,
        addr2=87.0,
        dist1=10.0,
        dist2=20.0,
    )
