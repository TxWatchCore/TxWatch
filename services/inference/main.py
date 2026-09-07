import os
import time
import numpy as np
import onnxruntime as rt

import pickle
# Imported for its side effect: txwatch_v3_lgbm.pkl unpickles into an
# LGBMClassifier, so a missing lightgbm must fail here with a clear ImportError
# rather than deep inside pickle.load at startup.
import lightgbm as lgb  # noqa: F401

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel
from dotenv import load_dotenv
from contextlib import asynccontextmanager
from typing import Optional

from async_lag import AsyncLagRecorder, Dispatch
from shap_strategies import load_strategy

load_dotenv()

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH = os.getenv("MODEL_PATH", "../../ml/models/txwatch_v3.onnx")
LGBM_PATH = os.getenv("LGBM_PATH", "../../ml/models/txwatch_v3_lgbm.pkl")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v3")
# Decision thresholds (v3, chosen for high-precision auto-block on the held-out set):
#   BLOCK  >= 0.90  -> precision 0.71, recall 0.35  (593 false blocks vs 1799 at 0.83)
#   FLAG   0.50-0.90 -> routed to manual review
#   APPROVE < 0.50
THRESHOLD = float(os.getenv("THRESHOLD", "0.90"))
FLAG_THRESHOLD = float(os.getenv("FLAG_THRESHOLD", "0.50"))
SHAP_STRATEGY = os.getenv("SHAP_STRATEGY", "exact_tree")
BACKGROUND_PATH = os.getenv("BACKGROUND_PATH", "../../ml/models/background_v3.npy")

# ── Config (cont.) ─────────────────────────────────────────────────────────────
TOP_FACTORS = int(os.getenv("TOP_FACTORS", "5"))
# Bound on the deferred-explanation lag log. Only async_posthoc writes to it.
ASYNC_LAG_CAPACITY = int(os.getenv("ASYNC_LAG_CAPACITY", "20000"))

# ── Model state ──────────────────────────────────────────────────────────────
model_session: Optional[rt.InferenceSession] = None
model_input_name: Optional[str] = None
lgbm_model = None
shap_strategy = None
feature_names: list[str] = []

# ── Deferred-explanation lag ─────────────────────────────────────────────────
# Populated only under SHAP_STRATEGY=async_posthoc, where the explanation is not
# in the response and its arrival time is otherwise unobservable. Readable at
# GET /shap_lag.
lag_recorder = AsyncLagRecorder(capacity=ASYNC_LAG_CAPACITY)


def classify(risk_score: float, block_at: float = THRESHOLD, flag_at: float = FLAG_THRESHOLD) -> str:
    """Map a risk score to a decision tier.

    Boundaries are inclusive at the lower edge of each tier: a score of exactly
    `block_at` BLOCKs, and exactly `flag_at` FLAGs. Defaults bind the configured
    thresholds at import time, so classify(score) matches the serving policy.
    """
    if risk_score >= block_at:
        return "BLOCK"
    if risk_score >= flag_at:
        return "FLAG"
    return "APPROVE"


def build_explanation(shap_values: Optional[dict], top_k: int = TOP_FACTORS) -> Optional[dict]:
    """Turn a {feature_index: shap_value} dict into human-readable, ranked reason codes.

    Maps each index to its real feature name and returns the top_k factors by
    absolute contribution, with the sign expressed as a fraud direction.
    """
    if not shap_values:
        return None

    factors = []
    for idx_str, value in shap_values.items():
        if value == 0.0:
            continue  # skipped/zeroed features carry no signal
        idx = int(idx_str)
        name = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        factors.append((name, float(value)))

    factors.sort(key=lambda kv: abs(kv[1]), reverse=True)
    top = factors[:top_k]

    return {
        "top_factors": [
            {
                "feature": name,
                "contribution": round(value, 6),
                "direction": "increases_risk" if value > 0 else "decreases_risk",
            }
            for name, value in top
        ],
        "num_features_considered": len(factors),
    }

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_session, model_input_name, lgbm_model, shap_strategy, feature_names

    # Load ONNX model
    print(f"Loading ONNX model from {MODEL_PATH}...")
    model_session = rt.InferenceSession(MODEL_PATH)
    model_input_name = model_session.get_inputs()[0].name
    print(f"Model loaded. Input: '{model_input_name}', Version: {MODEL_VERSION}")

    # Load LightGBM model for SHAP
    print(f"Loading LightGBM model from {LGBM_PATH}...")
    with open(LGBM_PATH, "rb") as f:
        lgbm_model = pickle.load(f)
    print("LightGBM model loaded.")

    # Recover real feature names from the trained model (index-aligned)
    feature_names = list(lgbm_model.booster_.feature_name())
    print(f"Loaded {len(feature_names)} feature names for explanations.")

    # Load background dataset
    print(f"Loading background data from {BACKGROUND_PATH}...")
    background_data = np.load(BACKGROUND_PATH)
    print(f"Background data loaded. Shape: {background_data.shape}")

    # Define predict function for KernelSHAP
    def predict_fn(X):
        preds = model_session.run(None, {model_input_name: X.astype(np.float32)})
        return np.array([p[1] for p in preds[1]])

    # Load SHAP strategy
    print(f"Loading SHAP strategy: {SHAP_STRATEGY}...")
    shap_strategy = load_strategy(
        SHAP_STRATEGY,
        model=lgbm_model,
        background_data=background_data,
        predict_fn=predict_fn,
    )
    print(f"SHAP strategy '{SHAP_STRATEGY}' ready.")
    yield
    print("Shutting down inference sidecar.")


app = FastAPI(
    title="TxWatch Inference Sidecar",
    version="1.0.0",
    lifespan=lifespan,
)

# ── Schemas ───────────────────────────────────────────────────────────────────
class InferenceRequest(BaseModel):
    transaction_id: str
    features: list[float]

class InferenceResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    transaction_id: str
    risk_score: float
    decision: str
    explanation: Optional[dict] = None
    shap_values: Optional[dict] = None
    model_version: str
    shap_strategy: str
    inference_ms: float
    shap_ms: float
    total_ms: float

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/ready")
def ready():
    if model_session is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return {"status": "ready", "model_version": MODEL_VERSION, "shap_strategy": SHAP_STRATEGY}

@app.get("/shap_lag")
def shap_lag(drain: bool = False):
    """Recorded dispatch→completion lag for deferred explanations.

    Only async_posthoc defers, so under every other strategy this is empty by
    design. `drain=true` clears the buffer as it is read, so a long measurement
    run can collect in chunks instead of losing the oldest records to the
    capacity bound. All timestamps are this process's time.perf_counter_ns and
    are comparable only with each other.
    """
    return lag_recorder.snapshot(drain=drain)


@app.post("/infer", response_model=InferenceResponse)
async def infer(req: InferenceRequest, background_tasks: BackgroundTasks):
    if model_session is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    total_start = time.perf_counter()

    # ── Inference ────────────────────────────────────────────────────────────
    infer_start = time.perf_counter()
    features = np.array([req.features], dtype=np.float32)
    preds = model_session.run(None, {model_input_name: features})
    risk_score = float([p[1] for p in preds[1]][0])
    inference_ms = (time.perf_counter() - infer_start) * 1000

    # ── Decision ─────────────────────────────────────────────────────────────
    decision = classify(risk_score)

    # ── SHAP ─────────────────────────────────────────────────────────────────
    shap_values, shap_ms = shap_strategy.compute(features)

    # For async strategy — dispatch background computation
    if SHAP_STRATEGY == "async_posthoc":
        # Timed at enqueue, which is still inside the handler: the recorded lag
        # therefore starts marginally before the response is written, making it
        # an upper bound on "how long after the response" rather than a flattering
        # under-estimate.
        dispatch = lag_recorder.dispatch(req.transaction_id)
        background_tasks.add_task(_async_shap_background, dispatch, features)
        shap_values = None

    total_ms = (time.perf_counter() - total_start) * 1000

    return InferenceResponse(
        transaction_id=req.transaction_id,
        risk_score=round(risk_score, 6),
        decision=decision,
        explanation=build_explanation(shap_values),
        shap_values=shap_values,
        model_version=MODEL_VERSION,
        shap_strategy=SHAP_STRATEGY,
        inference_ms=round(inference_ms, 3),
        shap_ms=round(shap_ms, 3),
        total_ms=round(total_ms, 3),
    )


async def _async_shap_background(dispatch: Dispatch, features: np.ndarray):
    """Deferred SHAP, run by Starlette after the response has been sent.

    Declared `async def`, so FastAPI runs it on the event loop rather than in the
    threadpool: the computation therefore blocks other requests for its duration.
    That is the behaviour being measured, and each record carries the worker
    thread name so a lag figure can never be read without knowing which
    execution model produced it.
    """
    lag_recorder.started(dispatch)
    error = None
    try:
        shap_values = shap_strategy.compute_background(features)
        # In full system this would publish to Kafka
        del shap_values
    except Exception as exc:
        # Recorded rather than raised: the response has already been sent, so an
        # unhandled task exception would vanish into the server log and leave the
        # lag log with a hole where a measurement should be.
        error = f"{type(exc).__name__}: {exc}"
    record = lag_recorder.complete(dispatch, error=error)
    outcome = f"failed: {error}" if error else f"available {record['lag_ns'] / 1e6:.1f}ms after dispatch"
    print(f"[async_shap] {dispatch.transaction_id}: {outcome}")
