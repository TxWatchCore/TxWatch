import os
import json
import time
import pickle
import httpx
import redis.asyncio as aioredis

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from contextlib import asynccontextmanager
from typing import Optional
from kafka import KafkaProducer

from velocity import VelocityStore

load_dotenv()

# ── Config ───────────────────────────────────────────────────────────────────
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6380")  # 6380 — see docker-compose.yml
INFERENCE_URL = os.getenv("INFERENCE_URL", "http://localhost:8001/infer")
KAFKA_BROKER = os.getenv("KAFKA_BROKER", "localhost:9092")
KAFKA_TOPIC = os.getenv("KAFKA_TOPIC", "txwatch.decisions")
ENCODERS_PATH = os.getenv("ENCODERS_PATH", "../../ml/models/encoders_v3.pkl")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8002"))

# ── v3 feature contract — MUST match ml/training/train_v3.py order exactly ─────
RAW_FEATURES = [
    "TransactionDT", "TransactionAmt", "ProductCD",
    "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2", "dist1", "dist2",
    "P_emaildomain", "R_emaildomain",
]
MATCH_FEATURES = [f"M{i}" for i in range(1, 10)]      # M1..M9 (categorical T/F)
RECENCY_FEATURES = [f"D{i}" for i in range(1, 16)]    # D1..D15 (numeric)
FEATURE_ORDER = RAW_FEATURES + MATCH_FEATURES + RECENCY_FEATURES  # 39 features
CATEGORICAL = {"ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain", *MATCH_FEATURES}
MISSING = -999.0

# ── State ─────────────────────────────────────────────────────────────────────
redis_client: Optional[aioredis.Redis] = None
velocity_store: Optional[VelocityStore] = None
http_client: Optional[httpx.AsyncClient] = None
kafka_producer: Optional[KafkaProducer] = None
encoders: dict = {}

# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global redis_client, velocity_store, http_client, kafka_producer, encoders

    print(f"Loading categorical encoders from {ENCODERS_PATH}...")
    with open(ENCODERS_PATH, "rb") as f:
        encoders = pickle.load(f)
    print(f"Loaded encoders for: {sorted(encoders.keys())}")

    print(f"Connecting to Redis at {REDIS_URL}...")
    redis_client = aioredis.from_url(REDIS_URL, decode_responses=False)
    velocity_store = VelocityStore(redis_client)
    print("Redis connected.")

    http_client = httpx.AsyncClient(timeout=10.0)
    print(f"HTTP client ready. Inference URL: {INFERENCE_URL}")

    print(f"Connecting to Kafka at {KAFKA_BROKER}...")
    kafka_producer = KafkaProducer(
        bootstrap_servers=[KAFKA_BROKER],
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
    )
    print(f"Kafka producer ready. Topic: {KAFKA_TOPIC}")

    yield

    await redis_client.aclose()
    await http_client.aclose()
    kafka_producer.close()
    print("Feature service shut down.")


app = FastAPI(
    title="TxWatch Feature Service",
    version="1.0.0",
    lifespan=lifespan,
)

# ── Schemas ───────────────────────────────────────────────────────────────────
class TransactionRequest(BaseModel):
    transaction_id: str
    user_id: str
    amount: float
    product_cd: str
    card4: str
    card6: str
    p_emaildomain: str
    r_emaildomain: str
    transaction_dt: float
    card1: float
    card2: float
    card3: float
    card5: float
    addr1: float
    addr2: float
    dist1: float
    dist2: float
    # Match flags (T/F) — optional; absent fields are treated as missing
    m1: Optional[str] = None
    m2: Optional[str] = None
    m3: Optional[str] = None
    m4: Optional[str] = None
    m5: Optional[str] = None
    m6: Optional[str] = None
    m7: Optional[str] = None
    m8: Optional[str] = None
    m9: Optional[str] = None
    # Recency timedeltas (days since prior events) — optional
    d1: Optional[float] = None
    d2: Optional[float] = None
    d3: Optional[float] = None
    d4: Optional[float] = None
    d5: Optional[float] = None
    d6: Optional[float] = None
    d7: Optional[float] = None
    d8: Optional[float] = None
    d9: Optional[float] = None
    d10: Optional[float] = None
    d11: Optional[float] = None
    d12: Optional[float] = None
    d13: Optional[float] = None
    d14: Optional[float] = None
    d15: Optional[float] = None

class DecisionResponse(BaseModel):
    model_config = {"protected_namespaces": ()}  # model_version is a domain field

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
    feature_ms: float

# ── Feature extraction ────────────────────────────────────────────────────────
def _encode_categorical(feature: str, value) -> float:
    """Encode a categorical value using the trained {class -> index} mapping.

    Unseen / missing values map to the 'unknown' class the model was trained with
    (falling back to index 0 if the mapping has no such class).
    """
    mapping = encoders[feature]
    key = "unknown" if value is None else str(value)
    if key not in mapping:
        key = "unknown" if "unknown" in mapping else next(iter(mapping))
    return float(mapping[key])


def build_feature_vector(req: TransactionRequest) -> list[float]:
    """Build the 39-value v3 feature vector in FEATURE_ORDER.

    Raw values come straight from the request; categoricals are label-encoded with
    the trained encoders; missing numerics use the -999 sentinel used in training.
    No padding — every slot is a feature the model was actually trained on.
    """
    # Map each model feature name to its value on the request payload.
    src = {
        "TransactionDT": req.transaction_dt,
        "TransactionAmt": req.amount,
        "ProductCD": req.product_cd,
        "card1": req.card1, "card2": req.card2, "card3": req.card3,
        "card4": req.card4, "card5": req.card5, "card6": req.card6,
        "addr1": req.addr1, "addr2": req.addr2,
        "dist1": req.dist1, "dist2": req.dist2,
        "P_emaildomain": req.p_emaildomain, "R_emaildomain": req.r_emaildomain,
    }
    for i, m in enumerate(MATCH_FEATURES, start=1):
        src[m] = getattr(req, f"m{i}")
    for i, d in enumerate(RECENCY_FEATURES, start=1):
        src[d] = getattr(req, f"d{i}")

    vector = []
    for feat in FEATURE_ORDER:
        value = src[feat]
        if feat in CATEGORICAL:
            vector.append(_encode_categorical(feat, value))
        else:
            vector.append(MISSING if value is None else float(value))
    return vector

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/ready")
async def ready():
    if redis_client is None:
        raise HTTPException(status_code=503, detail="Redis not connected")
    return {"status": "ready"}

@app.post("/score", response_model=DecisionResponse)
async def score(req: TransactionRequest):
    total_start = time.perf_counter()

    # ── Feature extraction ────────────────────────────────────────────────────
    feature_start = time.perf_counter()

    full_feature_vector = build_feature_vector(req)  # 39 features, v3 order, no padding

    feature_ms = (time.perf_counter() - feature_start) * 1000

    # Record the transaction for velocity tracking. NOTE: v3 does not consume
    # velocity as a model feature (IEEE-CIS has no per-user history to train it),
    # so this keeps the Redis history warm for future use / dashboards only.
    # The write is non-critical to scoring: if Redis is unavailable we log and
    # continue, so fraud scoring is not interrupted by a velocity-store outage.
    try:
        await velocity_store.record_transaction(
            user_id=req.user_id,
            transaction_id=req.transaction_id,
            amount=req.amount,
        )
    except Exception as e:
        print(f"[feature] velocity record skipped — Redis unavailable: {e}")

    # ── Call inference sidecar ────────────────────────────────────────────────
    payload = {
        "transaction_id": req.transaction_id,
        "features": full_feature_vector,
    }

    try:
        response = await http_client.post(INFERENCE_URL, json=payload)
        response.raise_for_status()
        result = response.json()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"Inference sidecar error: {e}")

    total_ms = (time.perf_counter() - total_start) * 1000

    # ── Publish to Kafka ──────────────────────────────────────────────────────
    event = {
        "transaction_id": result["transaction_id"],
        "risk_score": result["risk_score"],
        "decision": result["decision"],
        "explanation": result.get("explanation"),
        "shap_values": result.get("shap_values"),
        "model_version": result["model_version"],
        "shap_strategy": result["shap_strategy"],
        "feature_ms": round(feature_ms, 3),
        "inference_ms": result["inference_ms"],
        "shap_ms": result["shap_ms"],
        "total_ms": round(total_ms, 3),
    }
    kafka_producer.send(KAFKA_TOPIC, event)

    return DecisionResponse(
        transaction_id=result["transaction_id"],
        risk_score=result["risk_score"],
        decision=result["decision"],
        explanation=result.get("explanation"),
        shap_values=result.get("shap_values"),
        model_version=result["model_version"],
        shap_strategy=result["shap_strategy"],
        inference_ms=result["inference_ms"],
        shap_ms=result["shap_ms"],
        total_ms=round(total_ms, 3),
        feature_ms=round(feature_ms, 3),
    )
