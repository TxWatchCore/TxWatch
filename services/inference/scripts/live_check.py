"""Manual smoke check against a running inference sidecar.

Replaces the old test_infer.py, which built a 432-column v2 vector, required the
IEEE-CIS CSVs, and asserted nothing. This posts a synthetic 39-feature v3 vector,
so it needs no dataset — just a sidecar on :8001.

    python scripts/live_check.py [--url http://localhost:8001/infer]

Exits non-zero if the response is missing or malformed, so it is usable in CI.
"""
import argparse
import json
import sys
from pathlib import Path

import requests

MANIFEST = Path(__file__).resolve().parents[3] / "ml" / "models" / "feature_order_v3.txt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8001/infer")
    args = ap.parse_args()

    n_features = len([ln for ln in MANIFEST.read_text().splitlines() if ln.strip()])
    payload = {
        "transaction_id": "live_check_001",
        "features": [0.0] * n_features,
    }

    try:
        resp = requests.post(args.url, json=payload, timeout=30)
    except requests.RequestException as e:
        print(f"FAIL: could not reach {args.url}: {e}")
        return 1

    if resp.status_code != 200:
        print(f"FAIL: HTTP {resp.status_code}: {resp.text[:400]}")
        return 1

    body = resp.json()
    print(json.dumps(body, indent=2))

    for field in ("transaction_id", "risk_score", "decision", "model_version"):
        if field not in body:
            print(f"FAIL: response missing '{field}'")
            return 1
    if body["decision"] not in {"APPROVE", "FLAG", "BLOCK"}:
        print(f"FAIL: unexpected decision {body['decision']!r}")
        return 1
    if not 0.0 <= body["risk_score"] <= 1.0:
        print(f"FAIL: risk_score out of range: {body['risk_score']}")
        return 1

    print(f"\nOK: {body['decision']} at {body['risk_score']:.4f} "
          f"(model {body['model_version']}, {n_features} features)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
