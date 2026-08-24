"""
TxWatch v3 demo — drives the /score endpoint (feature service) end to end.

Sends two REAL transactions from the IEEE-CIS dataset (one fraud, one legit)
and prints the decision plus the human-readable explanation. Requires the
feature service (:8002) and inference sidecar (:8001) to be running on v3.

    python demo_v3.py
"""
import requests

SCORE_URL = "http://localhost:8002/score"

# Real IEEE-CIS transactions (verified against the v3 model). Thresholds:
# BLOCK >= 0.90, FLAG 0.50-0.90, APPROVE < 0.50.
EXAMPLES = [
    {
        "label": "High-risk fraud (BLOCK)",
        "payload": {
            "transaction_id": "demo_block_001", "user_id": "user_block_01",
            "transaction_dt": 115800.0, "amount": 90.872, "product_cd": "C",
            "card1": 5009.0, "card2": 296.0, "card3": 185.0, "card4": "visa",
            "card5": 102.0, "card6": "credit", "addr1": -999.0, "addr2": -999.0,
            "dist1": -999.0, "dist2": -999.0,
            "p_emaildomain": "gmail.com", "r_emaildomain": "gmail.com",
            "m4": "M2", "d1": 0.0, "d4": 26.0, "d5": 26.0, "d6": 26.0, "d7": 26.0,
            "d10": 0.0, "d12": 26.0, "d13": 0.0, "d15": 0.0,
        },
    },
    {
        "label": "Suspicious fraud (FLAG for review)",
        "payload": {
            "transaction_id": "demo_flag_001", "user_id": "user_flag_01",
            "transaction_dt": 3287889.0, "amount": 26.002, "product_cd": "C",
            "card1": 3154.0, "card2": 408.0, "card3": 185.0, "card4": "mastercard",
            "card5": 224.0, "card6": "debit", "addr1": -999.0, "addr2": -999.0,
            "dist1": -999.0, "dist2": 29.0,
            "p_emaildomain": "gmail.com", "r_emaildomain": "gmail.com",
            "m4": "M2", "d1": 0.0, "d4": 2.0, "d5": 2.0, "d10": 0.0, "d15": 0.0,
        },
    },
    {
        "label": "Legitimate",
        "payload": {
            "transaction_id": "demo_legit_001", "user_id": "user_legit_01",
            "transaction_dt": 4397941.0, "amount": 77.0, "product_cd": "W",
            "card1": 14813.0, "card2": 165.0, "card3": 150.0, "card4": "mastercard",
            "card5": 224.0, "card6": "debit", "addr1": 122.0, "addr2": 87.0,
            "dist1": 850.0, "dist2": -999.0,
            "p_emaildomain": "hotmail.com", "r_emaildomain": "unknown",
            "m1": "T", "m2": "F", "m3": "F", "m4": "M0", "m5": "F", "m6": "T",
            "m7": "F", "m8": "F", "m9": "F",
            "d1": 294.0, "d2": 294.0, "d3": 4.0, "d4": 332.0, "d5": 4.0,
            "d10": 4.0, "d11": 0.0, "d15": 332.0,
        },
    },
]


def show(label: str, result: dict) -> None:
    print(f"\n{'='*56}")
    print(f"{label}: {result['transaction_id']}")
    print(f"{'='*56}")
    print(f"Risk Score:    {result['risk_score']:.4f}")
    print(f"Decision:      {result['decision']}")
    print(f"Model Version: {result['model_version']}")
    print(f"Latency:       feature={result['feature_ms']:.1f}ms  "
          f"inference={result['inference_ms']:.1f}ms  shap={result['shap_ms']:.1f}ms")

    explanation = result.get("explanation")
    if explanation and explanation.get("top_factors"):
        print("\nWhy this decision — top factors:")
        for f in explanation["top_factors"]:
            arrow = "↑ risk" if f["direction"] == "increases_risk" else "↓ risk"
            print(f"  {f['feature']:>16}: {f['contribution']:+.4f}  {arrow}")


def main() -> None:
    for ex in EXAMPLES:
        try:
            resp = requests.post(SCORE_URL, json=ex["payload"], timeout=15)
        except requests.RequestException as e:
            print(f"[{ex['label']}] request failed: {e}")
            continue
        if resp.status_code != 200:
            print(f"[{ex['label']}] HTTP {resp.status_code}: {resp.text}")
            continue
        show(ex["label"], resp.json())


if __name__ == "__main__":
    main()
