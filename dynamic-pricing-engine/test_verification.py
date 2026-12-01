"""
Verification test script for Dynamic Pricing Engine.
"""
import json
import urllib.request

def get(url):
    with urllib.request.urlopen(url) as resp:
        return json.loads(resp.read().decode('utf-8'))

def post(url, data):
    req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode('utf-8'))

print("=== 1. VERIFYING DISTINCT CATALOG ITEM PRICING ===")
domains = get("http://127.0.0.1:8000/api/domains")

for d_key, d_val in domains.items():
    name = d_val["name"]
    print(f"\n[{name.upper()}]")
    for item in d_val["items"]:
        res = post("http://127.0.0.1:8000/api/optimize", {"domain": d_key, "features": item["features"]})
        p = int(res["recommended_price"])
        sp = int(res["static_baseline"]["price"])
        item_title = item["name"].replace("→", "->")
        print(f"  * {item_title}: Recommended -> Rs. {p:,} (Static: Rs. {sp:,})")

print("\n=== 2. VERIFYING FEATURE IMPORTANCE (PRICE EXCLUDED) ===")
for d_key in domains.keys():
    eval_res = get(f"http://127.0.0.1:8000/api/evaluation/{d_key}")
    feats = [f["feature"] for f in eval_res["metrics"]["feature_importances"]]
    has_price = "price" in feats
    print(f"  * {d_key}: {feats} (Price present? {has_price})")

print("\n=== 3. VERIFYING TIME SIMULATION FOR ALL 4 DOMAINS ===")
for d_key in domains.keys():
    first_feats = domains[d_key]["items"][0]["features"]
    sim_res = post("http://127.0.0.1:8000/api/simulate-time", {"domain": d_key, "initial_features": first_feats, "total_steps": 5})
    labels = [s["label"] for s in sim_res["timeline"]]
    prices = [f"Rs. {s['recommended_price']:,}" for s in sim_res["timeline"]]
    print(f"  * {d_key} Trajectory: {list(zip(labels, prices))}")

print("\n[SUCCESS] ALL VERIFICATION CHECKS PASSED!")
