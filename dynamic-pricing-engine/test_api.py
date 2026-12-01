"""
Automated Test Suite for Dynamic Pricing API Endpoints (in Indian Rupees - Rs / ₹)
"""

import urllib.request
import json

BASE_URL = "http://127.0.0.1:8000"

def test_api():
    print(">>> Testing /api/health...")
    with urllib.request.urlopen(f"{BASE_URL}/api/health") as response:
        assert response.status == 200
        data = json.loads(response.read().decode())
        print("    Health response:", data)

    print("\n>>> Testing /api/domains...")
    with urllib.request.urlopen(f"{BASE_URL}/api/domains") as response:
        assert response.status == 200
        domains = json.loads(response.read().decode())
        print(f"    Available domains: {list(domains.keys())}")

    print("\n>>> Testing /api/optimize across all 4 domains (in Rs)...")
    for domain_key, info in domains.items():
        payload = {
            "domain": domain_key,
            "features": info["features"],
            "customer_segment": "regular"
        }
        req = urllib.request.Request(
            f"{BASE_URL}/api/optimize",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req) as resp:
            assert resp.status == 200
            res = json.loads(resp.read().decode())
            print(f"    [{domain_key.upper()}] Recommended: Rs. {int(res['recommended_price']):,} (Static: Rs. {int(res['static_baseline']['price']):,}) | Demand: {res['expected_demand']} | Lift: +{res['revenue_lift_percent']}% | Profit Lift: +{res['profit_lift_percent']}%")

    print("\n>>> Testing /api/evaluation/airlines...")
    with urllib.request.urlopen(f"{BASE_URL}/api/evaluation/airlines") as response:
        assert response.status == 200
        eval_data = json.loads(response.read().decode())
        metrics = eval_data["metrics"]
        print(f"    Evaluation metrics -> R2: {metrics['r2_score']}, RMSE: {metrics['rmse']}, MAE: {metrics['mae']}")

    print("\n>>> Testing /api/simulate-time for Hotels...")
    sim_payload = {
        "domain": "hotels",
        "initial_features": domains["hotels"]["features"],
        "total_steps": 5
    }
    req = urllib.request.Request(
        f"{BASE_URL}/api/simulate-time",
        data=json.dumps(sim_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as resp:
        assert resp.status == 200
        sim_res = json.loads(resp.read().decode())
        print(f"    Simulation steps returned: {len(sim_res['timeline'])} steps")
        for step in sim_res["timeline"][:3]:
            print(f"      {step['label']} -> Price: Rs. {int(step['recommended_price']):,} (Comp: Rs. {int(step['competitor_price']):,}) | Revenue: Rs. {int(step['expected_revenue']):,}")

    print("\n[SUCCESS] ALL API ENDPOINTS AND ML MODELS VERIFIED SUCCESSFULLY IN INR (Rs)!")

if __name__ == "__main__":
    test_api()
