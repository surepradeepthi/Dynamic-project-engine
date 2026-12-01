"""
FastAPI Server for Dynamic Pricing Engine
Exposes REST API endpoints in Indian Rupees (Rs / ₹).
"""

import os
import sys
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Dict, Any, Optional

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ml_engine import pricing_engine, DOMAIN_CONFIGS

app = FastAPI(
    title="Dynamic Pricing Engine",
    description="Multi-Domain Dynamic Pricing & Real-Time Decision API in Indian Rupees (Rs)",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PricingRequest(BaseModel):
    domain: str
    item_id: Optional[str] = None
    features: Dict[str, Any]
    customer_segment: Optional[str] = "regular"

class TimeSimulationRequest(BaseModel):
    domain: str
    initial_features: Dict[str, Any]
    total_steps: Optional[int] = 10

@app.get("/api/health")
def health():
    return {"status": "healthy", "service": "Dynamic Pricing Engine"}

@app.get("/api/domains")
def get_domains():
    """Returns domain metadata, industry features, catalog items, and default presets in INR."""
    domain_data = {}
    for domain_key, config in DOMAIN_CONFIGS.items():
        first_item_features = config["items"][0]["features"]
        domain_data[domain_key] = {
            "name": config["name"],
            "icon": config["icon"],
            "unit": config["unit"],
            "items": config["items"],
            "features": first_item_features
        }
    return domain_data

@app.post("/api/optimize")
def optimize_pricing(req: PricingRequest):
    """Calculates optimal price, demand forecast, and revenue lift."""
    if req.domain not in DOMAIN_CONFIGS:
        raise HTTPException(status_code=400, detail=f"Invalid domain: {req.domain}")
    
    result = pricing_engine.optimize_price(
        domain_key=req.domain,
        input_features=req.features,
        customer_segment=req.customer_segment or "regular"
    )
    return result

@app.get("/api/evaluation/{domain}")
def get_model_evaluation(domain: str):
    """Returns R² score, RMSE, MAE, and feature importances."""
    if domain not in pricing_engine.evaluations:
        raise HTTPException(status_code=400, detail=f"Domain {domain} not found")
    return {
        "domain": domain,
        "metrics": pricing_engine.evaluations[domain]
    }

@app.post("/api/simulate-time")
def simulate_time_series(req: TimeSimulationRequest):
    """Simulates dynamic price adjustments across the booking window/timeline."""
    domain = req.domain
    if domain not in DOMAIN_CONFIGS:
        raise HTTPException(status_code=400, detail="Invalid domain")
        
    steps_count = min(max(req.total_steps, 5), 10)
    timeline = []
    current_features = dict(req.initial_features)
    
    for step in range(steps_count):
        progress = step / (steps_count - 1) if steps_count > 1 else 1.0
        
        if domain == "airlines":
            initial_days = int(req.initial_features.get("days_to_departure", 30))
            days_left = max(1, int(initial_days * (1.0 - progress)))
            seats_left = max(3, int(current_features.get("seats_remaining", 100)) - step * 7)
            comp_fare = float(current_features.get("competitor_fare", 6000)) * (1.0 + (step * 0.03))
            current_features["days_to_departure"] = days_left
            current_features["seats_remaining"] = seats_left
            current_features["competitor_fare"] = round(comp_fare, 0)
            label = f"T-{days_left} Days"
            
        elif domain == "hotels":
            days_to_checkin = max(0, int(14 * (1.0 - progress)))
            occ = min(0.96, 0.30 + (step * 0.07))
            comp_rate = float(current_features.get("competitor_rate", 4500)) * (1.0 + (step * 0.025))
            current_features["occupancy_rate"] = round(occ, 2)
            current_features["competitor_rate"] = round(comp_rate, 0)
            label = f"T-{days_to_checkin} Days" if days_to_checkin > 0 else "Check-in Day"
            
        elif domain == "retail":
            stock = max(5, int(current_features.get("stock_level", 200)) - step * 15)
            shelf = max(1, int(current_features.get("shelf_life_days", 60)) - step * 6)
            current_features["stock_level"] = stock
            current_features["shelf_life_days"] = shelf
            label = f"Week {step + 1}"
            
        elif domain == "travel":
            initial_adv = int(req.initial_features.get("advance_booking_days", 60))
            adv_days = max(2, int(initial_adv * (1.0 - progress)))
            comp_pkg = float(current_features.get("competitor_package_price", 38000)) * (1.0 + (step * 0.02))
            current_features["advance_booking_days"] = adv_days
            current_features["competitor_package_price"] = round(comp_pkg, 0)
            label = f"T-{adv_days} Days"
            
        else:
            label = f"Step {step + 1}"
            
        opt = pricing_engine.optimize_price(domain, current_features, customer_segment="regular")
        
        timeline.append({
            "step": step + 1,
            "label": label,
            "recommended_price": int(opt["recommended_price"]),
            "competitor_price": int(opt["static_baseline"]["price"]),
            "expected_demand": opt["expected_demand"],
            "expected_revenue": int(opt["expected_revenue"]),
            "expected_profit": int(opt["expected_profit"])
        })
        
    return {"domain": domain, "timeline": timeline}

frontend_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "frontend")
if os.path.exists(frontend_path):
    app.mount("/static", StaticFiles(directory=frontend_path), name="static")

@app.get("/")
def serve_index():
    index_file = os.path.join(frontend_path, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "Frontend index.html not found"}

if __name__ == "__main__":
    print("Starting Dynamic Pricing Engine at http://127.0.0.1:8000 ...")
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True)
