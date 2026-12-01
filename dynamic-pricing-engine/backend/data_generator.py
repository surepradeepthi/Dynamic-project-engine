"""
Data Generator & Dataset Manager for Dynamic Pricing Engine
Generates and persists realistic industry CSV datasets in INR (Rs) inside dataset/:
- dataset/airlines_pricing.csv
- dataset/hotels_pricing.csv
- dataset/retail_pricing.csv
- dataset/travel_pricing.csv
"""

import os
import numpy as np
import pandas as pd

np.random.seed(42)

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "dataset")
os.makedirs(DATASET_DIR, exist_ok=True)

def generate_and_save_airline_data(n_samples=1500):
    days = np.random.randint(1, 60, size=n_samples)
    seats = np.random.randint(5, 180, size=n_samples)
    cabin = np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2])
    surge = np.random.uniform(0.8, 2.0, size=n_samples)
    
    comp_fare = np.random.uniform(4000, 8500, size=n_samples) + (cabin * 6000)
    base_cost = 2200 + (cabin * 3500)
    
    urgency = (60 - days) / 60.0
    scarcity = (180 - seats) / 180.0
    
    wtp_anchor = comp_fare * (
        1.0 + (0.35 * (urgency - 0.5)) + (0.30 * (scarcity - 0.5)) + (0.35 * (surge - 1.0)) + (0.60 * cabin)
    )
    
    price = comp_fare * np.random.uniform(0.55, 1.85, size=n_samples)
    price_ratio = price / wtp_anchor
    elasticity_slope = 2.2 - (0.8 * urgency) - (0.5 * scarcity)
    
    demand = 85.0 * np.exp(-elasticity_slope * (price_ratio - 0.55)) + np.random.normal(0, 1.0, size=n_samples)
    demand = np.clip(demand, 2, seats)
    
    df = pd.DataFrame({
        "days_to_departure": days,
        "seats_remaining": seats,
        "cabin_class": cabin,
        "demand_index": np.round(surge, 2),
        "competitor_fare": np.round(comp_fare, 0),
        "base_cost": np.round(base_cost, 0),
        "price": np.round(price, 0),
        "demand": np.round(demand, 1)
    })
    
    csv_path = os.path.join(DATASET_DIR, "airlines_pricing.csv")
    df.to_csv(csv_path, index=False)
    return df


def generate_and_save_hotel_data(n_samples=1500):
    occupancy = np.random.uniform(0.10, 0.98, size=n_samples)
    room_type = np.random.choice([0, 1, 2], size=n_samples, p=[0.50, 0.35, 0.15])
    city_event = np.random.choice([0, 1], size=n_samples, p=[0.70, 0.30])
    weekend = np.random.choice([0, 1], size=n_samples, p=[0.60, 0.40])
    
    comp_rate = np.random.uniform(2500, 5500, size=n_samples) + (room_type * 2200)
    base_cost = 1200 + (room_type * 800)
    
    wtp_anchor = comp_rate * (
        1.0 + (0.45 * (occupancy - 0.5)) + (0.30 * city_event) + (0.20 * weekend) + (0.35 * room_type)
    )
    
    price = comp_rate * np.random.uniform(0.55, 1.85, size=n_samples)
    price_ratio = price / wtp_anchor
    elasticity_slope = 2.4 - (0.9 * occupancy) - (0.4 * city_event)
    
    demand = 80.0 * np.exp(-elasticity_slope * (price_ratio - 0.55)) + np.random.normal(0, 1.0, size=n_samples)
    demand = np.clip(demand, 3, 90)
    
    df = pd.DataFrame({
        "occupancy_rate": np.round(occupancy, 2),
        "room_type": room_type,
        "city_event": city_event,
        "weekend": weekend,
        "competitor_rate": np.round(comp_rate, 0),
        "base_cost": np.round(base_cost, 0),
        "price": np.round(price, 0),
        "demand": np.round(demand, 1)
    })
    
    csv_path = os.path.join(DATASET_DIR, "hotels_pricing.csv")
    df.to_csv(csv_path, index=False)
    return df


def generate_and_save_retail_data(n_samples=1500):
    stock = np.random.randint(20, 400, size=n_samples)
    shelf_life = np.random.randint(5, 180, size=n_samples)
    rating = np.random.uniform(3.0, 5.0, size=n_samples)
    seasonality = np.random.uniform(0.7, 2.0, size=n_samples)
    
    comp_price = np.random.uniform(699, 4500, size=n_samples)
    base_cost = comp_price * 0.48
    
    shelf_factor = (shelf_life - 90) / 90.0
    stock_factor = (200 - stock) / 200.0
    
    wtp_anchor = comp_price * (
        1.0 + (0.30 * (rating - 4.0)) + (0.35 * (seasonality - 1.0)) + (0.25 * shelf_factor) + (0.15 * stock_factor)
    )
    
    price = comp_price * np.random.uniform(0.55, 1.85, size=n_samples)
    price_ratio = price / wtp_anchor
    elasticity_slope = 2.3 - (0.4 * (rating - 3.0)) - (0.3 * (seasonality - 1.0))
    
    demand = 95.0 * np.exp(-elasticity_slope * (price_ratio - 0.55)) + np.random.normal(0, 1.2, size=n_samples)
    demand = np.clip(demand, 5, stock)
    
    df = pd.DataFrame({
        "stock_level": stock,
        "shelf_life_days": shelf_life,
        "product_rating": np.round(rating, 1),
        "seasonality_index": np.round(seasonality, 2),
        "competitor_price": np.round(comp_price, 0),
        "base_cost": np.round(base_cost, 0),
        "price": np.round(price, 0),
        "demand": np.round(demand, 1)
    })
    
    csv_path = os.path.join(DATASET_DIR, "retail_pricing.csv")
    df.to_csv(csv_path, index=False)
    return df


def generate_and_save_travel_data(n_samples=1500):
    group = np.random.randint(1, 8, size=n_samples)
    season = np.random.choice([0, 1, 2], size=n_samples, p=[0.25, 0.45, 0.30])
    advance = np.random.randint(5, 90, size=n_samples)
    
    comp_pkg = np.random.uniform(18000, 48000, size=n_samples) + (season * 14000)
    base_cost = comp_pkg * 0.52
    
    urgency = (90 - advance) / 90.0
    group_discount = np.where(group >= 4, 0.08, 0.0)
    
    wtp_anchor = comp_pkg * (
        1.0 + (0.35 * (season - 1.0)) + (0.25 * urgency) - group_discount
    )
    
    price = comp_pkg * np.random.uniform(0.55, 1.85, size=n_samples)
    price_ratio = price / wtp_anchor
    elasticity_slope = 2.2 - (0.5 * season) - (0.4 * urgency)
    
    demand = 75.0 * np.exp(-elasticity_slope * (price_ratio - 0.55)) + np.random.normal(0, 1.0, size=n_samples)
    demand = np.clip(demand, 3, 80)
    
    df = pd.DataFrame({
        "group_size": group,
        "season_tier": season,
        "advance_booking_days": advance,
        "competitor_package_price": np.round(comp_pkg, 0),
        "base_cost": np.round(base_cost, 0),
        "price": np.round(price, 0),
        "demand": np.round(demand, 1)
    })
    
    csv_path = os.path.join(DATASET_DIR, "travel_pricing.csv")
    df.to_csv(csv_path, index=False)
    return df


def get_dataset(domain_name: str):
    """Loads CSV dataset if exists in dataset/, otherwise generates and saves it."""
    domain_map = {
        "airlines": ("airlines_pricing.csv", generate_and_save_airline_data),
        "hotels": ("hotels_pricing.csv", generate_and_save_hotel_data),
        "retail": ("retail_pricing.csv", generate_and_save_retail_data),
        "travel": ("travel_pricing.csv", generate_and_save_travel_data)
    }
    
    d = "airlines"
    for k in domain_map:
        if k in domain_name.lower():
            d = k
            break
            
    filename, generator_func = domain_map[d]
    csv_path = os.path.join(DATASET_DIR, filename)
    
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    return generator_func()

if __name__ == "__main__":
    for func in [generate_and_save_airline_data, generate_and_save_hotel_data, generate_and_save_retail_data, generate_and_save_travel_data]:
        func()
    print("All datasets calibrated and saved in dataset/.")
