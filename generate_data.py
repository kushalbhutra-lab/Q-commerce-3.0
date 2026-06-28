"""
generate_data.py  —  Q-Commerce Synthetic Dataset Generator
============================================================
Produces ~675 rows representing hourly peak demand across:
  - 3 dark stores  (Mumbai · Bangalore · Delhi)
  - 3 products     (Milk · Eggs · Bread)
  - 25 days        (01–25 Apr 2024)
  - 3 peak slots   (09:00  18:00  21:00)

Business-validation columns added (new in v2):
  demand_gap_units    — units of unmet demand lost to stockout
  fulfillment_rate_pct— % of total demand actually sold
  total_area_demand   — our sales + unmet + estimated competitor share
  market_share_pct    — our slice of total area demand
  revenue_lost_inr    — ₹ revenue not captured due to stockout
  sales_velocity      — how fast stock moved vs baseline (index 100=normal)
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# ── Configuration ─────────────────────────────────────────────────────────────
STORES = {
    "DS001_Andheri_MUM":     {"city": "Mumbai",    "store_mult": 1.20},
    "DS002_Koramangala_BLR": {"city": "Bangalore", "store_mult": 1.00},
    "DS003_CP_DEL":          {"city": "Delhi",     "store_mult": 0.92},
}

SKUS = {
    "SKU001_Milk_1L": {
        "base_demand": 9, "price": 52, "shelf_life_days": 5,
        "weather_mult": {"Clear":1.00,"Cloudy":1.10,"Rain":1.40,"Extreme Heat":0.85},
    },
    "SKU002_Eggs_12pk": {
        "base_demand": 5, "price": 78, "shelf_life_days": 14,
        "weather_mult": {"Clear":1.00,"Cloudy":1.05,"Rain":1.25,"Extreme Heat":0.90},
    },
    "SKU003_Bread_500g": {
        "base_demand": 6, "price": 40, "shelf_life_days": 3,
        "weather_mult": {"Clear":1.00,"Cloudy":1.08,"Rain":1.30,"Extreme Heat":0.88},
    },
}

PEAK_HOURS   = [9, 18, 21]
DOW_MULT     = {0:1.00,1:0.92,2:0.95,3:1.00,4:1.15,5:1.45,6:1.38}
HOUR_MULT    = {9:1.35, 18:1.60, 21:1.25}
WEATHER_OPT  = ["Clear","Cloudy","Rain","Extreme Heat"]
WEATHER_PROB = [0.45, 0.25, 0.20, 0.10]
TEMP_BASE    = {"Clear":30,"Cloudy":26,"Rain":21,"Extreme Heat":41}

PUBLIC_HOLIDAYS = {
    datetime(2024,4,14).date(),
    datetime(2024,4,17).date(),
    datetime(2024,4,21).date(),
}
LOCAL_EVENTS = {
    datetime(2024,4,5).date(),
    datetime(2024,4,12).date(),
    datetime(2024,4,20).date(),
}


# ── Generator ─────────────────────────────────────────────────────────────────
def generate_qcommerce_data(seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    start_date = datetime(2024, 4, 1)
    num_days   = 25

    # One weather assignment per day (consistent within a day)
    weather_by_day: dict = {}
    for i in range(num_days):
        d = (start_date + timedelta(days=i)).date()
        w = np.random.choice(WEATHER_OPT, p=WEATHER_PROB)
        t = TEMP_BASE[w] + np.random.uniform(-2, 2)
        weather_by_day[d] = (w, round(t, 1))

    rows = []

    for i in range(num_days):
        date = start_date + timedelta(days=i)
        d    = date.date()
        weather, temperature = weather_by_day[d]

        is_holiday = int(d in PUBLIC_HOLIDAYS)
        is_event   = int(d in LOCAL_EVENTS)
        is_weekend = int(date.weekday() >= 5)
        dow        = date.weekday()

        holiday_mult = 1.65 if is_holiday else 1.00
        event_mult   = 1.28 if is_event   else 1.00
        dow_mult     = DOW_MULT[dow]

        for hour in PEAK_HOURS:
            ts        = date + timedelta(hours=hour)
            hour_mult = HOUR_MULT[hour]

            for store_id, store_info in STORES.items():
                sm = store_info["store_mult"]

                for sku_id, sku in SKUS.items():
                    wm = sku["weather_mult"][weather]

                    # ── Core demand calculation ───────────────────────────────
                    expected = (sku["base_demand"] * sm * hour_mult
                                * dow_mult * holiday_mult * event_mult * wm)
                    qty      = max(0, int(np.random.poisson(expected)))

                    # ── Stockout logic ────────────────────────────────────────
                    stockout_thresh = sku["base_demand"] * sm * 2.3
                    stockout = int(expected > stockout_thresh)
                    if stockout:
                        qty = int(stockout_thresh)
                    elif np.random.random() < 0.025:
                        stockout = 1
                        qty = max(0, qty - np.random.randint(1, 4))

                    # ── Business-validation columns ───────────────────────────
                    # Units of demand we FAILED to capture (business opportunity gap)
                    demand_gap = int(np.random.randint(2, 8)) if stockout else 0

                    # What fraction of total demand did we actually fulfil?
                    total_demand        = qty + demand_gap
                    fulfillment_rate    = round(qty / total_demand * 100, 1) if total_demand > 0 else 100.0

                    # Estimated total area demand (our sales + unmet + competitor share ~25%)
                    competitor_share    = int(np.random.poisson(max(expected * 0.25, 1)))
                    total_area_demand   = qty + demand_gap + competitor_share

                    # Our market share within the catchment area
                    market_share        = round(qty / total_area_demand * 100, 1) if total_area_demand > 0 else 0.0

                    # Revenue lost due to stockout
                    price_this_txn      = round(sku["price"] * np.random.uniform(0.95, 1.05), 2)
                    revenue_lost        = round(demand_gap * price_this_txn, 2)

                    # Sales velocity index (100 = on-plan, >100 = selling faster than baseline)
                    sales_velocity      = round((qty / (sku["base_demand"] * sm)) * 100, 1) if (sku["base_demand"] * sm) > 0 else 100.0

                    rows.append({
                        # ── Core transactional fields ─────────────────────────
                        "timestamp":           ts,
                        "store_id":            store_id,
                        "sku_id":              sku_id,
                        "quantity_sold":       qty,
                        "price_at_sale":       price_this_txn,
                        "stockout_flag":       stockout,
                        "weather_condition":   weather,
                        "temperature_celsius": temperature,
                        "public_holiday_flag": is_holiday,
                        "local_event_flag":    is_event,
                        "is_weekend":          is_weekend,
                        "day_of_week":         dow,
                        "hour_of_day":         hour,
                        # ── Business-validation fields ────────────────────────
                        "demand_gap_units":     demand_gap,
                        "fulfillment_rate_pct": fulfillment_rate,
                        "total_area_demand":    total_area_demand,
                        "market_share_pct":     market_share,
                        "revenue_lost_inr":     revenue_lost,
                        "sales_velocity_idx":   sales_velocity,
                    })

    df = (
        pd.DataFrame(rows)
        .sort_values(["store_id","sku_id","timestamp"])
        .reset_index(drop=True)
    )
    return df


# ── CLI ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = generate_qcommerce_data()
    df.to_csv("synthetic_data.csv", index=False)
    print(f"✅  Saved synthetic_data.csv  →  {len(df):,} rows × {df.shape[1]} columns")
    print("\nNew business-validation columns:")
    biz_cols = ["demand_gap_units","fulfillment_rate_pct","total_area_demand",
                "market_share_pct","revenue_lost_inr","sales_velocity_idx"]
    print(df[biz_cols].describe().round(2).to_string())
