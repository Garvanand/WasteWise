"""
WasteWise Historical Log Backfill.
Batch script to distribute aggregate route-level historical data down to estimated per-bin records.
"""
import pandas as pd
import numpy as np
from typing import List, Dict
from loguru import logger
import uuid

def import_historical_logs(csv_path: str, ward_id: str, db_session=None):
    """
    Indian municipalities typically possess years of historical paper logs, but they are 
    aggregated at the route/truck level (e.g., "Truck 4 collected Route B on Oct 12: 3000kg").
    
    To train the Fill-Rate Transfer Learning clustering model, we need per-bin baseline estimates.
    This script distributes the route-level aggregate volume down to the bin level based on:
    - Route Sequence membership
    - Bin capacity constraints
    - Bin type weighting (Markets produce more volume than Residential)
    
    LIMITATION NOTICE (HONEST APPROXIMATION):
    This explicitly generates synthetic granular ground-truth from coarse aggregate data.
    The resulting `avg_daily_volume_from_logs` for a bin is a structural estimate, NOT an 
    exact historical measurement. It is intended solely to initialize the K-Means cluster 
    weightings until daily recalibration from the new digitized worker app overwrites it 
    with real observational truth over time.
    """
    logger.info(f"Importing aggregate historical logs from {csv_path} for Ward {ward_id}")
    
    # 1. Load Route Aggregates
    # Expected CSV columns: date, route_number, approx_bins_collected, total_volume_liters
    # df = pd.read_csv(csv_path)
    
    # MOCK DATA for demonstration
    df = pd.DataFrame({
        "date": ["2025-10-12", "2025-10-13"],
        "route_number": ["Route_A", "Route_A"],
        "approx_bins_collected": [120, 115],
        "total_volume_liters": [45000, 42000]
    })
    
    # 2. Fetch Bin Inventory for the routes
    # In reality, fetch from DB: SELECT * FROM bins WHERE ward_id = ...
    route_bins = pd.DataFrame({
        "bin_id": [f"bin_{i}" for i in range(120)],
        "bin_type": ["market"] * 40 + ["residential"] * 80,
        "capacity_liters": [1100] * 40 + [660] * 80
    })
    
    # 3. Define Type Weights
    # Markets structurally generate ~2.5x the volume of residential per square meter
    type_weights = {"market": 2.5, "residential": 1.0, "school": 1.5, "mixed": 1.2}
    route_bins['weight'] = route_bins['bin_type'].map(type_weights) * route_bins['capacity_liters']
    
    total_route_weight = route_bins['weight'].sum()
    
    generated_logs = []
    
    # 4. Distribute Volume
    for _, row in df.iterrows():
        total_vol = row['total_volume_liters']
        date_obj = pd.to_datetime(row['date'])
        
        for _, bin_row in route_bins.iterrows():
            # Calculate this specific bin's proportional share of the route's total volume
            fraction = bin_row['weight'] / total_route_weight
            estimated_bin_vol = int(total_vol * fraction)
            
            generated_logs.append({
                "id": str(uuid.uuid4()),
                "bin_id": bin_row['bin_id'],
                "collected_at": date_obj,
                "collector_id": "historical_import",
                "estimated_volume_liters": estimated_bin_vol,
                "overflowing_boolean": estimated_bin_vol > bin_row['capacity_liters']
            })
            
    logger.info(f"Successfully extrapolated {len(generated_logs)} per-bin estimated collection logs from route aggregates.")
    
    # 5. Insert into Database
    # db_session.bulk_insert_mappings(CollectionLog, generated_logs)
    # db_session.commit()
    
    return generated_logs

if __name__ == "__main__":
    import_historical_logs("mock.csv", "ward_123")
