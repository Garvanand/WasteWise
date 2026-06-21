"""
WasteWise Routing Engine.
Implements Priority Scoring and Greedy Nearest-Neighbor VRP.
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Any
from loguru import logger

def haversine(lat1, lon1, lat2, lon2):
    """Calculate the great circle distance between two points on the earth."""
    # Convert decimal degrees to radians 
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    # Haversine formula 
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a)) 
    r = 6371 # Radius of earth in kilometers
    return c * r

class VRPEngine:
    def __init__(self):
        pass

    def score_priority(self, bins_df: pd.DataFrame) -> pd.DataFrame:
        """
        Scores bins based on overflow risk and time since last collection.
        bins_df expected cols: ['id', 'predicted_fill_pct', 'days_since_collection']
        """
        logger.info("Computing Priority Scores for bins...")
        
        # Priority = (Fill % ^ 2) * (Days since collection)
        # We square fill % to heavily penalize bins near 100%.
        bins_df['priority_score'] = (bins_df['predicted_fill_pct'] ** 2) * (bins_df['days_since_collection'].clip(lower=1))
        
        # Filter only bins that actually need collection (e.g., > 60% full OR > 3 days old)
        needs_collection = bins_df[(bins_df['predicted_fill_pct'] > 0.6) | (bins_df['days_since_collection'] > 3)].copy()
        
        return needs_collection.sort_values(by='priority_score', ascending=False)

    def optimize_routes(self, target_bins: pd.DataFrame, num_trucks: int, truck_capacity_liters: int, terralens_waypoints: List[Dict[str,Any]]) -> List[Dict[str, Any]]:
        """
        Greedy Nearest-Neighbor heuristic with Capacity Constraints.
        For MVP, we assign bins to trucks iteratively based on distance and remaining capacity.
        """
        logger.info(f"Optimizing routes for {len(target_bins)} bins across {num_trucks} trucks.")
        routes = [{"truck_id": f"truck_{i}", "bins": [], "load_liters": 0, "waypoints": []} for i in range(num_trucks)]
        
        # Simple Greedy Assignment
        unassigned_bins = target_bins.to_dict('records')
        
        # Assign TerraLens dumping sites (waypoints) evenly or to the closest truck 
        # (For MVP, just distribute them)
        for idx, wp in enumerate(terralens_waypoints):
            routes[idx % num_trucks]["waypoints"].append(wp)
            
        truck_idx = 0
        while unassigned_bins:
            current_truck = routes[truck_idx]
            
            # If empty, pick the highest priority bin
            if not current_truck["bins"]:
                best_bin = unassigned_bins.pop(0)
            else:
                # Find nearest neighbor
                last_bin = current_truck["bins"][-1]
                
                best_idx = 0
                min_dist = float('inf')
                for i, b in enumerate(unassigned_bins):
                    dist = haversine(last_bin['lat'], last_bin['lng'], b['lat'], b['lng'])
                    if dist < min_dist:
                        min_dist = dist
                        best_idx = i
                
                best_bin = unassigned_bins.pop(best_idx)
            
            # Check capacity
            # Assuming bin size * fill% = liters to collect
            liters_to_collect = best_bin.get('capacity_liters', 660) * best_bin.get('predicted_fill_pct', 0.8)
            
            if current_truck["load_liters"] + liters_to_collect > truck_capacity_liters:
                # Truck full, put bin back and move to next truck
                unassigned_bins.append(best_bin)
                truck_idx += 1
                if truck_idx >= num_trucks:
                    logger.warning("All trucks full. Some bins unassigned.")
                    break
                continue
                
            current_truck["bins"].append(best_bin)
            current_truck["load_liters"] += liters_to_collect

        return routes
