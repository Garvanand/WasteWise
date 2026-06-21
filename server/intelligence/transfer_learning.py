"""
WasteWise Core Mechanisms.
Implements the core technical novelty: Fill-Rate Transfer Learning, Sparse Sensor Clustering,
Daily EWMA Recalibration, and Priority Scoring.
"""
from typing import List, Dict, Any, Callable
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from loguru import logger

# --- PART A: Bin Clustering ---

def cluster_bins(bins: List[Dict[str, Any]], n_clusters: int = 15) -> Dict[str, Any]:
    """
    Groups non-sensor bins with anchor bins based on structural features.
    
    Why K-Means? 
    For a municipal ward MVP (500-1000 bins), K-Means is computationally trivial (O(n))
    and allows us to force a predefined number of service zones (clusters). Hierarchical 
    clustering provides better spatial grouping without predefined K, but K-Means with 
    constraint-handling (post-processing zero-anchor clusters) yields highly operational,
    predictable zones for transfer learning.
    
    Feature Vector:
    - bin_type (one-hot encoded)
    - avg_daily_volume_from_logs
    - distance_to_nearest_anchor_km
    - population_density_in_radius
    - event_calendar_proximity_score
    """
    df = pd.DataFrame(bins)
    
    # 1. Feature Engineering
    # One-hot encode bin_type
    encoded_types = pd.get_dummies(df['bin_type'], prefix='type')
    
    features = pd.concat([
        encoded_types,
        df[['avg_daily_volume_from_logs', 'distance_to_nearest_anchor_km', 
            'population_density_in_radius', 'event_calendar_proximity_score']]
    ], axis=1).fillna(0)
    
    # 2. Scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)
    
    # 3. K-Means Clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    df['cluster_id'] = kmeans.fit_predict(X_scaled)
    
    # 4. Constraint Handling: Zero-Anchor Clusters
    # Every cluster MUST have at least one sensor-equipped anchor bin.
    sensor_df = df[df['has_sensor'] == True]
    
    if len(sensor_df) == 0:
        logger.error("DEGENERATE STATE: Zero sensors in ward. Falling back to global municipal heuristic.")
        return {
            "cluster_map": dict(zip(df['bin_id'], df['cluster_id'])),
            "sensor_recommendations": [{"bin_id": "ALL", "reason": "Zero sensors detected in ward. Entire network requires ground-truth."}],
            "is_degenerate": True
        }
        
    cluster_anchors = sensor_df.groupby('cluster_id').size()
    
    sensor_recommendations = []
    
    for cluster_id in range(n_clusters):
        if cluster_id not in cluster_anchors or cluster_anchors[cluster_id] == 0:
            # 4a. Flag for manual sensor placement (The centroid bin of this blind spot)
            cluster_bins_df = df[df['cluster_id'] == cluster_id]
            if not cluster_bins_df.empty:
                centroid_idx = cluster_bins_df.index[0] # Simplification for MVP: just pick the first
                sensor_recommendations.append({
                    "bin_id": df.loc[centroid_idx, 'bin_id'],
                    "reason": f"Cluster {cluster_id} has 0 anchors. High priority for new sensor installation."
                })
                
                # 4b. Merge with nearest cluster that HAS an anchor
                # We find the nearest anchor bin to this centroid and adopt its cluster
                nearest_anchor = df[df['has_sensor'] == True].sort_values(
                    by='distance_to_nearest_anchor_km'
                ).iloc[0]
                new_cluster_id = nearest_anchor['cluster_id']
                df.loc[df['cluster_id'] == cluster_id, 'cluster_id'] = new_cluster_id
                logger.warning(f"Merged anchorless Cluster {cluster_id} into Cluster {new_cluster_id}")

    cluster_map = dict(zip(df['bin_id'], df['cluster_id']))
    return {
        "cluster_map": cluster_map,
        "sensor_recommendations": sensor_recommendations
    }


# --- PART B: Fill Curve Transfer ---

class FillCurve:
    """Represents a callable function returning fill percentage."""
    def __init__(self, base_rate_func: Callable[[float, int, float], float]):
        self.base_rate_func = base_rate_func
        
    def __call__(self, hours_since_collection: float, day_of_week: int, event_proximity: float) -> float:
        return self.base_rate_func(hours_since_collection, day_of_week, event_proximity)

def transfer_fill_curve(anchor_curve: FillCurve, target_bin: Dict[str, Any], anchor_bin: Dict[str, Any]) -> FillCurve:
    """
    Scales the anchor's observed fill curve onto a non-sensor target bin.
    Uses the ratio of historical avg_daily_volume_from_logs (from digitized paper logs)
    as the primary magnitude scaling factor, while preserving structural temporality 
    (day-of-week, event effects).
    """
    vol_target = target_bin.get('avg_daily_volume_from_logs', 1.0)
    vol_anchor = anchor_bin.get('avg_daily_volume_from_logs', 1.0)
    
    # The key trick: we know the target bin historically produces X% of the volume of the anchor.
    # We map the real-time velocity of the anchor using this ratio.
    volume_ratio = vol_target / max(vol_anchor, 0.01) # prevent div/0
    
    def transferred_curve(hours_since: float, dow: int, event_prox: float) -> float:
        # Base curve execution
        base_fill = anchor_curve(hours_since, dow, event_prox)
        # Apply volume ratio scaling
        scaled_fill = base_fill * volume_ratio
        
        # Apply the target bin's specific local correction factor (from Daily Recalibration)
        correction_factor = target_bin.get('ewma_correction_factor', 1.0)
        
        return min(scaled_fill * correction_factor, 1.5) # Cap at 150% (overflowing)
        
    return FillCurve(transferred_curve)


# --- PART C: Daily Recalibration ---

def recalibrate_from_collection_log(current_correction_factor: float, predicted_fill: float, actual_outcome: str) -> float:
    """
    Updates the Exponentially-Weighted Moving Average (EWMA) correction factor for a bin.
    Avoids full model retraining by applying a fast, continuous adjustment to local predictions
    based on yesterday's physical reality (collection logs).
    
    Decay Rate (Alpha) = 0.2
    Reasoning: Garbage fill rates are noisy (a single wedding can spike volume).
    An alpha of 0.2 provides smooth adaptation over ~5 collections. It reacts fast enough
    to correct systematic under-predictions (preventing chronic overflow) but doesn't 
    over-index on a single anomalous day.
    """
    ALPHA = 0.2
    
    # Determine the target correction signal based on qualitative observation
    if actual_outcome == "under_predicted_overflow":
        # Worker arrived and bin was overflowing, but we predicted < 100%
        # The model needs to predict HIGHER fill rates for this bin.
        # We target a massive correction (e.g., 1.5x)
        signal = 1.5
    elif actual_outcome == "over_predicted_underfull":
        # Worker arrived to an empty bin, but we predicted > 80%
        # The model needs to predict LOWER fill rates.
        signal = 0.6
    elif actual_outcome == "accurate":
        # Prediction was relatively aligned with reality
        signal = 1.0
    else:
        signal = 1.0
        
    # EWMA Update: new_factor = (alpha * signal) + ((1 - alpha) * old_factor)
    new_factor = (ALPHA * signal) + ((1 - ALPHA) * current_correction_factor)
    
    # Constrain the factor to prevent runaway feedback loops
    return max(0.5, min(new_factor, 3.0))


# --- PART D: Priority Scoring ---

def score_collection_priority(predicted_fill_pct: float, hours_since_last_collection: float, event_proximity_score: float) -> float:
    """
    Computes a Priority Score combining predictive fill, hygiene limits, and local events.
    Higher score = needs collection immediately.
    """
    # 1. Fill Penalty (Exponential)
    # 50% full = 0.25 priority. 100% full = 1.0 priority. 120% full = 1.44 priority.
    # Exponential scaling heavily penalizes bins approaching/exceeding 100%.
    fill_score = (predicted_fill_pct ** 2)
    
    # 2. Hygiene Floor (Linear)
    # Even if predicted fill is low, trash rotting for 5 days is a public health hazard.
    # Add a base score that grows with time. (e.g. 72 hours = +0.72)
    hygiene_score = hours_since_last_collection / 100.0 
    
    # 3. Overflow Risk Boost (Multiplier)
    # If a festival is happening near this bin (event_proximity_score > 0), the risk
    # of sudden unexpected spikes is high. We boost priority by up to 30%.
    event_multiplier = 1.0 + (event_proximity_score * 0.3)
    
    priority = (fill_score + hygiene_score) * event_multiplier
    return priority


# --- EXAMPLE INVOCATIONS ---

if __name__ == "__main__":
    # 1. Synthetic Data for Clustering
    synthetic_bins = [
        {"bin_id": "b1", "has_sensor": True, "bin_type": "market", "avg_daily_volume_from_logs": 800, "distance_to_nearest_anchor_km": 0.0, "population_density_in_radius": 5000, "event_calendar_proximity_score": 0.9},
        {"bin_id": "b2", "has_sensor": False, "bin_type": "market", "avg_daily_volume_from_logs": 750, "distance_to_nearest_anchor_km": 0.1, "population_density_in_radius": 5000, "event_calendar_proximity_score": 0.9},
        {"bin_id": "b3", "has_sensor": False, "bin_type": "residential", "avg_daily_volume_from_logs": 200, "distance_to_nearest_anchor_km": 1.5, "population_density_in_radius": 1500, "event_calendar_proximity_score": 0.1},
        # b4 creates a zero-anchor cluster conceptually due to distance
        {"bin_id": "b4", "has_sensor": False, "bin_type": "residential", "avg_daily_volume_from_logs": 210, "distance_to_nearest_anchor_km": 5.0, "population_density_in_radius": 1400, "event_calendar_proximity_score": 0.1},
    ]
    
    print("--- PART A: Clustering ---")
    cluster_result = cluster_bins(synthetic_bins, n_clusters=2)
    print(f"Cluster Map: {cluster_result['cluster_map']}")
    print(f"Sensor Recommendations: {cluster_result['sensor_recommendations']}\n")
    
    # 2. Synthetic Data for Curve Transfer
    print("--- PART B: Curve Transfer ---")
    def mock_anchor_curve(hours, dow, event):
        return (hours * 0.05) + (event * 0.1)
        
    anchor_curve_obj = FillCurve(mock_anchor_curve)
    target_bin_meta = synthetic_bins[1] # b2: similar to b1
    anchor_bin_meta = synthetic_bins[0] # b1: anchor
    
    target_curve = transfer_fill_curve(anchor_curve_obj, target_bin_meta, anchor_bin_meta)
    print(f"Anchor Fill at 10h: {anchor_curve_obj(10, 1, 0.9):.2f}")
    print(f"Target Fill at 10h: {target_curve(10, 1, 0.9):.2f}\n")
    
    # 3. Synthetic Data for Recalibration
    print("--- PART C: Daily Recalibration ---")
    current_ewma = 1.0
    new_ewma = recalibrate_from_collection_log(current_ewma, 0.6, "under_predicted_overflow")
    print(f"Old EWMA: {current_ewma} -> Overflow -> New EWMA: {new_ewma:.2f}\n")
    
    # 4. Synthetic Data for Priority Scoring
    print("--- PART D: Priority Scoring ---")
    score_critical = score_collection_priority(predicted_fill_pct=1.1, hours_since_last_collection=24, event_proximity_score=0.9)
    score_hygiene = score_collection_priority(predicted_fill_pct=0.2, hours_since_last_collection=96, event_proximity_score=0.1)
    print(f"Critical Bin Score (110% full, Event nearby): {score_critical:.2f}")
    print(f"Hygiene Bin Score (20% full, 4 days old): {score_hygiene:.2f}")
