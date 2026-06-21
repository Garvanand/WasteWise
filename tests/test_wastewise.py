import pytest
import math
from datetime import datetime
from server.intelligence.transfer_learning import (
    cluster_bins, 
    transfer_fill_curve, 
    FillCurve,
    recalibrate_from_collection_log,
    score_collection_priority
)
from server.intelligence.ortools_routing import ORToolsVRPEngine
from server.database.import_logs import import_historical_logs
from server.agentos.mesh_api import AgentOSMeshReader, classify_dumping_cause
import requests

# --- FIXTURES ---

@pytest.fixture
def synthetic_bins():
    return [
        {"bin_id": "b1", "has_sensor": True, "bin_type": "market", "avg_daily_volume_from_logs": 800, "distance_to_nearest_anchor_km": 0.0, "population_density_in_radius": 5000, "event_calendar_proximity_score": 0.9},
        {"bin_id": "b2", "has_sensor": False, "bin_type": "market", "avg_daily_volume_from_logs": 750, "distance_to_nearest_anchor_km": 0.1, "population_density_in_radius": 5000, "event_calendar_proximity_score": 0.9},
        {"bin_id": "b3", "has_sensor": False, "bin_type": "residential", "avg_daily_volume_from_logs": 200, "distance_to_nearest_anchor_km": 1.5, "population_density_in_radius": 1500, "event_calendar_proximity_score": 0.1},
        {"bin_id": "b4", "has_sensor": False, "bin_type": "residential", "avg_daily_volume_from_logs": 210, "distance_to_nearest_anchor_km": 5.0, "population_density_in_radius": 1400, "event_calendar_proximity_score": 0.1},
    ]

@pytest.fixture
def degenerate_bins():
    return [
        {"bin_id": f"b{i}", "has_sensor": False, "bin_type": "residential", "avg_daily_volume_from_logs": 200, "distance_to_nearest_anchor_km": 9.9, "population_density_in_radius": 1000, "event_calendar_proximity_score": 0.1}
        for i in range(10)
    ]

# --- 1. CLUSTERING TESTS ---

def test_cluster_bins_anchor_constraint(synthetic_bins):
    # Force n_clusters=3. We only have 1 sensor (b1), so at least 2 clusters will be anchorless.
    res = cluster_bins(synthetic_bins, n_clusters=3)
    
    # All bins should end up in the same cluster as b1 eventually due to merge logic
    anchor_cluster_id = res['cluster_map']['b1']
    for bin_id, c_id in res['cluster_map'].items():
        assert c_id == anchor_cluster_id, f"Bin {bin_id} was not merged into the anchor cluster."
        
    # Sensor recommendations should have been generated for the anchorless clusters
    assert len(res['sensor_recommendations']) >= 1
    assert "0 anchors" in res['sensor_recommendations'][0]['reason']

def test_cluster_bins_degenerate_state(degenerate_bins):
    # Zero sensors in ward
    res = cluster_bins(degenerate_bins, n_clusters=2)
    assert res.get("is_degenerate") is True
    assert res['sensor_recommendations'][0]['bin_id'] == "ALL"

# --- 2. LEARNING & RECALIBRATION TESTS ---

def test_transfer_fill_curve():
    def mock_anchor_curve(hours, dow, event):
        return 0.1 * hours # 10% per hour
        
    anchor_curve_obj = FillCurve(mock_anchor_curve)
    anchor_bin = {"avg_daily_volume_from_logs": 1000}
    
    # Target bin produces 50% of the volume of the anchor
    target_bin = {"avg_daily_volume_from_logs": 500, "ewma_correction_factor": 1.0}
    
    transferred = transfer_fill_curve(anchor_curve_obj, target_bin, anchor_bin)
    
    # At 10 hours, anchor is at 100%. Target should be at 50%.
    assert transferred(10, 1, 0) == 0.5

def test_recalibrate_from_collection_log():
    # If the model under-predicted (worker reported overflow), EWMA factor should INCREASE
    new_factor = recalibrate_from_collection_log(1.0, 0.6, "under_predicted_overflow")
    assert new_factor > 1.0
    
    # If the model over-predicted (worker reported empty), EWMA factor should DECREASE
    new_factor = recalibrate_from_collection_log(1.0, 0.9, "over_predicted_underfull")
    assert new_factor < 1.0
    
    # If accurate, EWMA should remain stable
    new_factor = recalibrate_from_collection_log(1.2, 0.8, "accurate")
    # alpha=0.2, signal=1.0. new = (0.2*1.0) + (0.8*1.2) = 0.2 + 0.96 = 1.16 (moves slightly towards 1.0)
    assert math.isclose(new_factor, 1.16, abs_tol=0.01)

# --- 3. OR-TOOLS ROUTING INTEGRATION TEST ---

def test_route_optimization_constraints():
    trucks = [
        {"id": "T1", "capacity_liters": 10000, "shift_mins": 480, "lat": 12.9, "lng": 77.5},
        {"id": "T2", "capacity_liters": 10000, "shift_mins": 480, "lat": 12.9, "lng": 77.5},
        {"id": "T3", "capacity_liters": 10000, "shift_mins": 480, "lat": 12.9, "lng": 77.5}
    ]
    
    # 50 bins. Total demand = 30000. Exactly matches total fleet capacity.
    # 5 bins are critical (>95%)
    target_bins = []
    for i in range(50):
        fill = 0.98 if i < 5 else 0.5
        target_bins.append({
            "id": f"B_{i}", "lat": 12.9 + (i*0.001), "lng": 77.5 + (i*0.001),
            "demand_liters": 600, "predicted_fill_pct": fill
        })
        
    engine = ORToolsVRPEngine(trucks)
    manifest = engine.optimize(target_bins)
    
    # Verify no capacity violations string
    assert "WARNING: No valid route found" not in manifest
    
    # Verify all critical bins are included
    for i in range(5):
        assert f"Bin B_{i}" in manifest
        assert "[CRITICAL: OVERFLOWING]" in manifest

# --- 4. HISTORICAL PAPER-LOG BACKFILL TEST ---

def test_historical_import_distribution():
    # import_historical_logs is currently hardcoded with MOCK DATA inside the function 
    # to distribute 45000L and 42000L across 120 bins. 
    # We will just call it and verify the sum of the estimated volumes for the route matches the input aggregate.
    
    # The mock distributes 45000 liters for Date 1 and 42000 for Date 2.
    generated_logs = import_historical_logs("dummy.csv", "ward_123")
    
    date1_logs = [log for log in generated_logs if log['collected_at'] == datetime(2025, 10, 12)]
    date1_sum = sum(log['estimated_volume_liters'] for log in date1_logs)
    
    # Because of integer truncation, the sum will be slightly less than 45000, but should be > 44900
    assert 44900 < date1_sum <= 45000

# --- 5. MESH GRACEFUL DEGRADATION TEST ---

def test_terralens_graceful_degradation(monkeypatch):
    mesh = AgentOSMeshReader()
    
    # Force requests.get to throw a ConnectionError
    def mock_get(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Mesh network unreachable")
        
    monkeypatch.setattr(requests, "get", mock_get)
    
    # It should catch the error and return an empty array, NOT throw an exception
    result = mesh.poll_terralens_sites("ward_42", [])
    assert result == []

def test_terralens_classification():
    # Coverage Gap (no bins nearby)
    dumping_site = {"lat": 12.9, "lng": 77.5}
    bins = [{"id": "b1", "lat": 13.9, "lng": 78.5}] # Very far
    res = classify_dumping_cause(dumping_site, bins)
    assert res['classification'] == "coverage_gap"
    
    # Capacity Gap (bin nearby, but chronically full)
    bins = [{"id": "b1", "lat": 12.9001, "lng": 77.5001, "historical_overflow_rate": 0.8}]
    res = classify_dumping_cause(dumping_site, bins)
    assert res['classification'] == "capacity_gap"
    
    # Behavioral (bin nearby, empty)
    bins = [{"id": "b1", "lat": 12.9001, "lng": 77.5001, "historical_overflow_rate": 0.1, "avg_daily_volume_from_logs": 100, "capacity_liters": 1000}]
    res = classify_dumping_cause(dumping_site, bins)
    assert res['classification'] == "behavioral"
