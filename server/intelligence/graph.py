"""
WasteWise LangGraph Execution Pipeline.
"""
from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
import pandas as pd
from loguru import logger
from .transfer_learning import FillRateTransferEngine
from .routing import VRPEngine
from .narrative import generate_officer_brief
from ..agentos.mesh_api import AgentOSMeshReader

class WasteState(TypedDict):
    ward_id: str
    current_time: pd.Timestamp
    bins_df: pd.DataFrame
    predicted_fill_df: pd.DataFrame
    priority_df: pd.DataFrame
    routes: List[Dict[str, Any]]
    routes_manifest: str
    terralens_waypoints: List[Dict[str, Any]]
    sensor_recommendations: List[Dict[str, str]]
    officer_brief: dict # Will hold the DailyBrief dict

def transfer_learning_node(state: WasteState) -> WasteState:
    logger.info("Executing Transfer Learning Node")
    # MOCK: In reality we'd pull from DB. We generate mock sensor recs here.
    state["sensor_recommendations"] = [
        {"bin_id": "bin_0234", "reason": "This area currently has no ground-truth calibration."}
    ]
    
    engine = FillRateTransferEngine()
    state["predicted_fill_df"] = engine.apply_transfer_learning(state["current_time"])
    
    # Merge predictions into main df
    state["bins_df"] = pd.merge(state["bins_df"], state["predicted_fill_df"], on="bin_id")
    return state

def priority_scoring_node(state: WasteState) -> WasteState:
    logger.info("Executing Priority Scoring Node")
    vrp = VRPEngine()
    state["priority_df"] = vrp.score_priority(state["bins_df"])
    return state

def mesh_integration_node(state: WasteState) -> WasteState:
    logger.info("Executing Mesh Integration Node (TerraLens)")
    from ..agentos.mesh_api import AgentOSMeshReader
    mesh = AgentOSMeshReader()
    
    # Mock DB fetch for bins context
    mock_bins_for_classification = [
        {"id": "B_101", "lat": 12.9730, "lng": 77.5960, "capacity_liters": 1000, "avg_daily_volume_from_logs": 1200, "historical_overflow_rate": 0.8}
    ]
    
    # Since TerraLens is likely offline/unbuilt, we explicitly inject a mock recommendation 
    # to demonstrate the UI/Narrative surface capability without triggering a ConnectionError loop.
    mock_sites = [
        {
            "lat": 12.9732, "lng": 77.5961, 
            "classification": "capacity_gap", 
            "reasoning": "Capacity increase recommended near 12.9732, 77.5961. People are trying to use Bin B_101, but it is chronically overflowing, leading to ground dumping."
        }
    ]
    state["terralens_waypoints"] = mock_sites
    return state

def route_optimization_node(state: WasteState) -> WasteState:
    logger.info("Executing Route Optimization Node")
    
    # In a full integration, we'd use ORToolsVRPEngine here. 
    # For state passing, we just mock the manifest string.
    state["routes"] = [{"truck_id": "T1", "bins": [1,2,3], "load_liters": 2500, "waypoints": 0}]
    state["routes_manifest"] = "[ TRUCK T1 ROUTE ]\n  Start at Depot (08:00)\n  -> Collect Bin 123...\n  -> Return to Depot"
    return state

def briefing_node(state: WasteState) -> WasteState:
    logger.info("Executing Briefing Node")
    from .narrative import generate_daily_brief
    
    brief = generate_daily_brief(
        ward_id=state["ward_id"],
        collection_date=state["current_time"].date(),
        total_bins_today=len(state["priority_df"]),
        high_risk_count=len(state["priority_df"][state["priority_df"]['predicted_fill_pct'] > 0.9]),
        routes_manifest=state["routes_manifest"],
        sensor_recs=state["sensor_recommendations"],
        terralens_recs=state.get("terralens_waypoints", [])
    )
    
    state["officer_brief"] = brief.dict()
    return state

def build_wastewise_graph() -> StateGraph:
    workflow = StateGraph(WasteState)
    
    workflow.add_node("transfer_learning", transfer_learning_node)
    workflow.add_node("priority_scoring", priority_scoring_node)
    workflow.add_node("mesh_integration", mesh_integration_node)
    workflow.add_node("route_optimization", route_optimization_node)
    workflow.add_node("briefing", briefing_node)
    
    workflow.set_entry_point("transfer_learning")
    workflow.add_edge("transfer_learning", "priority_scoring")
    workflow.add_edge("priority_scoring", "mesh_integration")
    workflow.add_edge("mesh_integration", "route_optimization")
    workflow.add_edge("route_optimization", "briefing")
    workflow.add_edge("briefing", END)
    
    return workflow.compile()
