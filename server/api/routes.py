"""
WasteWise API Routes.
"""
from fastapi import APIRouter, Request
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
import pandas as pd
import numpy as np
from ..intelligence.graph import build_wastewise_graph, WasteState

router = APIRouter()
templates = Jinja2Templates(directory="server/templates")

@router.get("/dashboard", response_class=HTMLResponse)
def get_dashboard(request: Request):
    return templates.TemplateResponse("dashboard.html", {"request": request})

@router.post("/api/v1/wastewise/wards/{ward_id}/generate-routes")
def generate_daily_routes(ward_id: str):
    """
    Executes the LangGraph pipeline to generate today's collection routes.
    """
    # 1. Mock DB Fetch: Get all bins for this ward
    # We create a synthetic dataframe matching the expected schema
    num_bins = 500
    mock_bins_df = pd.DataFrame({
        "bin_id": [f"bin_{i:04d}" for i in range(num_bins)],
        "lat": np.random.uniform(12.95, 12.99, num_bins),
        "lng": np.random.uniform(77.57, 77.61, num_bins),
        "capacity_liters": np.random.choice([240, 660, 1100], num_bins),
        "days_since_collection": np.random.uniform(0.5, 5.0, num_bins)
    })
    
    # 2. Initialize State
    initial_state = WasteState(
        ward_id=ward_id,
        current_time=pd.Timestamp.now(),
        bins_df=mock_bins_df,
        predicted_fill_df=pd.DataFrame(),
        priority_df=pd.DataFrame(),
        routes=[],
        terralens_waypoints=[],
        officer_brief=""
    )
    
    # 3. Execute Graph
    graph = build_wastewise_graph()
    final_state = graph.invoke(initial_state)
    
    # 4. Format Response
    brief_dict = final_state["officer_brief"]
    
    return {
        "ward_id": ward_id,
        "brief": brief_dict["summary"],
        "sensor_recommendations": brief_dict.get("sensor_recommendations"),
        "total_high_risk_bins": len(final_state["priority_df"]),
        "routes": [
            {
                "truck_id": r["truck_id"],
                "total_bins": len(r["bins"]),
                "load_liters": round(r["load_liters"], 2),
                "waypoints": r.get("waypoints", 0)
            } for r in final_state["routes"]
        ]
    }
