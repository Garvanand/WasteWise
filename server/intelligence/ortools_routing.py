"""
WasteWise OR-Tools Routing Engine.
Replaces the Greedy Nearest-Neighbor heuristic with Google's VRP solver.
"""
from typing import List, Dict, Any
import numpy as np
import math
from loguru import logger
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

def haversine(lat1, lon1, lat2, lon2):
    """Calculate great circle distance (km)."""
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = math.sin(dlat/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon/2)**2
    c = 2 * math.asin(math.sqrt(a)) 
    r = 6371 
    return c * r

class ORToolsVRPEngine:
    """
    Design Decision: Full OR-Tools VRP vs Time Windows (MVP Context)
    
    In Silicon Valley logistics (e.g., FedEx), hard time windows are strictly enforced. 
    For Indian municipal waste, setting a hard time window (e.g., "Bin 42 must be collected 
    between 09:00 and 09:15") is an operational fantasy. Traffic, unpredictable loading times, 
    and informal market crowds make precision impossible.
    
    If we enforced hard time windows, OR-Tools would aggressively drop bins because it mathematically 
    couldn't guarantee a 15-minute SLA, leading to severe overflow the next day.
    
    Tradeoff for MVP: We treat time windows purely as soft upper-bound constraints (shifts).
    We define a 'Shift Duration' (e.g., 480 minutes) that the truck cannot exceed, but we DO NOT 
    force bins to be collected at specific times. The only true mandate is: "Empty the bin before 
    the shift ends." This aligns the optimizer with actual ground reality.
    """
    
    def __init__(self, trucks: List[Dict[str, Any]]):
        self.trucks = trucks # e.g. [{'id': 'T1', 'capacity': 15000, 'shift_mins': 480, 'lat': 12.9, 'lng': 77.5}]
        self.num_vehicles = len(trucks)
        self.depot_index = 0 # Assume all start/end at index 0
        
    def create_data_model(self, target_bins: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Creates the distance, time, and demand matrices for OR-Tools.
        Index 0 is the Depot.
        """
        data = {}
        data['num_vehicles'] = self.num_vehicles
        data['depot'] = self.depot_index
        data['vehicle_capacities'] = [t['capacity_liters'] for t in self.trucks]
        
        # Build node list: Depot + Target Bins
        nodes = [{'id': 'depot', 'lat': self.trucks[0]['lat'], 'lng': self.trucks[0]['lng'], 'demand': 0, 'priority': 0.0}]
        nodes.extend(target_bins)
        data['nodes'] = nodes
        
        # Demands array
        data['demands'] = [int(n.get('demand_liters', 0)) for n in nodes]
        
        num_nodes = len(nodes)
        data['distance_matrix'] = []
        data['time_matrix'] = []
        
        # Construct matrices
        for i in range(num_nodes):
            dist_row = []
            time_row = []
            for j in range(num_nodes):
                if i == j:
                    dist_row.append(0)
                    time_row.append(0)
                else:
                    dist_km = haversine(nodes[i]['lat'], nodes[i]['lng'], nodes[j]['lat'], nodes[j]['lng'])
                    # We multiply by 1000 to use integer meters (OR-Tools requires integers)
                    dist_row.append(int(dist_km * 1000))
                    
                    # Assume 15 km/h urban speed -> 250 meters per minute
                    travel_time_mins = int((dist_km * 1000) / 250)
                    # Add 5 mins fixed loading time per bin (0 for depot)
                    loading_time = 5 if j != 0 else 0
                    time_row.append(travel_time_mins + loading_time)
                    
            data['distance_matrix'].append(dist_row)
            data['time_matrix'].append(time_row)
            
        return data

    def optimize(self, target_bins: List[Dict[str, Any]]) -> str:
        """Runs the OR-Tools VRP Solver and formats the output."""
        data = self.create_data_model(target_bins)
        
        # 1. Instantiate Routing Index Manager & Model
        manager = pywrapcp.RoutingIndexManager(len(data['distance_matrix']), data['num_vehicles'], data['depot'])
        routing = pywrapcp.RoutingModel(manager)
        
        # 2. Distance Callback
        def distance_callback(from_index, to_index):
            return data['distance_matrix'][manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]
        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)
        
        # 3. Capacity Constraint
        def demand_callback(from_index):
            return data['demands'][manager.IndexToNode(from_index)]
        demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
        routing.AddDimensionWithVehicleCapacity(
            demand_callback_index,
            0,  # null capacity slack
            data['vehicle_capacities'],
            True,  # start cumul to zero
            'Capacity'
        )
        
        # 4. Time/Shift Constraint
        def time_callback(from_index, to_index):
            return data['time_matrix'][manager.IndexToNode(from_index)][manager.IndexToNode(to_index)]
        time_callback_index = routing.RegisterTransitCallback(time_callback)
        
        # Define max shift time (e.g., 480 minutes = 8 hours)
        max_shift_minutes = self.trucks[0].get('shift_mins', 480)
        routing.AddDimension(
            time_callback_index,
            30,  # Allow up to 30 mins wait time slack
            max_shift_minutes, 
            False,  # Don't force cumul to zero (though start is 0)
            'Time'
        )
        
        # 5. The Critical Override: Priority Penalty Disjunctions
        # High-priority overflow bins MUST be included, even if they aren't distance optimal.
        # Bins < 95% full can be dropped (for a massive penalty) if capacity/time runs out.
        # Bins >= 95% full are NOT added as disjunctions. They become mathematically mandatory.
        
        penalty = 100000 # High cost to drop a node
        for node in range(1, len(data['nodes'])):
            bin_data = data['nodes'][node]
            fill_pct = bin_data.get('predicted_fill_pct', 0.0)
            
            if fill_pct >= 0.95:
                # MANDATORY INCLUSION. If OR-Tools cannot fit this due to capacity or shift limits,
                # it will return no solution (which triggers a fallback or fleet scaling alert).
                pass
            else:
                # OPTIONAL. The solver can drop this node and pay the penalty.
                routing.AddDisjunction([manager.NodeToIndex(node)], penalty)

        # 6. Solve
        search_parameters = pywrapcp.DefaultRoutingSearchParameters()
        search_parameters.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        search_parameters.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        search_parameters.time_limit.FromSeconds(3) # Bound MVP solve time
        
        logger.info("Executing OR-Tools VRP Solver...")
        solution = routing.SolveWithParameters(search_parameters)
        
        if not solution:
            return "WARNING: No valid route found. Fleet capacity or shift lengths strictly violated by mandatory 95%+ bins."
            
        return self._format_officer_route_sheet(data, manager, routing, solution)

    def _format_officer_route_sheet(self, data, manager, routing, solution) -> str:
        """Converts the internal OR-Tools index sequence into a human-readable manifest."""
        output = "--- WASTEWISE DAILY COLLECTION MANIFEST ---\n"
        
        time_dimension = routing.GetDimensionOrDie('Time')
        
        total_distance = 0
        for vehicle_id in range(data['num_vehicles']):
            index = routing.Start(vehicle_id)
            plan_output = f"\n[ TRUCK {self.trucks[vehicle_id]['id']} ROUTE ]\n"
            plan_output += f"Shift Window: {self.trucks[vehicle_id]['shift_mins']} mins | Capacity: {self.trucks[vehicle_id]['capacity_liters']} L\n"
            
            route_distance = 0
            route_load = 0
            
            while not routing.IsEnd(index):
                node_index = manager.IndexToNode(index)
                bin_data = data['nodes'][node_index]
                
                time_var = time_dimension.CumulVar(index)
                est_arrival_min = solution.Min(time_var)
                
                # Format time string (e.g. 0 min -> 08:00 AM)
                hr = 8 + (est_arrival_min // 60)
                mn = est_arrival_min % 60
                time_str = f"{hr:02d}:{mn:02d}"
                
                if node_index == data['depot']:
                    plan_output += f"  Start at Depot ({time_str})\n"
                else:
                    critical_flag = " [CRITICAL: OVERFLOWING]" if bin_data.get('predicted_fill_pct', 0) >= 0.95 else ""
                    plan_output += f"  -> Collect Bin {bin_data['id']} at ~{time_str} ({bin_data['demand_liters']} L){critical_flag}\n"
                    route_load += data['demands'][node_index]
                    
                previous_index = index
                index = solution.Value(routing.NextVar(index))
                route_distance += routing.GetArcCostForVehicle(previous_index, index, vehicle_id)
                
            # Final Return
            node_index = manager.IndexToNode(index)
            time_var = time_dimension.CumulVar(index)
            est_arrival_min = solution.Min(time_var)
            hr = 8 + (est_arrival_min // 60)
            mn = est_arrival_min % 60
            plan_output += f"  -> Return to Depot ({hr:02d}:{mn:02d})\n"
            
            plan_output += f"Route Stats: Distance: {route_distance/1000:.1f}km | Load: {route_load} L\n"
            output += plan_output
            total_distance += route_distance
            
        return output

# --- EXAMPLE INVOCATION ---
if __name__ == "__main__":
    # Mock Fleet
    trucks = [
        {"id": "KA-01-HW-4521", "capacity_liters": 5000, "shift_mins": 480, "lat": 12.9716, "lng": 77.5946},
        {"id": "KA-01-HW-4522", "capacity_liters": 5000, "shift_mins": 480, "lat": 12.9716, "lng": 77.5946}
    ]
    
    # Mock Priority Scored Bins (From Prompt 02 Part D)
    bins = [
        {"id": "B_101", "lat": 12.9730, "lng": 77.5960, "demand_liters": 1000, "predicted_fill_pct": 0.96}, # Critical (Mandatory)
        {"id": "B_102", "lat": 12.9750, "lng": 77.5910, "demand_liters": 800,  "predicted_fill_pct": 0.85}, # Optional
        {"id": "B_103", "lat": 12.9780, "lng": 77.5990, "demand_liters": 1100, "predicted_fill_pct": 0.99}, # Critical (Mandatory)
        {"id": "B_104", "lat": 12.9810, "lng": 77.5900, "demand_liters": 500,  "predicted_fill_pct": 0.60}, # Optional
        {"id": "B_105", "lat": 12.9850, "lng": 77.5850, "demand_liters": 1200, "predicted_fill_pct": 0.90}, # Optional
    ]
    
    engine = ORToolsVRPEngine(trucks)
    manifest = engine.optimize(bins)
    
    print(manifest)
