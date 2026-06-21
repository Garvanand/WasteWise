"""
WasteWise Seeding Script.
Generates 1 Ward, 500 Bins, and randomly assigns 40 as Anchor Bins (Sensors).
"""
import uuid
import random
from datetime import datetime, timedelta

def generate_synthetic_ward_data():
    """Returns a tuple of mock data to seed the MVP."""
    ward_id = f"ward_{uuid.uuid4().hex[:8]}"
    ward = {
        "id": ward_id,
        "name": "Ward 42 - Indiranagar",
        "polygon_geom": "POLYGON((...))" # Omitted raw WKT for brevity
    }
    
    bins = []
    # Generate 500 bins in a ~2km x 2km grid
    base_lat, base_lng = 12.9716, 77.5946
    
    bin_types = ["residential", "market", "school", "mixed"]
    weights = [0.6, 0.2, 0.05, 0.15]
    
    for i in range(500):
        lat = base_lat + random.uniform(-0.02, 0.02)
        lng = base_lng + random.uniform(-0.02, 0.02)
        btype = random.choices(bin_types, weights=weights)[0]
        
        bins.append({
            "id": f"bin_{i:04d}",
            "ward_id": ward_id,
            "location": f"POINT({lng} {lat})",
            "capacity_liters": random.choice([240, 660, 1100]),
            "bin_type": btype,
            "has_sensor": False
        })
        
    # Select 40 anchor bins (5-8% coverage)
    anchors = random.sample(bins, 40)
    for a in anchors:
        a["has_sensor"] = True
        
    return ward, bins

if __name__ == "__main__":
    ward, bins = generate_synthetic_ward_data()
    print(f"Generated Ward: {ward['name']}")
    print(f"Total Bins: {len(bins)}")
    print(f"Anchor Bins (Sensors): {sum(1 for b in bins if b['has_sensor'])}")
