"""
AgentOS Mesh Integrations.
Cross-agent communication bridging WasteWise and TerraLens (Day 15).
"""
import os
import requests
import math
from typing import List, Dict, Any
from loguru import logger

def haversine(lat1, lon1, lat2, lon2):
    """Calculate great circle distance (km)."""
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    c = 2 * math.asin(math.sqrt(math.sin((lat2-lat1)/2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2-lon1)/2)**2))
    return c * 6371

def classify_dumping_cause(dumping_site: Dict[str, Any], nearby_bins: List[Dict[str, Any]]) -> Dict[str, str]:
    """
    Cross-references satellite-detected dumping sites against the municipal bin network.
    """
    WALKING_DISTANCE_KM = 0.2 # 200 meters is considered a reasonable walking distance
    
    # Filter to bins within walking distance
    local_bins = [b for b in nearby_bins if haversine(dumping_site['lat'], dumping_site['lng'], b['lat'], b['lng']) <= WALKING_DISTANCE_KM]
    
    if not local_bins:
        return {
            "classification": "coverage_gap",
            "reasoning": f"New bin recommended near {dumping_site['lat']:.4f}, {dumping_site['lng']:.4f} — detected dumping pattern suggests a coverage gap. There are no municipal bins within a 200m walking radius."
        }
        
    # Check if local bins are chronically overflowing
    # For MVP, we look at the avg_daily_volume compared to capacity, or a historical overflow_rate > 50%
    chronically_full_bins = [b for b in local_bins if b.get('historical_overflow_rate', 0.0) >= 0.5 or b.get('avg_daily_volume_from_logs', 0) > b.get('capacity_liters', 9999)]
    
    if chronically_full_bins:
        return {
            "classification": "capacity_gap",
            "reasoning": f"Capacity increase recommended near {dumping_site['lat']:.4f}, {dumping_site['lng']:.4f}. People are trying to use Bin {chronically_full_bins[0]['id']}, but it is chronically overflowing, leading to ground dumping."
        }
        
    return {
        "classification": "behavioral",
        "reasoning": f"Behavioral enforcement recommended near {dumping_site['lat']:.4f}, {dumping_site['lng']:.4f}. There is an empty municipal bin within 200m, but citizens are dumping illegally regardless."
    }

class AgentOSMeshReader:
    def __init__(self):
        # We assume TerraLens is running on the mesh network at port 8014
        self.terralens_url = os.getenv("TERRALENS_API_URL", "http://terralens:8014/api/v1")
        self.auth_token = os.getenv("AGENTOSINTERNAL_SERVICE_TOKEN", "internal_dev_token")
        
    def poll_terralens_sites(self, ward_id: str, existing_bins: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Polls TerraLens for satellite-detected illegal dumping.
        Implements Graceful Degradation: if TerraLens is down or unbuilt, fails silently.
        """
        logger.info(f"Attempting to cross-pollinate data with TerraLens for Ward {ward_id}...")
        
        try:
            response = requests.get(
                f"{self.terralens_url}/wards/{ward_id}/dumping-sites",
                headers={"X-AgentOS-Service-Token": self.auth_token},
                timeout=3.0
            )
            response.raise_for_status()
            sites = response.json()
            
            # Enrich sites with classification
            enriched_sites = []
            for site in sites:
                classification = classify_dumping_cause(site, existing_bins)
                site.update(classification)
                enriched_sites.append(site)
                
            return enriched_sites
            
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            logger.warning("Graceful Degradation: TerraLens (Day 15) is unreachable. Skipping dumping site overlays without breaking core routing.")
            return []
        except Exception as e:
            logger.error(f"Unexpected error polling TerraLens: {e}")
            return []
