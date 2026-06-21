"""
WasteWise Operational Narrative Generator.
Translates mathematical output into strictly jargon-free municipal officer language.
"""
import os
from datetime import date
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from loguru import logger
from anthropic import Anthropic

class DailyBrief(BaseModel):
    summary: str
    routes_sheet: str
    sensor_recommendations: Optional[str]

def generate_daily_brief(
    ward_id: str, 
    collection_date: date, 
    total_bins_today: int, 
    high_risk_count: int, 
    routes_manifest: str, 
    sensor_recs: List[Dict[str, str]],
    terralens_recs: List[Dict[str, Any]] = None
) -> DailyBrief:
    """
    Produces the zero-ML-jargon daily briefing for the sanitation officer.
    """
    logger.info(f"Generating Operational Daily Brief for {ward_id}")
    
    # 1. Format the Sensor Recommendations (No jargon)
    sensor_text = ""
    if sensor_recs:
        sensor_text = "RECOMMENDED ACTION: We are less certain about timing in specific areas due to a lack of baseline tracking. "
        sensor_text += "Consider placing new sensors near the following bins to prevent unexpected overflows:\n"
        for rec in sensor_recs:
            sensor_text += f"- Bin {rec['bin_id']} ({rec['reason']})\n"
    
    # 2. Generate the Summary via Claude
    api_key = os.getenv("OPENROUTER_API_KEY")
    
    # Fallback/Mock summary if no key
    summary_text = (
        f"Sir, based on past collection patterns, we have {total_bins_today} bins requiring pickup today, "
        f"with {high_risk_count} showing immediate overflow risk. The Market Road area is filling faster "
        f"than usual, likely due to upcoming festival activity."
    )
    
    if api_key and "mock" not in api_key.lower():
        try:
            client = Anthropic(api_key=api_key, base_url="https://openrouter.ai/api/v1")
            prompt = f"""
            You are drafting a daily operational brief for an Indian municipal sanitation officer.
            Date: {collection_date}
            Ward: {ward_id}
            Bins requiring pickup today: {total_bins_today}
            High priority (overflow risk): {high_risk_count}
            Context: Assume there is a festival in 2 days causing higher volumes near market areas.
            
            Write EXACTLY a 2-3 sentence summary.
            CRITICAL RULES:
            - ZERO machine learning jargon. Do NOT use the words "model", "cluster", "confidence score", "algorithm", or "predictive".
            - Use operational language: "based on past collection patterns", "this area", "faster than usual".
            - Tone: Direct, slightly deferential (e.g. starting with "Sir," or "Officer,").
            """
            
            response = client.messages.create(
                model="anthropic/claude-3-opus",
                max_tokens=150,
                messages=[{"role": "user", "content": prompt}]
            )
            summary_text = response.content[0].text.strip()
        except Exception as e:
            logger.error(f"Failed to call Claude: {e}")
            
    # 3. Format TerraLens Recommendations
    if terralens_recs:
        summary_text += "\n\nSATELLITE ALERTS (TerraLens):\n"
        for rec in terralens_recs:
            summary_text += f"- {rec['reasoning']}\n"

    return DailyBrief(
        summary=summary_text,
        routes_sheet=routes_manifest,
        sensor_recommendations=sensor_text if sensor_text else None
    )

if __name__ == "__main__":
    brief = generate_daily_brief(
        ward_id="Ward 42",
        collection_date=date.today(),
        total_bins_today=45,
        high_risk_count=12,
        routes_manifest="[ TRUCK T1 ROUTE ]\n...",
        sensor_recs=[{"bin_id": "b_234", "reason": "We have no historical visibility here."}]
    )
    print("--- SUMMARY ---")
    print(brief.summary)
    print("\n--- SENSOR RECS ---")
    print(brief.sensor_recommendations)
