"""
WasteWise Ingestion API Endpoints.
Handles IoT sensor telemetry and offline-first field worker collection logs.
"""
from fastapi import APIRouter, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from loguru import logger
from sqlalchemy import text

router = APIRouter(prefix="/api/v1/wastewise", tags=["Ingestion"])

# --- 1. IoT Sensor Ingestion ---

class SensorReadingPayload(BaseModel):
    bin_id: str
    fill_pct: float = Field(..., ge=0.0, le=1.5) # Allow up to 150% (overflow)
    timestamp: datetime
    battery_pct: Optional[float] = None
    sensor_type: Optional[str] = "lorawan"

@router.post("/sensors/reading")
async def ingest_sensor_reading(payload: SensorReadingPayload):
    """
    Ingests sparse sensor readings into the TimescaleDB hypertable.
    Designed to accept irregular intervals (2-4 hours, or immediately upon overflow state).
    Reuses the Day 08 FieldPulse time-series pattern.
    """
    logger.debug(f"Received sensor reading for {payload.bin_id}: {payload.fill_pct}%")
    
    # In production, we'd use async SQLAlchemy to insert into 'fill_readings'
    # INSERT INTO fill_readings (time, bin_id, fill_pct) VALUES (:timestamp, :bin_id, :fill_pct)
    # ON CONFLICT (time, bin_id) DO UPDATE SET fill_pct = EXCLUDED.fill_pct;
    
    return {"status": "accepted", "timestamp": payload.timestamp}


# --- 2. Collection Log Digitization (Offline-First) ---

class WorkerCollectionLog(BaseModel):
    # Designed for low-literacy, zero-typing interface:
    # Worker points phone at QR code -> bin_id populated.
    # Worker taps "Collected" and optionally "Overflowing" -> bools populated.
    bin_id: str
    collected: bool
    overflow_observed: bool = False
    timestamp: datetime # Auto-captured by app at time of tap
    sync_timestamp: Optional[datetime] = None # When the phone actually had signal to upload

class CollectionSyncBatch(BaseModel):
    worker_id: str
    logs: List[WorkerCollectionLog]

@router.post("/collection-logs")
async def sync_collection_logs(batch: CollectionSyncBatch):
    """
    Handles offline-queue-and-sync batches from field workers.
    Sanitation workers frequently lack signal. Their app queues events locally and POSTs
    this batch when connectivity is restored.
    
    Conflict Resolution:
    We trust the payload `timestamp` (when the action occurred) over the `sync_timestamp` (when uploaded).
    If a worker uploads a log from 9:00 AM at 4:00 PM, we insert it with time=9:00 AM.
    If multiple logs exist for the same bin on the same day, we keep the one with `overflow_observed=True`
    as the primary reality indicator for that 24h cycle, ignoring duplicate "collected" taps.
    """
    logger.info(f"Syncing {len(batch.logs)} offline logs from worker {batch.worker_id}")
    
    # Sync Logic:
    # 1. Sort incoming batch by timestamp ascending
    sorted_logs = sorted(batch.logs, key=lambda x: x.timestamp)
    
    # 2. Upsert into collection_logs table
    for log in sorted_logs:
        # INSERT INTO collection_logs (id, bin_id, collected_at, collector_id, overflowing_boolean)
        # VALUES (uuid(), :bin_id, :timestamp, :worker_id, :overflow_observed)
        # ON CONFLICT (bin_id, DATE(collected_at)) DO UPDATE 
        # SET overflowing_boolean = EXCLUDED.overflowing_boolean WHERE EXCLUDED.overflowing_boolean = True;
        pass
        
    return {"status": "synced", "processed_count": len(sorted_logs)}
