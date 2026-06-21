"""
WasteWise Core FastAPI Application.
"""
from fastapi import FastAPI
from loguru import logger

app = FastAPI(title="WasteWise API", version="1.0.0")

@app.on_event("startup")
def on_startup():
    logger.info("WasteWise (Day 18) API started.")
    
@app.get("/health")
def health_check():
    return {"status": "ok", "service": "wastewise"}

from .api.routes import router as view_router
from .api.ingestion import router as ingest_router

app.include_router(view_router)
app.include_router(ingest_router)
