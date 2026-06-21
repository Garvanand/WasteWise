"""
WasteWise Celery Application.
"""
import os
from celery import Celery
from celery.schedules import crontab

redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery(
    "wastewise_worker",
    broker=redis_url,
    backend=redis_url,
    include=["server.worker.tasks"]
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
)

celery_app.conf.beat_schedule = {
    "nightly_recalibration": {
        "task": "server.worker.tasks.recalibrate_model",
        "schedule": crontab(hour=1, minute=0), # 1 AM
    },
    "hourly_cluster_update": {
        "task": "server.worker.tasks.run_transfer_learning",
        "schedule": crontab(minute=0), # Every hour
    }
}
