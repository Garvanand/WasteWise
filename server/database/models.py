"""
WasteWise Database Schema.
Integrates PostGIS for routing and TimescaleDB for high-frequency fill-rate curves.
"""
from sqlalchemy import Column, String, Integer, Float, Boolean, DateTime, ForeignKey, JSON
from sqlalchemy.orm import declarative_base, relationship
from sqlalchemy.sql import text
from geoalchemy2 import Geometry
from datetime import datetime

Base = declarative_base()

class Ward(Base):
    """Municipal administrative boundaries."""
    __tablename__ = "wards"
    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    polygon_geom = Column(Geometry(geometry_type='POLYGON', srid=4326), nullable=False)

class BinCluster(Base):
    """Clusters for Fill-Rate Transfer Learning."""
    __tablename__ = "bin_clusters"
    id = Column(String, primary_key=True)
    ward_id = Column(String, ForeignKey("wards.id"))
    # The aggregated feature vector representation
    features_json = Column(JSON, nullable=False)
    last_updated = Column(DateTime, default=datetime.utcnow)

class Bin(Base):
    """Waste bin inventory. Only ~5% have sensors."""
    __tablename__ = "bins"
    id = Column(String, primary_key=True)
    ward_id = Column(String, ForeignKey("wards.id"))
    cluster_id = Column(String, ForeignKey("bin_clusters.id"), nullable=True)
    
    location = Column(Geometry(geometry_type='POINT', srid=4326), nullable=False)
    capacity_liters = Column(Integer, nullable=False)
    bin_type = Column(String, nullable=False) # e.g. 'market', 'residential', 'school'
    has_sensor = Column(Boolean, default=False)
    
    # Track when it was last collected to determine decay
    last_collected_at = Column(DateTime, nullable=True)
    
class FillReading(Base):
    """TimescaleDB hypertable for anchor bin telemetry."""
    __tablename__ = "fill_readings"
    
    # TimescaleDB requires the time column to be part of the primary key or not use standard PKs
    time = Column(DateTime(timezone=True), primary_key=True)
    bin_id = Column(String, ForeignKey("bins.id"), primary_key=True)
    fill_pct = Column(Float, nullable=False)

class CollectionLog(Base):
    """Ground-truth historical logs (digitized paper routes) for ALL bins."""
    __tablename__ = "collection_logs"
    id = Column(String, primary_key=True)
    bin_id = Column(String, ForeignKey("bins.id"))
    collected_at = Column(DateTime, nullable=False)
    collector_id = Column(String, nullable=False)
    estimated_volume_liters = Column(Integer, nullable=False)
    
    # The actual physical state when the worker arrived
    overflowing_boolean = Column(Boolean, default=False)

class Route(Base):
    """Daily generated VRP collection routes."""
    __tablename__ = "routes"
    id = Column(String, primary_key=True)
    date = Column(DateTime, nullable=False)
    truck_id = Column(String, nullable=False)
    
    # Sequence of bin_ids + waypoints (TerraLens dumping sites)
    ordered_bin_sequence = Column(JSON, nullable=False)
    
    estimated_duration_mins = Column(Integer, nullable=False)
    actual_duration_mins = Column(Integer, nullable=True)

def setup_timescaledb(engine):
    """Converts standard tables into TimescaleDB hypertables and creates PostGIS extension."""
    with engine.connect() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;"))
        # Only create hypertable if it doesn't already exist to prevent errors on restart
        try:
            conn.execute(text("SELECT create_hypertable('fill_readings', 'time', if_not_exists => TRUE);"))
        except Exception as e:
            pass
        conn.commit()
