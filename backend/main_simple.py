#!/usr/bin/env python3
"""
Simplified backend server for testing without ML models
"""
import sys
import os
# Add parent directory to path to access database module
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)
# Add backend directory itself to path for local imports
backend_dir = os.path.dirname(os.path.abspath(__file__))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Avoid importing from app package which loads everything
# from app.logging import setup_logging
import logging
logging.basicConfig(level=logging.INFO)
from database.connection import engine, Base, get_db
from app.config import settings

# Set up logging
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting up the application (simplified version)")
    
    # Create database tables
    if getattr(settings, 'AUTO_CREATE_TABLES', True):
        try:
            Base.metadata.create_all(bind=engine)
            logger.info("Database tables created successfully")
        except Exception as e:
            logger.error(f"Error creating database tables: {str(e)}")
    
    yield
    
    # Shutdown
    logger.info("Shutting down the application")

# Create FastAPI app
app = FastAPI(
    title="MedicalAI API (Simplified)",
    description="Simplified API for testing",
    version="0.1.0",
    lifespan=lifespan
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.BACKEND_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Backend is running!", "status": "ok"}

@app.get("/health")
async def health_check():
    try:
        # Test database connection
        from sqlalchemy import text
        db = next(get_db())
        db.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception as e:
        logger.error(f"Database health check failed: {str(e)}")
        db_status = "error"
    
    return {
        "status": "ok" if db_status == "ok" else "error",
        "components": {
            "api": "ok",
            "database": db_status
        },
        "message": "Application is healthy!" if db_status == "ok" else "Database connection issue"
    }

@app.get("/api/v1/test")
def test_endpoint():
    return {"message": "API v1 test endpoint working!"}

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting server on http://0.0.0.0:8001")
    uvicorn.run(app, host="0.0.0.0", port=8001)