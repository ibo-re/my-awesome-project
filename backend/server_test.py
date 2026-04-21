#!/usr/bin/env python3
"""
Minimal FastAPI server for testing - completely isolated
"""
import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import psycopg2
from psycopg2 import sql

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="MedicalAI Backend Test",
    description="Minimal test server",
    version="0.1.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Backend is running successfully!", "status": "ok"}

@app.get("/health")
def health_check():
    """Check database connectivity"""
    try:
        # Test database connection
        conn = psycopg2.connect(
            host="localhost",
            database="medicalai",
            user="medicalai_user",
            password="medicalai_password"
        )
        cursor = conn.cursor()
        cursor.execute("SELECT version()")
        db_version = cursor.fetchone()[0]
        cursor.close()
        conn.close()
        
        return {
            "status": "healthy",
            "database": "connected",
            "db_version": db_version,
            "message": "All systems operational!"
        }
    except Exception as e:
        logger.error(f"Database connection failed: {str(e)}")
        return {
            "status": "unhealthy",
            "database": "disconnected",
            "error": str(e),
            "message": "Database connection failed"
        }

@app.get("/api/test")
def test_api():
    return {"message": "API test endpoint working!", "data": {"test": True}}

@app.post("/api/echo")
def echo(data: dict):
    """Echo back whatever data is sent"""
    return {"received": data, "status": "ok"}

if __name__ == "__main__":
    logger.info("Starting minimal test server on http://0.0.0.0:8000")
    logger.info("Visit http://localhost:8000 to test")
    logger.info("API docs available at http://localhost:8000/docs")
    uvicorn.run(app, host="0.0.0.0", port=8000)