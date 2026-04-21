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
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.logging import setup_logging
from app.api import api_router  # Import the combined API router
from database.connection import engine, Base, get_db  # Import database components
from app.config import settings  # Import settings for database configuration

# Set up logging as soon as the app starts
setup_logging(log_level="INFO", log_to_file=True)

# Initialize logger
logger = logging.getLogger(__name__)

async def load_models_async():
    """Load diagnostic models asynchronously in background to avoid blocking startup."""
    from services.unified_diagnostic_service import get_unified_service
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    import os

    logger.info("Starting async model loading...")

    try:
        unified_service = get_unified_service()

        # Load Alzheimer's model (multimodal: ClinicalBERT + ResNet3D)
        alzheimers_checkpoint_path = os.getenv(
            'MULTIMODAL_CHECKPOINT',
            '/home/ubuntu/neuron-analysis/models/checkpoints/multimodal/best_model.pt'
        )
        alzheimers_checkpoint = Path(alzheimers_checkpoint_path)
        autoload_alzheimers = os.getenv('MULTIMODAL_AUTOLOAD', 'true').lower() == 'true'

        if autoload_alzheimers and alzheimers_checkpoint.exists():
            logger.info(f"Loading Alzheimer's model from {alzheimers_checkpoint}")
            device = os.getenv('MULTIMODAL_DEVICE', 'auto')

            # Run in executor to prevent blocking
            loop = asyncio.get_event_loop()
            with ThreadPoolExecutor() as executor:
                success = await loop.run_in_executor(
                    executor,
                    lambda: unified_service.load_alzheimers_model(
                        checkpoint_path=str(alzheimers_checkpoint),
                        device=device
                    )
                )

            if success:
                logger.info("✓ Alzheimer's diagnostic model loaded successfully")
            else:
                logger.warning("⚠ Failed to load Alzheimer's model")
        else:
            if not alzheimers_checkpoint.exists():
                logger.warning(f"⚠ Alzheimer's checkpoint not found at {alzheimers_checkpoint}")
            else:
                logger.info("⚠ Alzheimer's model autoload disabled")

        # Load Epilepsy model (EEG-based seizure detection)
        epilepsy_checkpoint_path = os.getenv(
            'EEG_CHECKPOINT',
            '/home/ubuntu/neuron-analysis/models/checkpoints/tuh_eeg/best_model.pt'
        )
        epilepsy_checkpoint = Path(epilepsy_checkpoint_path)
        autoload_epilepsy = os.getenv('EEG_AUTOLOAD', 'true').lower() == 'true'

        if autoload_epilepsy and epilepsy_checkpoint.exists():
            logger.info(f"Loading Epilepsy model from {epilepsy_checkpoint}")
            device = os.getenv('EEG_DEVICE', 'auto')

            # Run in executor to prevent blocking
            loop = asyncio.get_event_loop()
            with ThreadPoolExecutor() as executor:
                success = await loop.run_in_executor(
                    executor,
                    lambda: unified_service.load_epilepsy_model(
                        checkpoint_path=str(epilepsy_checkpoint),
                        device=device
                    )
                )

            if success:
                logger.info("✓ Epilepsy diagnostic model loaded successfully")
            else:
                logger.warning("⚠ Failed to load Epilepsy model")
        else:
            if not epilepsy_checkpoint.exists():
                logger.warning(f"⚠ Epilepsy checkpoint not found at {epilepsy_checkpoint}")
            else:
                logger.info("⚠ Epilepsy model autoload disabled")

        # Log model status
        status = unified_service.get_model_status()
        logger.info(f"Model Status: {status}")
        logger.info("✅ Model loading complete!")

    except Exception as e:
        logger.error(f"Error loading diagnostic models: {str(e)}", exc_info=True)
        logger.warning("Models not loaded. Predictions will not be available.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic
    logger.info("Starting up the application")

    # Create database tables on startup if they don't exist
    logger.info("Creating database tables if they don't exist")
    if getattr(settings, 'AUTO_CREATE_TABLES', True):
        try:
            Base.metadata.create_all(bind=engine)
            logger.info("Database tables created successfully")
        except Exception as e:
            logger.error(f"Error creating database tables: {str(e)}")

    # Additional database setup can go here
    logger.info("Database connection established")

    # Start model loading in background (non-blocking)
    logger.info("Starting background model loading...")
    asyncio.create_task(load_models_async())

    # Start Ollama initialization in background (non-blocking)
    logger.info("Starting background Ollama initialization...")
    from services.ollama_init import initialize_ollama_async
    asyncio.create_task(initialize_ollama_async())

    logger.info("Application startup complete (models and Ollama loading in background)")

    yield

    # Shutdown logic
    logger.info("Shutting down the application")

    # Unload models to free memory
    try:
        from services.unified_diagnostic_service import get_unified_service
        unified_service = get_unified_service()
        unified_service.unload_all_models()
        logger.info("Diagnostic models unloaded")
    except Exception as e:
        logger.error(f"Error unloading models: {str(e)}")

    # Clean up database connections if needed
    logger.info("Database connections closed")

# Create the FastAPI application
app = FastAPI(
    title="MedicalAI API",
    description="API for processing and analyzing medical imaging data",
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

# Include the combined API router with the versioning prefix
app.include_router(api_router, prefix="/api/v1")

@app.get("/health", tags=["Health"])
async def health_check():
    # Add database health check
    try:
        # Test database connection with a simple query
        db = next(get_db())
        db.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception as e:
        logger.error(f"Database health check failed: {str(e)}")
        db_status = "error"

    # Check model status
    models_status = "unknown"
    models_details = {}
    try:
        from services.unified_diagnostic_service import get_unified_service
        unified_service = get_unified_service()
        status_info = unified_service.get_model_status()

        alzheimers_loaded = status_info['alzheimers']['loaded']
        epilepsy_loaded = status_info['epilepsy']['loaded']

        models_details = {
            "alzheimers": "loaded" if alzheimers_loaded else "not_loaded",
            "epilepsy": "loaded" if epilepsy_loaded else "not_loaded"
        }

        if alzheimers_loaded or epilepsy_loaded:
            models_status = "ok"
        else:
            # Models might still be loading in background
            models_status = "loading"
    except Exception as e:
        logger.error(f"Model health check failed: {str(e)}")
        models_status = "error"

    # Application is healthy even if models are still loading
    overall_status = "ok" if db_status == "ok" else "degraded"

    return {
        "status": overall_status,
        "components": {
            "api": "ok",
            "database": db_status,
            "models": models_status,
            "models_details": models_details
        },
        "message": (
            "Application is healthy!" if overall_status == "ok" and models_status == "ok"
            else "Application is starting (models loading in background)" if models_status == "loading"
            else "Some components have issues"
        )
    }

@app.get("/")
def read_root():
    logger.info("Root endpoint called")
    return {"message": "Hello World"}

# Only run this part if the script is executed directly (useful for development)
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)