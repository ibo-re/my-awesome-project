# database/connection.py
"""
Database connection and session management for the neuroimaging multi-agent system.

This module provides:
- SQLAlchemy engine configuration
- Session factories and management
- Database initialization utilities
- Migration runner
"""

import logging
from contextlib import contextmanager
from typing import Generator, Iterator

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker, scoped_session, Session
from sqlalchemy.engine import Engine

import sys
import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Create a local settings configuration to avoid circular import
class DBSettings:
    POSTGRES_SERVER = os.getenv('POSTGRES_SERVER', 'localhost')
    POSTGRES_USER = os.getenv('POSTGRES_USER', 'medicalai_user')
    POSTGRES_PASSWORD = os.getenv('POSTGRES_PASSWORD', 'medicalai_password')
    POSTGRES_DB = os.getenv('POSTGRES_DB', 'medicalai')
    POSTGRES_PORT = os.getenv('POSTGRES_PORT', '5432')
    
    @property
    def SQLALCHEMY_DATABASE_URI(self):
        return f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
    
    def get_sqlalchemy_config(self):
        return {
            "pool_size": 20,
            "max_overflow": 10,
            "pool_timeout": 30,
            "pool_recycle": 1800,
            "echo": False
        }
    
    ALEMBIC_CONFIG = "alembic.ini"

settings = DBSettings()

# Initialize logger
logger = logging.getLogger(__name__)

# Create SQLAlchemy engine with configuration from settings
try:
    engine = create_engine(
        settings.SQLALCHEMY_DATABASE_URI,
        **settings.get_sqlalchemy_config()
    )
    logger.info("Database engine created successfully")
except Exception as e:
    logger.error(f"Failed to create database engine: {str(e)}")
    raise

# Create session factory
SessionLocal = sessionmaker(
    autocommit=False, 
    autoflush=False, 
    bind=engine,
    expire_on_commit=False  # Prevent issues with lazy loading after commit
)

# Create scoped session for thread safety
ScopedSession = scoped_session(SessionLocal)

# Base class for all SQLAlchemy models
class Base(DeclarativeBase):
    """Base class for all database models"""
    pass

# Add event listener for connection health checks (optional)
@event.listens_for(Engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):
    """Set SQLite pragmas for better performance and reliability."""
    if 'sqlite' in str(engine.url):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.close()


def get_db() -> Generator[Session, None, None]:
    """
    Dependency for FastAPI endpoints that provides a database session.
    
    Yields:
        Database session that is automatically closed after use
        
    Example:
        @app.get("/users/")
        def get_users(db: Session = Depends(get_db)):
            return db.query(User).all()
    """
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        logger.error(f"Database session error: {str(e)}")
        db.rollback()
        raise
    finally:
        db.close()


def get_db_session() -> Session:
    """
    Get a database session for non-FastAPI usage.
    
    Warning:
        Remember to close the session manually when done.
        Consider using get_db_context() for automatic cleanup.
        
    Returns:
        New database session
        
    Example:
        session = get_db_session()
        try:
            # Use session
            users = session.query(User).all()
        finally:
            session.close()
    """
    return SessionLocal()


@contextmanager
def get_db_context() -> Iterator[Session]:
    """
    Context manager for database sessions with automatic commit/rollback.
    
    Yields:
        Database session with automatic transaction management
        
    Example:
        with get_db_context() as db:
            user = User(name="John")
            db.add(user)
            # Automatically commits on success, rolls back on exception
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
        logger.debug("Database transaction committed successfully")
    except Exception as e:
        logger.error(f"Database transaction failed, rolling back: {str(e)}")
        db.rollback()
        raise
    finally:
        db.close()


def init_db() -> None:
    """
    Initialize database schema by creating all tables.
    
    This function imports all models and creates their corresponding tables.
    Should be called during application startup or deployment.
    
    Raises:
        Exception: If database initialization fails
    """
    try:
        logger.info("Initializing database schema...")
        
        # Import all models here to ensure they are registered with Base
        from database.models import user, patient, study, mri, eeg, report, notification
        
        # Create all tables
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")
        
    except Exception as e:
        logger.error(f"Database initialization failed: {str(e)}")
        raise


def run_migrations() -> None:
    """
    Run database migrations using Alembic.
    
    This function upgrades the database to the latest migration version.
    Should be called during deployment or when database schema changes are needed.
    
    Raises:
        ImportError: If Alembic is not installed
        Exception: If migration fails
    """
    try:
        logger.info("Running database migrations...")
        
        # Check if Alembic is available
        try:
            import alembic.config
            import alembic.command
        except ImportError as e:
            logger.error(f"Alembic is not installed. Please install it with: pip install alembic")
            logger.error(f"Import error details: {str(e)}")
            raise ImportError(
                "Alembic is required for database migrations. "
                "Please add 'alembic>=1.8.0' to requirements.txt and install it."
            ) from e
        
        # Get Alembic configuration
        alembic_cfg = alembic.config.Config(settings.ALEMBIC_CONFIG)
        
        # Run migrations to head
        alembic.command.upgrade(alembic_cfg, "head")
        logger.info("Migrations completed successfully")
        
    except Exception as e:
        logger.error(f"Migration failed: {str(e)}")
        raise


def check_db_connection() -> bool:
    """
    Check if database connection is healthy.
    
    Returns:
        True if connection is successful, False otherwise
    """
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        logger.debug("Database connection check successful")
        return True
    except Exception as e:
        logger.error(f"Database connection check failed: {str(e)}")
        return False


def close_db_connections() -> None:
    """
    Close all database connections and clean up resources.
    
    Should be called during application shutdown.
    """
    try:
        engine.dispose()
        ScopedSession.remove()
        logger.info("Database connections closed successfully")
    except Exception as e:
        logger.error(f"Error closing database connections: {str(e)}")


# Health check function for monitoring
def get_db_health() -> dict:
    """
    Get database health status for monitoring endpoints.
    
    Returns:
        Dictionary with health status information
    """
    try:
        is_healthy = check_db_connection()
        return {
            "status": "healthy" if is_healthy else "unhealthy",
            "database_url": str(engine.url).split('@')[-1] if '@' in str(engine.url) else "hidden",
            "pool_size": engine.pool.size() if hasattr(engine.pool, 'size') else "unknown",
            "checked_out": engine.pool.checkedout() if hasattr(engine.pool, 'checkedout') else "unknown"
        }
    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }