# database/__init__.py
"""
Database package for neuroimaging multi-agent system.

This package provides database connectivity, models, and repositories
for the neuroimaging analysis platform.

Key Components:
- Connection management and session factories
- SQLAlchemy models for all data entities
- Repository pattern for data access
- Migration support with Alembic
"""

from .connection import (
    Base,
    engine,
    SessionLocal,
    ScopedSession,
    get_db,
    get_db_session,
    get_db_context,
    init_db,
    run_migrations,
    check_db_connection,
    close_db_connections,
    get_db_health
)

# Version information
__version__ = "1.0.0"

# Public API
__all__ = [
    # Core components
    "Base",
    "engine",
    "SessionLocal",
    "ScopedSession",
    
    # Session management
    "get_db",
    "get_db_session", 
    "get_db_context",
    
    # Database operations
    "init_db",
    "run_migrations",
    
    # Health and monitoring
    "check_db_connection",
    "close_db_connections",
    "get_db_health",
    
    # Package info
    "__version__"
]