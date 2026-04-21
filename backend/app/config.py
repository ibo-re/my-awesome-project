import secrets
from typing import Optional, Dict, Any, List, Union
from pydantic import PostgresDsn, field_validator, AnyHttpUrl
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Project info
    PROJECT_NAME: str = "MedicalAI"
    API_V1_STR: str = "/api/v1"
    SECRET_KEY: str = secrets.token_urlsafe(32)
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 8  # 8 days

    # CORS settings  
    BACKEND_CORS_ORIGINS_STR: str = ""
    
    @property
    def BACKEND_CORS_ORIGINS(self) -> List[str]:
        """Convert comma-separated CORS origins string to list."""
        if not self.BACKEND_CORS_ORIGINS_STR:
            return []
        return [origin.strip() for origin in self.BACKEND_CORS_ORIGINS_STR.split(",")]

    # Database settings
    POSTGRES_SERVER: str
    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_DB: str
    POSTGRES_PORT: str = "5432"
    SQLALCHEMY_DATABASE_URI: Optional[PostgresDsn] = None
    
    # Enhanced database configuration
    DB_POOL_SIZE: int = 20
    DB_MAX_OVERFLOW: int = 10
    DB_POOL_TIMEOUT: int = 30
    DB_POOL_RECYCLE: int = 1800  # 30 minutes
    DB_ECHO: bool = False  # Set to True to log all SQL queries
    DB_SSL_REQUIRED: bool = False
    DB_SSL_CA: Optional[str] = None
    DB_CONNECT_TIMEOUT: int = 10  # seconds
    DB_COMMAND_TIMEOUT: int = 60  # seconds for long-running queries
    
    # Database migration settings
    ALEMBIC_CONFIG: str = "alembic.ini"
    AUTO_MIGRATE: bool = True  # Run migrations on startup

    @field_validator("SQLALCHEMY_DATABASE_URI", mode="before")
    @classmethod  
    def assemble_db_connection(cls, v: Optional[str], info) -> Any:
        """Build the PostgreSQL URI for SQLAlchemy."""
        if isinstance(v, str):
            return v
        values = info.data if info else {}
        return PostgresDsn.build(
            scheme="postgresql",
            username=values.get("POSTGRES_USER"),
            password=values.get("POSTGRES_PASSWORD"),
            host=values.get("POSTGRES_SERVER"),
            path=f"/{values.get('POSTGRES_DB') or ''}",
            port=int(values.get("POSTGRES_PORT", "5432")),
        )

    # Database replication settings (if using read replicas)
    DB_USE_REPLICAS: bool = False
    DB_REPLICA_URIS: List[PostgresDsn] = []
    
    # Repository-specific settings
    DB_ENABLE_ENTITY_VERSIONING: bool = True  # Track history of entity changes
    DB_CASE_INSENSITIVE_SEARCH: bool = True  # For text search operations
    DB_MAX_QUERY_LIMIT: int = 1000  # Default maximum items returned in queries

    # Storage settings (local, s3, azure, etc.)
    STORAGE_TYPE: str = "local"  # Options: local, s3, azure
    STORAGE_LOCAL_PATH: str = "/data"

    # S3 storage settings (only used if STORAGE_TYPE = 's3')
    S3_BUCKET_NAME: Optional[str] = None
    S3_ACCESS_KEY: Optional[str] = None
    S3_SECRET_KEY: Optional[str] = None
    S3_REGION: Optional[str] = None

    # Cloudflare R2 storage settings
    R2_ACCESS_KEY_ID: Optional[str] = None
    R2_SECRET_ACCESS_KEY: Optional[str] = None
    R2_ENDPOINT: Optional[str] = None
    R2_BUCKET: Optional[str] = None

    # Unified AWS-compatible settings (for R2 or AWS S3)
    AWS_ACCESS_KEY_ID: Optional[str] = None
    AWS_SECRET_ACCESS_KEY: Optional[str] = None
    AWS_BUCKET_NAME: Optional[str] = None
    AWS_REGION: Optional[str] = "auto"
    AWS_ENDPOINT_URL: Optional[str] = None

    # Upload size and format restrictions
    MAX_UPLOAD_SIZE_MB: int = 100
    SUPPORTED_MRI_FORMATS: List[str] = ["dicom", "nifti"]
    SUPPORTED_EEG_FORMATS: List[str] = ["edf", "bdf"]

    # Celery settings (for task queue management)
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"

    # ML Model settings (default models for MRI and EEG)
    MODEL_DIR: str = "/models"
    DEFAULT_MRI_MODEL: str = "brain_segmentation_v1"
    DEFAULT_EEG_MODEL: str = "seizure_detection_v1"
    MRI_MODELS: dict = {
        "brain_segmentation_v1": {
            "path": "/models/mri/brain_segmentation_v1.pt",
            "type": "segmentation",
            "classes": ["background", "brain", "tumor"]
        }
    }
    EEG_MODELS: dict = {
        "seizure_detection_v1": {
            "path": "/models/eeg/seizure_detection_v1.pt",
            "type": "classification",
            "classes": ["normal", "seizure"]
        }
    }
    MRI_AGENT_CONFIG: dict = {
        "preprocessing": {"normalize": True, "resize": [256, 256, 256]},
        "inference": {"batch_size": 1, "use_gpu": False}
    }
    EEG_AGENT_CONFIG: dict = {
        "preprocessing": {"sampling_rate": 256, "filter_type": "bandpass"},
        "inference": {"window_size": 1024, "overlap": 0.5}
    }
    
    # Processing settings
    MAX_CONCURRENT_JOBS: int = 5
    JOB_TIMEOUT: int = 3600  # 1 hour in seconds
    PREPROCESSING_CACHE_DIR: str = "/tmp/preprocessing_cache"
    PREPROCESSING_CONFIG: dict = {
        "cache_enabled": True,
        "cache_dir": "/tmp/preprocessing_cache",
        "max_cache_size_gb": 10
    }

    # Email notification settings
    ENABLE_EMAIL_NOTIFICATIONS: bool = False
    SMTP_SERVER: Optional[str] = None
    SMTP_PORT: Optional[int] = None
    SMTP_USERNAME: Optional[str] = None
    SMTP_PASSWORD: Optional[str] = None
    NOTIFICATION_FROM_EMAIL: Optional[str] = None

    model_config = {
        "case_sensitive": True,
        "env_file": ".env",  # Load environment variables from the .env file
        "env_nested_delimiter": "_",
        "env_parse_enums": True
    }

    @property
    def use_r2_storage(self) -> bool:
        """Check if R2 storage should be used (R2 credentials are configured)."""
        return bool(self.R2_ACCESS_KEY_ID and self.R2_SECRET_ACCESS_KEY and self.R2_ENDPOINT and self.R2_BUCKET)

    def get_storage_config(self) -> Dict[str, Any]:
        """Return storage configuration for R2 or AWS S3."""
        if self.use_r2_storage:
            # Parse R2 endpoint to extract base URL and base path
            # Format: https://ACCOUNT_ID.r2.cloudflarestorage.com/base-path
            endpoint_url = self.R2_ENDPOINT
            base_path = ""

            if endpoint_url and '/' in endpoint_url.split('://')[-1]:
                # Extract base path from endpoint
                parts = endpoint_url.split('/')
                endpoint_url = '/'.join(parts[:3])  # https://ACCOUNT_ID.r2.cloudflarestorage.com
                base_path = '/'.join(parts[3:])  # test-tr

            return {
                "access_key_id": self.R2_ACCESS_KEY_ID,
                "secret_access_key": self.R2_SECRET_ACCESS_KEY,
                "bucket_name": self.R2_BUCKET,
                "region": self.AWS_REGION,
                "endpoint_url": endpoint_url,
                "base_path": base_path  # Directory prefix for all files
            }
        else:
            return {
                "access_key_id": self.AWS_ACCESS_KEY_ID or self.S3_ACCESS_KEY,
                "secret_access_key": self.AWS_SECRET_ACCESS_KEY or self.S3_SECRET_KEY,
                "bucket_name": self.AWS_BUCKET_NAME or self.S3_BUCKET_NAME,
                "region": self.AWS_REGION or self.S3_REGION,
                "endpoint_url": self.AWS_ENDPOINT_URL,
                "base_path": ""
            }

    def get_sqlalchemy_config(self) -> Dict[str, Any]:
        """Return SQLAlchemy configuration dictionary with all necessary settings."""
        config = {
            "pool_size": self.DB_POOL_SIZE,
            "max_overflow": self.DB_MAX_OVERFLOW,
            "pool_timeout": self.DB_POOL_TIMEOUT,
            "pool_recycle": self.DB_POOL_RECYCLE,
            "echo": self.DB_ECHO,
            "connect_args": {
                "connect_timeout": self.DB_CONNECT_TIMEOUT,
                "command_timeout": self.DB_COMMAND_TIMEOUT,
            }
        }
        
        # Add SSL configuration if required
        if self.DB_SSL_REQUIRED:
            config["connect_args"]["sslmode"] = "require"
            if self.DB_SSL_CA:
                config["connect_args"]["sslrootcert"] = self.DB_SSL_CA
                
        return config


# Initialize settings as a singleton with lru_cache
@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()