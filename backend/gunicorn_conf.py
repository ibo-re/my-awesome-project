import multiprocessing
import os

# Gunicorn config
bind = os.getenv("GUNICORN_BIND", "0.0.0.0:8000")  # Default binding address
# For ML applications, use fewer workers to avoid overwhelming memory/CPU during model loading
# Default formula (cpu * 2 + 1) is too aggressive for heavy ML libraries like TensorFlow
workers = int(os.getenv("GUNICORN_WORKERS", min(4, multiprocessing.cpu_count() + 1)))
worker_class = os.getenv("GUNICORN_WORKER_CLASS", "uvicorn.workers.UvicornWorker")  # Worker class for FastAPI + Uvicorn
worker_connections = int(os.getenv("GUNICORN_WORKER_CONNECTIONS", 1000))  # Max simultaneous connections per worker
timeout = int(os.getenv("GUNICORN_TIMEOUT", 120))  # Timeout for worker (increased for ML model loading)
keepalive = int(os.getenv("GUNICORN_KEEPALIVE", 2))  # Keepalive timeout in seconds

# Access log settings (set actual file paths in production for better logging management)
accesslog = os.getenv("GUNICORN_ACCESSLOG", "-")  # Set access log file or "-" for stdout
errorlog = os.getenv("GUNICORN_ERRORLOG", "-")  # Set error log file or "-" for stderr
loglevel = os.getenv("GUNICORN_LOGLEVEL", "info")  # Logging level for Gunicorn logs

# Process naming
proc_name = "medicalai_api"  # Name of the Gunicorn process

# SSL/TLS settings (optional, enable in production if using HTTPS)
keyfile = os.getenv("GUNICORN_KEYFILE", None)  # Path to SSL keyfile, can be set in environment
certfile = os.getenv("GUNICORN_CERTFILE", None)  # Path to SSL certfile, can be set in environment

# For running behind a proxy (set trusted proxy IPs)
forwarded_allow_ips = os.getenv("GUNICORN_FORWARDED_ALLOW_IPS", "*")  # Trusted proxy IPs
proxy_allow_ips = os.getenv("GUNICORN_PROXY_ALLOW_IPS", "*")  # Trusted proxy IPs for proxy forwarding

# Enable SSL/TLS in production if configured
# Note: Only set ssl_context if we have certificates, otherwise don't set it at all
if keyfile and certfile:
    ssl_context = (certfile, keyfile)  # Enable SSL if keyfile and certfile are provided
# Don't set ssl_context to None - uvicorn.workers.UvicornWorker doesn't accept None


def post_fork(server, worker):
    """
    Called just after a worker has been forked.
    Load the multimodal model in each worker process.
    """
    import logging
    logger = logging.getLogger(__name__)

    # Check if multimodal model should be loaded
    autoload = os.getenv("MULTIMODAL_AUTOLOAD", "false").lower() == "true"
    checkpoint_path = os.getenv("MULTIMODAL_CHECKPOINT")
    device = os.getenv("MULTIMODAL_DEVICE", "cpu")

    if autoload and checkpoint_path:
        try:
            logger.info(f"Worker {worker.pid}: Loading multimodal model from {checkpoint_path}")
            from services.multimodal_inference import get_inference_service

            inference_service = get_inference_service()
            inference_service.load_model(
                checkpoint_path=checkpoint_path,
                device=device
            )
            logger.info(f"Worker {worker.pid}: Multimodal model loaded successfully on {device}")
        except Exception as e:
            logger.warning(f"Worker {worker.pid}: Failed to load multimodal model: {e}")
            logger.warning(f"Worker {worker.pid}: Multimodal endpoints may not work")


''''Once this configuration is set up, you can run Gunicorn using this config file:

gunicorn -c gunicorn_conf.py main:app
'''