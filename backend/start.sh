#!/bin/bash
set -e

# Wait for database (optional but recommended)
echo "Waiting for database to be ready..."
echo "Connecting to database at ${DB_HOST}:${DB_PORT}..."

# Use nc (netcat) to check if the database is reachable
MAX_RETRIES=30
RETRY_COUNT=0

until nc -z -v -w5 $DB_HOST $DB_PORT; do
  RETRY_COUNT=$((RETRY_COUNT+1))
  if [ $RETRY_COUNT -ge $MAX_RETRIES ]; then
    echo "ERROR: Could not connect to database at ${DB_HOST}:${DB_PORT} after ${MAX_RETRIES} attempts"
    echo "Please ensure PostgreSQL is running and accessible"
    exit 1
  fi
  echo "Waiting for database connection... (attempt $RETRY_COUNT/$MAX_RETRIES)"
  sleep 1
done

echo "Database connection established!"

# Run migrations (uncomment and configure if using Alembic or similar tool)
echo "Running database migrations..."
# alembic upgrade head

# Choose the server based on the environment
if [ "${ENVIRONMENT}" = "development" ]; then
    echo "Starting development server with Uvicorn..."
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
else
    echo "Starting production server with Gunicorn..."
    gunicorn main:app -k uvicorn.workers.UvicornWorker -c gunicorn_conf.py
fi
