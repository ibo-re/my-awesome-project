# Docker Setup for Neuron Analysis Platform

## Architecture Overview

This application uses a multi-container Docker architecture with the following services:

- **PostgreSQL** - Database (port 5432)
- **Redis** - Caching and message broker (port 6379)
- **Backend** - FastAPI application (port 8000)
- **Frontend** - Next.js application (port 3000)

## Quick Start

### Prerequisites

- Docker Engine 20.10+
- Docker Compose 2.0+

### Setup

1. **Copy environment variables:**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` with your configuration values.

2. **Build and start all services:**
   ```bash
   make build
   make up
   ```

   Or without make:
   ```bash
   docker-compose build
   docker-compose up -d
   ```

3. **View logs:**
   ```bash
   make logs
   ```

4. **Access the application:**
   - Frontend: http://localhost:3000
   - Backend API: http://localhost:8000
   - API Docs: http://localhost:8000/docs

## Development Workflow

### Starting Development

```bash
# Start all services in development mode
make dev

# Or specific service
docker-compose up backend
docker-compose up frontend
```

### Running Migrations

```bash
make migrate

# Or directly
docker-compose exec backend alembic upgrade head
```

### Accessing Service Shells

```bash
# Backend shell
make shell-backend

# Frontend shell
make shell-frontend

# Database shell
make shell-db
```

### Viewing Logs

```bash
# All services
make logs

# Specific service
make logs-backend
make logs-frontend
```

## Production Deployment

### Option 1: Docker Compose (Simple Deployment)

```bash
# Set production environment
export NODE_ENV=production
export ENVIRONMENT=production

# Update .env with production values
nano .env

# Build production images
docker-compose build --no-cache

# Start in production mode
make prod
```

### Option 2: Kubernetes (Recommended for Scale)

The `kubernetes/` directory contains K8s manifests for production deployment:

```bash
# Apply Kubernetes configurations
kubectl apply -f kubernetes/
```

## Service Configuration

### Backend Service

- **Dockerfile:** `backend/Dockerfile`
- **Port:** 8000
- **Health Check:** `/health` endpoint
- **Dependencies:** PostgreSQL, Redis
- **Auto-reload:** Enabled in development

### Frontend Service

- **Dockerfile:** `frontend/Dockerfile`
- **Port:** 3000
- **Build Stages:**
  - `development` - Hot reload enabled
  - `production` - Optimized build
- **Dependencies:** Backend API

### Database Service

- **Image:** postgres:15-alpine
- **Port:** 5432
- **Volume:** `postgres_data` for persistence
- **Init Scripts:** Place SQL scripts in `database/init/`

## Common Commands

```bash
# Build images
make build

# Start services
make up

# Stop services
make down

# Restart services
make restart

# View logs
make logs

# Clean up (removes volumes!)
make clean

# Run tests
make test

# Database migrations
make migrate
```

## Troubleshooting

### Services won't start

```bash
# Check logs
docker-compose logs

# Check service status
docker-compose ps

# Restart specific service
docker-compose restart backend
```

### Database connection issues

```bash
# Verify database is running
docker-compose ps db

# Check database logs
docker-compose logs db

# Test connection
docker-compose exec backend nc -zv db 5432
```

### Port already in use

```bash
# Find process using port
lsof -i :8000
lsof -i :3000

# Change port in docker-compose.yml
# ports:
#   - "8001:8000"  # Map to different host port
```

### Volume permission issues

```bash
# Reset volumes
make clean
make build
make up
```

## Environment Variables

Key environment variables (see `.env.example` for full list):

| Variable | Description | Default |
|----------|-------------|---------|
| `ENVIRONMENT` | Backend environment | development |
| `NODE_ENV` | Frontend environment | development |
| `DB_HOST` | Database host | db |
| `DB_PORT` | Database port | 5432 |
| `DB_NAME` | Database name | neuron_analysis |
| `NEXT_PUBLIC_API_URL` | Backend API URL | http://localhost:8000/api/v1 |

## Best Practices

1. **Never commit `.env` files** - Use `.env.example` as template
2. **Use specific image tags** - Avoid `latest` in production
3. **Enable health checks** - All services have health checks configured
4. **Use volumes for development** - Code changes reflect immediately
5. **Multi-stage builds** - Smaller production images
6. **Security** - Change default passwords in production

## Performance Optimization

### Production Build Optimization

```bash
# Build with BuildKit for better caching
DOCKER_BUILDKIT=1 docker-compose build

# Prune unused images/containers
docker system prune -a
```

### Resource Limits

Uncomment in `docker-compose.yml`:

```yaml
deploy:
  resources:
    limits:
      cpus: '0.50'
      memory: 512M
```

## Network Architecture

All services communicate via the `neuron-network` bridge network:

```
Frontend (3000) → Backend (8000) → Database (5432)
                        ↓
                    Redis (6379)
```

## Backup and Restore

### Backup Database

```bash
docker-compose exec db pg_dump -U postgres neuron_analysis > backup.sql
```

### Restore Database

```bash
cat backup.sql | docker-compose exec -T db psql -U postgres neuron_analysis
```

## Monitoring

Add monitoring services (optional):

- **Prometheus** - Metrics collection
- **Grafana** - Metrics visualization
- **Jaeger** - Distributed tracing

See `docker-compose.monitoring.yml` for monitoring stack.
