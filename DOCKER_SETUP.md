# Docker Setup Guide - External Database Configuration

## Overview

This Docker setup is configured to use **external PostgreSQL and Redis** instances running on your host machine. The application containers (backend and frontend) run in Docker while connecting to databases outside of Docker.

## Prerequisites

### 1. Install PostgreSQL on Host

```bash
# Ubuntu/Debian
sudo apt update
sudo apt install postgresql postgresql-contrib

# Start PostgreSQL
sudo systemctl start postgresql
sudo systemctl enable postgresql
```

### 2. Install Redis on Host

```bash
# Ubuntu/Debian
sudo apt install redis-server

# Start Redis
sudo systemctl start redis
sudo systemctl enable redis
```

### 3. Setup Database

```bash
# Create database and user (matching your current setup)
sudo -u postgres psql << EOF
CREATE USER medicalai_user WITH PASSWORD 'medicalai_password';
CREATE DATABASE medicalai OWNER medicalai_user;
GRANT ALL PRIVILEGES ON DATABASE medicalai TO medicalai_user;
\q
EOF
```

Or use the Makefile helper:
```bash
make db-setup
```

**Note**: If you already have the database set up (as indicated), you can skip this step!

### 4. Configure PostgreSQL for Docker Access

Edit PostgreSQL config to allow connections from Docker containers:

```bash
# Edit postgresql.conf
sudo nano /etc/postgresql/*/main/postgresql.conf
```

Add/modify:
```
listen_addresses = '*'
```

Edit pg_hba.conf:
```bash
sudo nano /etc/postgresql/*/main/pg_hba.conf
```

Add this line:
```
host    all             all             172.16.0.0/12           md5
```

Restart PostgreSQL:
```bash
sudo systemctl restart postgresql
```

## Quick Start

### 1. Configure Environment

```bash
# Copy environment template
cp .env.example .env

# Edit .env with your settings
nano .env
```

For Docker setup with external DB, use these settings (matching your working setup):
```env
POSTGRES_SERVER=localhost        # Will be mapped to host.docker.internal in container
POSTGRES_USER=medicalai_user
POSTGRES_PASSWORD=medicalai_password
POSTGRES_DB=medicalai
POSTGRES_PORT=5432

CELERY_BROKER_URL=redis://localhost:6379/0      # Will be mapped to host.docker.internal in container
CELERY_RESULT_BACKEND=redis://localhost:6379/0
```

### 2. Run Database Migrations

```bash
# If you have alembic migrations
cd backend
alembic upgrade head
```

### 3. Start Application

```bash
# Build images
make build

# Start services (backend + frontend only)
make up

# View logs
make logs
```

### 4. Access Application

- Frontend: http://localhost:3000
- Backend API: http://localhost:8000
- API Docs: http://localhost:8000/docs
- API (with prefix): http://localhost:8000/api/v1
- Database: localhost:5432 (external - medicalai)
- Redis: localhost:6379 (external)

## How It Works

### Network Architecture

```
┌─────────────────────────────────────────────┐
│  Host Machine                               │
│                                             │
│  ┌──────────────┐      ┌──────────────┐   │
│  │ PostgreSQL   │      │   Redis      │   │
│  │ :5432        │      │   :6379      │   │
│  └──────────────┘      └──────────────┘   │
│         ▲                      ▲            │
│         │                      │            │
│    host.docker.internal        │            │
│         │                      │            │
│  ┌──────┴───────────────────────┴───────┐  │
│  │  Docker Network (neuron-network)     │  │
│  │                                      │  │
│  │  ┌────────────┐    ┌────────────┐  │  │
│  │  │  Backend   │    │  Frontend  │  │  │
│  │  │  :8000     │◄───┤  :3000     │  │  │
│  │  └────────────┘    └────────────┘  │  │
│  └──────────────────────────────────────┘  │
└─────────────────────────────────────────────┘
```

### Key Configuration

**docker-compose.yml** configures:
- `POSTGRES_SERVER=host.docker.internal` - Maps to host machine's localhost
- `CELERY_BROKER_URL=redis://host.docker.internal:6379/0` - Redis connection
- `extra_hosts` - Ensures host.docker.internal works on Linux
- No database/redis containers included (uses your existing setup)

## Alternative: Run Everything in Docker

If you prefer to run database and Redis inside Docker:

```bash
# Start with DB and Redis in Docker
make up-with-db

# Stop everything
make down-with-db

# Clean including volumes
make clean-all
```

This uses `docker-compose.with-db.yml` which includes PostgreSQL and Redis containers.

## Common Commands

```bash
# Start services (external DB)
make up

# Start services (DB in Docker)
make up-with-db

# Stop services
make down

# View logs
make logs
make logs-backend
make logs-frontend

# Run migrations
make migrate

# Access shells
make shell-backend
make shell-frontend

# Connect to external database
make db-connect
# Or directly:
psql -h localhost -U medicalai_user -d medicalai
# Run tests
make test

# Clean up containers
make clean

# Clean everything including volumes
make clean-all
```

## Troubleshooting

### Backend can't connect to database

**Error**: `could not connect to server: Connection refused`

**Solutions**:

1. **Check PostgreSQL is running:**
   ```bash
   sudo systemctl status postgresql
   sudo systemctl start postgresql
   ```

2. **Verify PostgreSQL is listening:**
   ```bash
   sudo netstat -plnt | grep 5432
   ```

3. **Test database connection from host:**
   ```bash
   psql -h localhost -U medicalai_user -d medicalai -c "SELECT 1;"
   ```

4. **Check Docker can reach host:**
   ```bash
   docker-compose exec backend ping -c 3 host.docker.internal
   docker-compose exec backend nc -zv host.docker.internal 5432
   ```

5. **Check PostgreSQL config:**
   ```bash
   # Should show listen_addresses = '*'
   sudo grep listen_addresses /etc/postgresql/*/main/postgresql.conf

   # Should have Docker network allowed
   sudo grep 172.16 /etc/postgresql/*/main/pg_hba.conf
   ```

6. **Verify environment variables in container:**
   ```bash
   docker-compose exec backend env | grep POSTGRES
   ```

### Redis connection issues

**Error**: `Error connecting to Redis`

**Solutions**:

1. **Check Redis is running:**
   ```bash
   sudo systemctl status redis
   redis-cli ping  # Should return PONG
   ```

2. **Check Redis configuration:**
   ```bash
   # Should be 0.0.0.0 or have bind disabled
   grep ^bind /etc/redis/redis.conf
   ```

3. **Test from container:**
   ```bash
   docker-compose exec backend nc -zv host.docker.internal 6379
   ```

### Port conflicts

If ports 3000 or 8000 are already in use:

```bash
# Check what's using the port
sudo lsof -i :8000
sudo lsof -i :3000

# Change ports in docker-compose.yml
# ports:
#   - "8001:8000"  # Use different host port
```

## Environment Variables

Key variables for external database setup (matching your current configuration):

| Variable | Default | Description |
|----------|---------|-------------|
| `POSTGRES_SERVER` | `localhost` | Database host (becomes `host.docker.internal` in container) |
| `POSTGRES_PORT` | `5432` | PostgreSQL port |
| `POSTGRES_USER` | `medicalai_user` | Database user |
| `POSTGRES_PASSWORD` | `medicalai_password` | Database password |
| `POSTGRES_DB` | `medicalai` | Database name |
| `CELERY_BROKER_URL` | `redis://localhost:6379/0` | Redis URL for Celery (becomes `host.docker.internal` in container) |
| `CELERY_RESULT_BACKEND` | `redis://localhost:6379/0` | Redis result backend |
| `PROJECT_NAME` | `MedicalAI` | Project name |
| `API_V1_STR` | `/api/v1` | API version prefix |

## Production Deployment

For production with external managed databases (AWS RDS, Azure Database, etc.):

```bash
# Update .env with production database URLs
POSTGRES_SERVER=your-rds-endpoint.amazonaws.com
POSTGRES_PORT=5432
POSTGRES_USER=your_db_user
POSTGRES_PASSWORD=your_secure_password
POSTGRES_DB=medicalai_prod

CELERY_BROKER_URL=redis://your-redis-endpoint.amazonaws.com:6379/0
CELERY_RESULT_BACKEND=redis://your-redis-endpoint.amazonaws.com:6379/0

# Deploy
docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

## Switching Between External and Dockerized Database

### Currently Using External DB → Switch to Docker DB

```bash
# Stop current setup
make down

# Start with DB in Docker
make up-with-db
```

### Currently Using Docker DB → Switch to External DB

```bash
# Stop current setup
make down-with-db

# Setup external database
make db-setup

# Start without DB containers
make up
```

## Backup and Restore (External Database)

### Backup

```bash
# Backup database (using your current setup)
pg_dump -h localhost -U medicalai_user -d medicalai > backup_$(date +%Y%m%d).sql

# Backup Redis
redis-cli --rdb /tmp/dump.rdb
```

### Restore

```bash
# Restore database
psql -h localhost -U medicalai_user -d medicalai < backup_20250102.sql

# Restore Redis
redis-cli --rdb /tmp/dump.rdb
```

## Security Notes

1. **Change default passwords** in production
2. **Use SSL/TLS** for database connections in production
3. **Restrict PostgreSQL access** - don't use `0.0.0.0` in production
4. **Use secrets management** for credentials (AWS Secrets Manager, HashiCorp Vault)
5. **Enable Redis authentication** in production

## Next Steps

After successful setup:

1. Access frontend at http://localhost:3000
2. Check API docs at http://localhost:8000/docs
3. Run migrations: `make migrate`
4. Run tests: `make test`
5. Check logs: `make logs`
