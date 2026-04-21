# Quick Start Guide - Docker with Existing Database

## Your Current Setup

You already have:
- ✅ PostgreSQL database running (medicalai)
- ✅ Redis running
- ✅ Application working locally

This guide helps you run the same application in Docker containers while using your existing database and Redis.

## Prerequisites

Already installed on your system:
- ✅ PostgreSQL with database `medicalai`
- ✅ Redis server
- ✅ Docker and Docker Compose

## Quick Start (3 Steps)

### Step 1: Verify Your Database is Accessible

```bash
# Test PostgreSQL connection
psql -h localhost -U medicalai_user -d medicalai -c "SELECT version();"

# Test Redis connection
redis-cli ping
```

Both should work. If not, start the services:
```bash
sudo systemctl start postgresql redis
```

### Step 2: Build and Start Docker Containers

```bash
# Build Docker images
make build

# Start backend and frontend containers
make up

# Or without make:
docker-compose build
docker-compose up -d
```

### Step 3: Verify Everything Works

```bash
# Check container status
docker-compose ps

# View logs
make logs

# Test backend API
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/health
```

Access your application:
- **Frontend**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **API v1**: http://localhost:8000/api/v1

## What's Running Where?

```
┌─────────────────────────────────────┐
│  Host Machine (Your Computer)       │
│                                     │
│  PostgreSQL (localhost:5432)  ←────┼── Already running
│  Redis (localhost:6379)       ←────┼── Already running
│  Database: medicalai                │
│                                     │
│  ┌──────────────────────────────┐  │
│  │  Docker Containers           │  │
│  │                              │  │
│  │  Backend (:8000) ────────────┼──┼─→ Connects to external DB
│  │  Frontend (:3000)            │  │
│  └──────────────────────────────┘  │
└─────────────────────────────────────┘
```

## Environment Variables

Your `.env` file is automatically used. The Docker containers will:
- Replace `POSTGRES_SERVER=localhost` with `host.docker.internal`
- Replace Redis URLs to point to `host.docker.internal`

Everything else stays the same!

## Common Commands

```bash
# Start containers
make up

# Stop containers
make down

# View logs
make logs
make logs-backend
make logs-frontend

# Restart containers
make restart

# Run database migrations
make migrate

# Access backend shell
make shell-backend

# Clean up
make clean
```

## Troubleshooting

### Can't connect to database

**Check if backend can reach database:**
```bash
docker-compose exec backend nc -zv host.docker.internal 5432
```

**If it fails, configure PostgreSQL to accept connections:**

1. Edit postgresql.conf:
```bash
sudo nano /etc/postgresql/*/main/postgresql.conf
```
Change:
```
listen_addresses = '*'
```

2. Edit pg_hba.conf:
```bash
sudo nano /etc/postgresql/*/main/pg_hba.conf
```
Add:
```
host    all    all    172.16.0.0/12    md5
```

3. Restart PostgreSQL:
```bash
sudo systemctl restart postgresql
```

### Port already in use

If ports 3000 or 8000 are busy:
```bash
# Check what's using the port
sudo lsof -i :8000
sudo lsof -i :3000

# Stop your local backend/frontend first
# Or change ports in docker-compose.yml
```

### Redis connection failed

```bash
# Check Redis is running
sudo systemctl status redis

# Test from container
docker-compose exec backend nc -zv host.docker.internal 6379
```

## Next Steps

1. **Run migrations** (if needed):
   ```bash
   make migrate
   ```

2. **Test the application**:
   - Create a test patient at http://localhost:3000/patients
   - Check API docs at http://localhost:8000/docs

3. **View logs** to ensure everything is working:
   ```bash
   make logs
   ```

## Differences from Running Locally

| Aspect | Local | Docker |
|--------|-------|--------|
| Backend | Runs on host | Runs in container |
| Frontend | Runs on host | Runs in container |
| Database | localhost | host.docker.internal (same DB) |
| Redis | localhost | host.docker.internal (same Redis) |
| Data | Same database | **Same database** |
| Code changes | Manual restart | Auto-reload (dev mode) |

## Benefits of This Setup

✅ **Same database** - No data duplication
✅ **Isolated app** - Backend/frontend in containers
✅ **Easy deployment** - Same Docker setup works in production
✅ **Development friendly** - Hot reload enabled
✅ **No migration needed** - Uses your existing database

## Stopping Everything

```bash
# Stop Docker containers (database keeps running)
make down

# Stop everything including database and Redis
sudo systemctl stop postgresql redis
```

## Production Deployment

When ready for production:

```bash
# Use production compose file
docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

That's it! You're now running the Neuron Analysis platform in Docker while using your existing database. 🎉
