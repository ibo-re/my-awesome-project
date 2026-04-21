.PHONY: help build up down restart logs clean test migrate standalone-build standalone-build-no-cache standalone-up standalone-down standalone-restart standalone-logs standalone-rebuild standalone-rebuild-no-cache standalone-shell-backend standalone-inspect-backend

help:
	@echo "Available commands:"
	@echo ""
	@echo "  Docker Commands (External DB/Redis):"
	@echo "  make build          - Build all Docker images"
	@echo "  make up             - Start all services (requires external DB/Redis)"
	@echo "  make down           - Stop all services"
	@echo "  make restart        - Restart all services"
	@echo "  make logs           - View logs from all services"
	@echo "  make logs-backend   - View backend logs"
	@echo "  make logs-frontend  - View frontend logs"
	@echo "  make clean          - Remove all containers and images"
	@echo ""
	@echo "  Docker with Database:"
	@echo "  make up-with-db     - Start all services including DB and Redis in Docker"
	@echo "  make down-with-db   - Stop all services including DB and Redis"
	@echo "  make clean-all      - Remove all containers, volumes, and images"
	@echo ""
	@echo "  Standalone Production (Recommended):"
	@echo "  make standalone-build           - Build with cache (fast)"
	@echo "  make standalone-build-no-cache  - Build without cache (clean)"
	@echo "  make standalone-up              - Start standalone production"
	@echo "  make standalone-down            - Stop standalone production"
	@echo "  make standalone-restart         - Restart standalone services"
	@echo "  make standalone-logs            - View standalone logs"
	@echo "  make standalone-rebuild         - Rebuild with cache and restart"
	@echo "  make standalone-rebuild-no-cache - Rebuild without cache and restart"
	@echo "  make standalone-shell-backend   - Access running backend shell (debug image)"
	@echo "  make standalone-inspect-backend - Inspect backend image with shell"
	@echo ""
	@echo "  Development:"
	@echo "  make test           - Run tests"
	@echo "  make migrate        - Run database migrations"
	@echo "  make shell-backend  - Open shell in backend container"
	@echo "  make shell-frontend - Open shell in frontend container"
	@echo ""
	@echo "  Database (External):"
	@echo "  make db-setup       - Setup external PostgreSQL database"
	@echo "  make db-connect     - Connect to external PostgreSQL"

build:
	docker-compose build

up:
	docker-compose up -d

down:
	docker-compose down

restart:
	docker-compose restart

logs:
	docker-compose logs -f

logs-backend:
	docker-compose logs -f backend

logs-frontend:
	docker-compose logs -f frontend

clean:
	docker-compose down
	docker system prune -f

clean-all:
	docker-compose -f docker-compose.yml -f docker-compose.with-db.yml down -v
	docker system prune -af

# Docker with database included
up-with-db:
	docker-compose -f docker-compose.yml -f docker-compose.with-db.yml up -d

down-with-db:
	docker-compose -f docker-compose.yml -f docker-compose.with-db.yml down

logs-with-db:
	docker-compose -f docker-compose.yml -f docker-compose.with-db.yml logs -f

# Testing and migrations
test:
	docker-compose exec backend pytest

migrate:
	docker-compose exec backend alembic upgrade head

# Shell access
shell-backend:
	docker-compose exec backend /bin/bash

shell-frontend:
	docker-compose exec frontend /bin/sh

# External database commands
db-setup:
	@echo "Setting up external PostgreSQL database..."
	@echo "Make sure PostgreSQL is installed and running on your host machine"
	@echo ""
	@echo "To create database and user, run:"
	@echo "  sudo -u postgres createuser medicalai_user"
	@echo "  sudo -u postgres psql -c \"ALTER USER medicalai_user WITH PASSWORD 'medicalai_password';\""
	@echo "  sudo -u postgres createdb -O medicalai_user medicalai"
	@echo ""
	@echo "Or manually:"
	@echo "  sudo -u postgres psql << EOF"
	@echo "  CREATE USER medicalai_user WITH PASSWORD 'medicalai_password';"
	@echo "  CREATE DATABASE medicalai OWNER medicalai_user;"
	@echo "  GRANT ALL PRIVILEGES ON DATABASE medicalai TO medicalai_user;"
	@echo "  EOF"

db-connect:
	psql -h localhost -U medicalai_user -d medicalai

# Development and production modes
dev:
	docker-compose up

dev-with-db:
	docker-compose -f docker-compose.yml -f docker-compose.with-db.yml up

prod:
	NODE_ENV=production ENVIRONMENT=production docker-compose -f docker-compose.yml -f docker-compose.prod.yml up -d

# Standalone production commands (recommended)
standalone-build:
	@echo "Building with cache (fast rebuild)..."
	@echo "Pulling latest base images..."
	DOCKER_BUILDKIT=1 docker-compose -f docker-compose.standalone-prod.yml build --pull

standalone-build-no-cache:
	@echo "Building without cache (clean build)..."
	@echo "Pulling latest base images and building from scratch..."
	DOCKER_BUILDKIT=1 docker-compose -f docker-compose.standalone-prod.yml build --no-cache --pull

standalone-up:
	DOCKER_BUILDKIT=1 docker-compose -f docker-compose.standalone-prod.yml up -d

standalone-down:
	docker-compose -f docker-compose.standalone-prod.yml down

standalone-restart:
	docker-compose -f docker-compose.standalone-prod.yml restart

standalone-logs:
	docker-compose -f docker-compose.standalone-prod.yml logs -f

standalone-logs-backend:
	docker-compose -f docker-compose.standalone-prod.yml logs -f backend

standalone-logs-frontend:
	docker-compose -f docker-compose.standalone-prod.yml logs -f frontend

standalone-rebuild:
	@echo "Rebuilding with cache and restarting..."
	DOCKER_BUILDKIT=1 docker-compose -f docker-compose.standalone-prod.yml up -d --build

standalone-rebuild-no-cache:
	@echo "Rebuilding without cache and restarting..."
	DOCKER_BUILDKIT=1 docker-compose -f docker-compose.standalone-prod.yml build --no-cache
	docker-compose -f docker-compose.standalone-prod.yml up -d

standalone-rebuild-backend:
	DOCKER_BUILDKIT=1 docker-compose -f docker-compose.standalone-prod.yml up -d --build backend

standalone-rebuild-frontend:
	DOCKER_BUILDKIT=1 docker-compose -f docker-compose.standalone-prod.yml up -d --build frontend

# Shell access (requires :debug distroless image)
standalone-shell-backend:
	docker exec -it neuron-analysis-backend /busybox/sh

standalone-inspect-backend:
	docker run --rm -it --entrypoint /busybox/sh neuron-analysis-backend
