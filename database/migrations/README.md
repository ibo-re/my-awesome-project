# Database Migrations

This directory contains database migration scripts managed by [Alembic](https://alembic.sqlalchemy.org/en/latest/).

## Getting Started

First, make sure Alembic is installed:

```bash
pip install alembic
```

## Migration Commands

### Initialize Alembic (first time only)

```bash
alembic init migrations
```

### Create a New Migration

```bash
alembic revision --autogenerate -m "Description of changes"
```

### Apply Migrations

To apply all pending migrations:

```bash
alembic upgrade head
```

To apply a specific number of migrations:

```bash
alembic upgrade +2
```

### Rollback Migrations

To rollback the most recent migration:

```bash
alembic downgrade -1
```

To rollback to a specific version:

```bash
alembic downgrade <revision_id>
```

### View Migration History

```bash
alembic history --verbose
```

## Best Practices

1. Always run migrations in development before deploying to production
2. Back up the database before applying migrations in production
3. Make migrations idempotent when possible
4. Keep migrations small and focused on specific changes
5. Add detailed comments in migration scripts

## Migration Files

- **env.py**: Alembic environment configuration
- **script.py.mako**: Template for new migration scripts
- **versions/**: Directory containing migration script versions

Each migration script in the versions directory represents a database schema change and contains both upgrade and downgrade functions.