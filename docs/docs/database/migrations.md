# Database Migrations

Database schema changes are managed using Alembic.

## Migration History

See the [migration changelog](https://github.com/mihovilrak/map-viwer/blob/main/backend/migrations/CHANGELOG.md)
(`backend/migrations/CHANGELOG.md`) for the full history. The backend container
runs `alembic upgrade head` on start unless `SKIP_MIGRATIONS=1`.

## Running Migrations

### Apply All Migrations

```bash
cd backend
uv run alembic upgrade head
```

### Create a New Migration

```bash
cd backend
uv run alembic revision -m "description_of_changes"
```

Edit the generated file in `backend/alembic/versions/` to add upgrade and downgrade functions.

### Rollback Migrations

```bash
# Roll back one migration
uv run alembic downgrade -1

# Roll back all migrations
uv run alembic downgrade base
```

### View Migration Status

```bash
# View migration history
uv run alembic history

# View current migration
uv run alembic current
```

## Migration Files

Migrations are stored in `backend/alembic/versions/`.

Each migration file contains:

- `upgrade()`: Function to apply the migration
- `downgrade()`: Function to rollback the migration

## Best Practices

1. Always test migrations on a copy of production data
2. Write reversible migrations (implement both upgrade and downgrade)
3. Use raw SQL for complex operations
4. Document breaking changes in migration comments
5. Review migrations before applying to production

## Troubleshooting

### Migration Fails

1. Check database connection: `psql $DATABASE_URL`
2. Verify migration file syntax
3. Check for conflicting migrations
4. Review Alembic logs

### Migration Out of Sync

If migrations are out of sync:

```bash
# Stamp database to current migration
uv run alembic stamp head
```

**Warning**: Only use this if you're sure the database schema matches the migration state.
