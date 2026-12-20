#!/bin/sh
# Apply database migrations, then run the given command (uvicorn by default).
# Set SKIP_MIGRATIONS=1 to start without migrating (e.g. several replicas).
set -eu

if [ "${SKIP_MIGRATIONS:-0}" != "1" ]; then
    alembic upgrade head
fi

exec "$@"
