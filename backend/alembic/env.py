"""Alembic environment.

The database URL comes from ``sqlalchemy.url`` (``alembic -x`` / ini) when set,
otherwise from the application settings (``DATABASE_URL``). Plain
``postgresql://`` URLs are switched to the psycopg 3 driver.
"""

import logging.config

import sqlalchemy
from sqlalchemy import pool

from alembic import context
from app.core.config import Settings

config = context.config

if config.config_file_name is not None:
    logging.config.fileConfig(config.config_file_name, disable_existing_loggers=False)

target_metadata = None


def _database_url() -> str:
    url = config.get_main_option("sqlalchemy.url") or Settings().database_url
    parsed = sqlalchemy.engine.make_url(url)
    if parsed.drivername in {"postgresql", "postgres"}:
        parsed = parsed.set(drivername="postgresql+psycopg")
    return parsed.render_as_string(hide_password=False)


def run_migrations_offline() -> None:
    """Emit SQL to stdout without connecting."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live database."""
    engine = sqlalchemy.create_engine(_database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
