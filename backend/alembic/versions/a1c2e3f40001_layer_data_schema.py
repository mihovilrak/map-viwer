"""Add layer_data schema for ingested vector tables.

Revision ID: a1c2e3f40001
Revises: 6fcd36138a6e
Create Date: 2026-12-20 12:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "a1c2e3f40001"
down_revision: str | None = "6fcd36138a6e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the data schema and an index for listing layers."""
    op.execute("CREATE SCHEMA IF NOT EXISTS layer_data")
    op.execute("CREATE INDEX IF NOT EXISTS ix_layers_created_at ON layers (created_at)")
    op.execute("ALTER TABLE layers ALTER COLUMN created_at SET NOT NULL")


def downgrade() -> None:
    """Drop the index and the (empty) data schema."""
    op.execute("ALTER TABLE layers ALTER COLUMN created_at DROP NOT NULL")
    op.execute("DROP INDEX IF EXISTS ix_layers_created_at")
    op.execute("DROP SCHEMA IF EXISTS layer_data")
