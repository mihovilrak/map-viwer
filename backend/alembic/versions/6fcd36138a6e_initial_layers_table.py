"""initial_layers_table.

Revision ID: 6fcd36138a6e
Revises:
Create Date: 2025-12-27 13:37:21.115958

Creates the initial layers table for storing layer metadata.
Also enables PostGIS extension if not already present.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa  # noqa: F401

from alembic import op

revision: str = '6fcd36138a6e'
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create layers table and enable PostGIS extension."""
    op.execute("CREATE EXTENSION IF NOT EXISTS postgis;")

    op.execute("""
        CREATE TABLE IF NOT EXISTS layers (
          id TEXT PRIMARY KEY,
          name TEXT NOT NULL,
          source TEXT NOT NULL,
          provider TEXT NOT NULL,
          table_name TEXT,
          geom_type TEXT,
          srid INTEGER,
          bbox_minx DOUBLE PRECISION,
          bbox_miny DOUBLE PRECISION,
          bbox_maxx DOUBLE PRECISION,
          bbox_maxy DOUBLE PRECISION,
          local_path TEXT,
          created_at TIMESTAMPTZ DEFAULT now()
        );
    """)


def downgrade() -> None:
    """Drop layers table."""
    op.execute("DROP TABLE IF EXISTS layers;")
