"""Add data_version to layers, bumped when attribute data changes.

Revision ID: b2d4f5a60002
Revises: a1c2e3f40001
Create Date: 2026-12-21 12:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "b2d4f5a60002"
down_revision: str | None = "a1c2e3f40001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add the version used to bust tile caches."""
    op.execute("ALTER TABLE layers ADD COLUMN data_version integer NOT NULL DEFAULT 1")


def downgrade() -> None:
    """Drop the version column."""
    op.execute("ALTER TABLE layers DROP COLUMN data_version")
