"""initial schema

Revision ID: 0001_initial_schema
Revises: 
Create Date: 2026-12-11
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import inspect

from pbs_api.models import Base

# revision identifiers, used by Alembic.
revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    existing = set(inspector.get_table_names())
    # Safe for existing SQLite/Postgres databases: create only missing tables.
    for table in Base.metadata.sorted_tables:
        if table.name not in existing:
            table.create(bind=bind)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    existing = set(inspector.get_table_names())
    for table in reversed(Base.metadata.sorted_tables):
        if table.name in existing:
            table.drop(bind=bind)
