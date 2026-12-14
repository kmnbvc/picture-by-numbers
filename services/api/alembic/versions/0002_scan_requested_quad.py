"""add requested quad to scans

Revision ID: 0002_scan_requested_quad
Revises: 0001_initial_schema
Create Date: 2026-12-12
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

# revision identifiers, used by Alembic.
revision = "0002_scan_requested_quad"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    cols = {c["name"] for c in inspector.get_columns("scans")}
    if "requested_quad_json" not in cols:
        op.add_column("scans", sa.Column("requested_quad_json", sa.Text(), nullable=True))


def downgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    cols = {c["name"] for c in inspector.get_columns("scans")}
    if "requested_quad_json" in cols:
        op.drop_column("scans", "requested_quad_json")
