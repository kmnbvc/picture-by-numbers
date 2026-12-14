"""add token label_manual flag

Revision ID: 0003_token_label_manual
Revises: 0002_scan_requested_quad
Create Date: 2026-12-14
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy import inspect

# revision identifiers, used by Alembic.
revision = "0003_token_label_manual"
down_revision = "0002_scan_requested_quad"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    cols = {c["name"] for c in inspector.get_columns("tokens")}
    if "label_manual" not in cols:
        op.add_column(
            "tokens",
            sa.Column("label_manual", sa.Integer(), nullable=False, server_default=sa.text("0")),
        )


def downgrade() -> None:
    bind = op.get_bind()
    inspector = inspect(bind)
    cols = {c["name"] for c in inspector.get_columns("tokens")}
    if "label_manual" in cols:
        op.drop_column("tokens", "label_manual")
