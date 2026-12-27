"""create predictions table

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-24 00:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "0002"
down_revision: str | Sequence[str] | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

RESULTS_CHECK_SQL = (
    "("
    "(requested_model = 'classification' AND classification IS NOT NULL"
    " AND regression IS NULL)"
    " OR (requested_model = 'regression' AND classification IS NULL"
    " AND regression IS NOT NULL)"
    " OR (requested_model = 'both' AND classification IS NOT NULL"
    " AND regression IS NOT NULL)"
    ")"
    " AND (classification IS NULL OR jsonb_typeof(classification) = 'object')"
    " AND (regression IS NULL OR jsonb_typeof(regression) = 'object')"
)


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("id", sa.BigInteger(), sa.Identity(always=True), nullable=False),
        sa.Column("user_id", sa.BigInteger(), nullable=False),
        sa.Column("ticker", sa.String(length=10), nullable=False),
        sa.Column("quote_date", sa.Date(), nullable=False),
        sa.Column("requested_model", sa.String(length=32), nullable=False),
        sa.Column("classification", postgresql.JSONB(none_as_null=True), nullable=True),
        sa.Column("regression", postgresql.JSONB(none_as_null=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name="fk_predictions_user_id_users",
        ),
        sa.CheckConstraint(RESULTS_CHECK_SQL, name="ck_predictions_requested_model_results"),
    )
    op.create_index(
        "ix_predictions_user_id_created_at_id",
        "predictions",
        ["user_id", "created_at", "id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_predictions_user_id_created_at_id", table_name="predictions")
    op.drop_table("predictions")
