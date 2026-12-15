"""usage_log: one row per OpenAI call (tokens and estimated cost, per feature)

Lets the real cost of each feature be read back (scripts/usage_report.py) instead of guessed. Written in the
background by app/services/usage.py; a failed write never affects an answer. Holds no question or answer text, no
student or user ids: only the feature name, portal, school id, model, token counts and the estimated cost.

Run `alembic upgrade head` after deploying (it is not automatic).

Revision ID: 0010
Revises: 0009
Create Date: 2026-10-09

"""
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision = "0010"
down_revision = "0009"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "usage_log",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("model", sa.String(64), nullable=False),
        sa.Column("feature", sa.String(96), nullable=False),
        sa.Column("portal", sa.String(16), nullable=True),
        sa.Column("school_id", sa.String(64), nullable=True),
        sa.Column("input_tokens", sa.Integer, nullable=False, server_default="0"),
        sa.Column("output_tokens", sa.Integer, nullable=False, server_default="0"),
        sa.Column("cached_tokens", sa.Integer, nullable=False, server_default="0"),
        sa.Column("audio_seconds", sa.Float, nullable=True),
        sa.Column("characters", sa.Integer, nullable=True),
        sa.Column("est_usd", sa.Numeric(12, 6), nullable=True),
        schema="ai_tutor",
    )
    op.create_index("ix_usage_log_at", "usage_log", ["at"], schema="ai_tutor")
    op.create_index("ix_usage_log_feature", "usage_log", ["feature"], schema="ai_tutor")


def downgrade() -> None:
    op.drop_index("ix_usage_log_feature", table_name="usage_log", schema="ai_tutor")
    op.drop_index("ix_usage_log_at", table_name="usage_log", schema="ai_tutor")
    op.drop_table("usage_log", schema="ai_tutor")
