"""make chat_sessions.subject_id nullable

Some callers only know the student's class, not which subject a question is
about (e.g. a caller resolving the student from their own identity data, with
no subject picker on that screen), so a chat session may be scoped to the
whole class instead of one subject.

Revision ID: 0002
Revises: 0001
Create Date: 2026-09-27

"""
import sqlalchemy as sa

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column(
        "chat_sessions",
        "subject_id",
        existing_type=sa.String(64),
        nullable=True,
        schema="ai_tutor",
    )


def downgrade() -> None:
    op.alter_column(
        "chat_sessions",
        "subject_id",
        existing_type=sa.String(64),
        nullable=False,
        schema="ai_tutor",
    )
