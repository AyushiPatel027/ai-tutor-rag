"""documents: one copy per (school, file hash, standard, medium, subject)

0007 made (school_id, source_sha256) unique, so a PDF that DIKSHA files under several boards,
mediums or subjects (134 of the 627 Std 10 entries) could be loaded only once, and students of the
other filings found no content for those chapters. Retrieval is scoped by standard/medium/subject,
so each filing needs its own copy: the unique index now includes that scope.

Run `alembic upgrade head` after deploying (it is not automatic).

Revision ID: 0008
Revises: 0007
Create Date: 2026-10-08

"""
import sqlalchemy as sa

from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_index("uq_documents_school_sha256", table_name="documents", schema="ai_tutor")
    op.create_index(
        "uq_documents_school_sha256_scope",
        "documents",
        ["school_id", "source_sha256", "standard_id", "medium", "subject_id"],
        unique=True,
        schema="ai_tutor",
        postgresql_where=sa.text("source_sha256 IS NOT NULL"),
    )


def downgrade() -> None:
    # Only possible while no hash appears under two scopes.
    op.drop_index("uq_documents_school_sha256_scope", table_name="documents", schema="ai_tutor")
    op.create_index(
        "uq_documents_school_sha256",
        "documents",
        ["school_id", "source_sha256"],
        unique=True,
        schema="ai_tutor",
        postgresql_where=sa.text("source_sha256 IS NOT NULL"),
    )
