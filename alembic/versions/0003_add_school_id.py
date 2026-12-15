"""add school_id for tenant isolation

Document/DocumentChunk/ChatSession had no school_id column, so retrieval only filtered
on standard_id/subject_id (app/services/retrieval.py). Two schools using the same
class/subject naming convention (e.g. both using standard_id="grade-7", subject_id=
"science") could retrieve each other's ingested content -- there was nothing in the
query or the schema stopping it.

school_id now comes from the caller's JWT (the `schoolId` claim, already parsed into
CurrentUser.school_id by app/api/deps.py) -- no new client-facing request field, and no
app-side change needed by the Flutter app or backend-school. Every ingest/chat/voice
request now requires that claim to be present (see the `require school_id` guards added
to app/api/routes/*.py in this same change).

Breaking for anything already ingested: existing rows have no school_id to backfill from
(the JWT that created them isn't persisted anywhere), so this column is added NOT NULL
with no default -- the same "you must re-ingest everything" precedent this project already
applies to changing EMBEDDINGS_PROVIDER (see README.md). If this fails against a database
that already has rows, either truncate ai_tutor.documents/document_chunks/chat_sessions
(cascades to document_chunks/chat_messages) and re-ingest, or backfill school_id by hand
before re-running this migration.

Revision ID: 0003
Revises: 0002
Create Date: 2026-09-27

"""
import sqlalchemy as sa

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents", sa.Column("school_id", sa.String(64), nullable=False), schema="ai_tutor"
    )
    op.create_index("ix_documents_school_id", "documents", ["school_id"], schema="ai_tutor")

    op.add_column(
        "document_chunks",
        sa.Column("school_id", sa.String(64), nullable=False),
        schema="ai_tutor",
    )
    op.create_index(
        "ix_document_chunks_school_id", "document_chunks", ["school_id"], schema="ai_tutor"
    )

    op.add_column(
        "chat_sessions", sa.Column("school_id", sa.String(64), nullable=False), schema="ai_tutor"
    )
    op.create_index(
        "ix_chat_sessions_school_id", "chat_sessions", ["school_id"], schema="ai_tutor"
    )


def downgrade() -> None:
    op.drop_index("ix_chat_sessions_school_id", table_name="chat_sessions", schema="ai_tutor")
    op.drop_column("chat_sessions", "school_id", schema="ai_tutor")

    op.drop_index(
        "ix_document_chunks_school_id", table_name="document_chunks", schema="ai_tutor"
    )
    op.drop_column("document_chunks", "school_id", schema="ai_tutor")

    op.drop_index("ix_documents_school_id", table_name="documents", schema="ai_tutor")
    op.drop_column("documents", "school_id", schema="ai_tutor")
