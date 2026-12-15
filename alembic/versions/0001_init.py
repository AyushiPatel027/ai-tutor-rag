"""init ai_tutor schema

Revision ID: 0001
Revises:
Create Date: 2026-09-26

"""
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op
from pgvector.sqlalchemy import Vector

from app.config import settings

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

# Must match EMBEDDING_DIM / the active embeddings provider's output size at migration time.
EMBEDDING_DIM = settings.embedding_dim  # 384 by default; set EMBEDDING_DIM=1536 for OpenAI before migrating


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS ai_tutor")
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("title", sa.String(255), nullable=False),
        sa.Column("standard_id", sa.String(64), nullable=False),
        sa.Column("subject_id", sa.String(64), nullable=False),
        sa.Column("source_filename", sa.String(512), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        schema="ai_tutor",
    )
    op.create_index("ix_documents_standard_id", "documents", ["standard_id"], schema="ai_tutor")
    op.create_index("ix_documents_subject_id", "documents", ["subject_id"], schema="ai_tutor")

    op.create_table(
        "document_chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("ai_tutor.documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("standard_id", sa.String(64), nullable=False),
        sa.Column("subject_id", sa.String(64), nullable=False),
        sa.Column("chunk_index", sa.Integer, nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
        schema="ai_tutor",
    )
    op.create_index(
        "ix_document_chunks_standard_id", "document_chunks", ["standard_id"], schema="ai_tutor"
    )
    op.create_index(
        "ix_document_chunks_subject_id", "document_chunks", ["subject_id"], schema="ai_tutor"
    )
    op.execute(
        "CREATE INDEX ix_document_chunks_embedding ON ai_tutor.document_chunks "
        "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
    )

    op.create_table(
        "chat_sessions",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("student_id", sa.String(128), nullable=False),
        sa.Column("standard_id", sa.String(64), nullable=False),
        sa.Column("subject_id", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        schema="ai_tutor",
    )
    op.create_index(
        "ix_chat_sessions_student_id", "chat_sessions", ["student_id"], schema="ai_tutor"
    )

    op.create_table(
        "chat_messages",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "session_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("ai_tutor.chat_sessions.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.String(16), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("citations", postgresql.JSONB, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        schema="ai_tutor",
    )


def downgrade() -> None:
    op.drop_table("chat_messages", schema="ai_tutor")
    op.drop_table("chat_sessions", schema="ai_tutor")
    op.execute("DROP INDEX IF EXISTS ai_tutor.ix_document_chunks_embedding")
    op.drop_table("document_chunks", schema="ai_tutor")
    op.drop_table("documents", schema="ai_tutor")
    op.execute("DROP SCHEMA IF EXISTS ai_tutor CASCADE")
