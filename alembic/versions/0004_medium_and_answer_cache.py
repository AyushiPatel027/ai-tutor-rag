"""add medium column and answer_cache table

The scraped GCERT/GSEB corpus is split by medium of instruction (Gujarati vs
English vs Hindi vs Urdu) as well as standard/subject -- two different mediums
can and do share the same standard_id/subject_id convention (e.g. both GSEB
Gujarati and GSEB English medium have a "Mathematics" subject for every
standard), so medium must be a first-class filter dimension alongside
standard_id/subject_id, the same way school_id was added for tenant isolation
in 0003. Documents/DocumentChunks/ChatSessions all get a required `medium`
column; there is no safe default to backfill from, so (consistent with the
0003 precedent) this is a breaking change requiring re-ingestion.

answer_cache is new: a semantic + exact answer cache so repeat or
near-duplicate questions (across potentially thousands of students asking
the same thing) never re-hit the LLM. Looked up two ways before falling back
to a real agent run:
  1. exact match on `question_normalized` (cheap, deterministic)
  2. nearest-neighbor cosine search on `question_embedding` within the same
     school_id/standard_id/subject_id/medium scope, above a similarity
     threshold (see app/services/cache_service.py)
`hit_count`/`last_used_at` exist so a future cleanup job can evict cold
entries without needing a separate analytics table.

Revision ID: 0004
Revises: 0003
Create Date: 2026-09-28

"""
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op
from pgvector.sqlalchemy import Vector

from app.config import settings

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

# Must match EMBEDDING_DIM / the active embeddings provider's output size at migration time
# (see the same caveat on 0001's EMBEDDING_DIM and README.md's re-ingest-on-change note).
EMBEDDING_DIM = settings.embedding_dim  # 384 by default; set EMBEDDING_DIM=1536 for OpenAI before migrating


def upgrade() -> None:
    for table in ("documents", "document_chunks", "chat_sessions"):
        op.add_column(table, sa.Column("medium", sa.String(32), nullable=False), schema="ai_tutor")
        op.create_index(f"ix_{table}_medium", table, ["medium"], schema="ai_tutor")

    op.create_table(
        "answer_cache",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("school_id", sa.String(64), nullable=False),
        sa.Column("standard_id", sa.String(64), nullable=False),
        sa.Column("subject_id", sa.String(64), nullable=True),
        sa.Column("medium", sa.String(32), nullable=False),
        sa.Column("question_normalized", sa.Text, nullable=False),
        sa.Column("question_embedding", Vector(EMBEDDING_DIM), nullable=False),
        sa.Column("answer", sa.Text, nullable=False),
        sa.Column("citations", postgresql.JSONB, nullable=True),
        sa.Column("hit_count", sa.Integer, nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("last_used_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        schema="ai_tutor",
    )
    op.create_index(
        "ix_answer_cache_scope",
        "answer_cache",
        ["school_id", "standard_id", "subject_id", "medium"],
        schema="ai_tutor",
    )
    op.execute(
        "CREATE INDEX ix_answer_cache_embedding ON ai_tutor.answer_cache "
        "USING ivfflat (question_embedding vector_cosine_ops) WITH (lists = 100)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ai_tutor.ix_answer_cache_embedding")
    op.drop_table("answer_cache", schema="ai_tutor")

    for table in ("chat_sessions", "document_chunks", "documents"):
        op.drop_index(f"ix_{table}_medium", table_name=table, schema="ai_tutor")
        op.drop_column(table, "medium", schema="ai_tutor")
