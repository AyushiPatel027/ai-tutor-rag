"""drop the approximate (ivfflat) vector indexes: search is exact

0001/0004 created ivfflat indexes (lists = 100) on document_chunks.embedding and answer_cache.question_embedding.
ivfflat searches only the single nearest cluster by default (ivfflat.probes = 1) and applies the WHERE filters
(school / standard / subject / medium) *after* that, so a filtered question could get back too few or no chunks,
or miss the right chapter. Measured on the Std 10 eval sets, exhaustive search raised the right-chapter-first rate
by 7-14 points and top-5 by 7-10 points.

Without the indexes Postgres filters with the btree indexes on school/standard/subject/medium first and ranks the
few thousand remaining rows exactly: milliseconds at this size. Revisit (HNSW, or ivfflat with high probes and
iterative scan) only if the tables grow by an order of magnitude.

Revision ID: 0009
Revises: 0008
Create Date: 2026-10-09

"""
from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ai_tutor.ix_document_chunks_embedding")
    op.execute("DROP INDEX IF EXISTS ai_tutor.ix_answer_cache_embedding")


def downgrade() -> None:
    op.execute(
        "CREATE INDEX ix_document_chunks_embedding ON ai_tutor.document_chunks "
        "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
    )
    op.execute(
        "CREATE INDEX ix_answer_cache_embedding ON ai_tutor.answer_cache "
        "USING ivfflat (question_embedding vector_cosine_ops) WITH (lists = 100)"
    )
