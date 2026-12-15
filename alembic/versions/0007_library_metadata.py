"""library metadata: board, doc_type, source hash, embedding model

The curriculum library (official GSEB/CBSE textbooks, plus teacher resources such as lesson
plans and past papers) is loaded once into a shared tenant instead of once per school. Loading
needs to be resumable and safe to re-run, and retrieval needs to keep textbook content apart from
lesson plans and exam papers:

- documents.board / doc_type: which board a document belongs to, and whether it is a textbook,
  a lesson plan, a marking scheme or a past paper. document_chunks.doc_type is denormalized so
  retrieval can filter on it in the same query (as it already does for school/standard/medium).
  Existing rows are textbook content, so doc_type defaults to 'textbook'.
- documents.source_sha256: hash of the original PDF. Re-running a load skips a file whose hash is
  already present, and renamed or duplicate files cannot be loaded twice.
- documents.embedding_model: which model produced the vectors, e.g.
  'openai:text-embedding-3-small'. Vectors from different models are not comparable even when the
  dimension matches, so the loader refuses to mix them. Existing rows are left NULL (unknown).

Run `alembic upgrade head` after deploying (it is not automatic).

Revision ID: 0007
Revises: 0006
Create Date: 2026-10-02

"""
import sqlalchemy as sa

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("documents", sa.Column("board", sa.String(16), nullable=True), schema="ai_tutor")
    op.add_column(
        "documents",
        sa.Column("doc_type", sa.String(32), nullable=False, server_default="textbook"),
        schema="ai_tutor",
    )
    op.add_column("documents", sa.Column("source_sha256", sa.String(64), nullable=True), schema="ai_tutor")
    op.add_column("documents", sa.Column("embedding_model", sa.String(128), nullable=True), schema="ai_tutor")
    op.add_column(
        "document_chunks",
        sa.Column("doc_type", sa.String(32), nullable=False, server_default="textbook"),
        schema="ai_tutor",
    )
    op.create_index("ix_documents_doc_type", "documents", ["doc_type"], schema="ai_tutor")
    op.create_index("ix_document_chunks_doc_type", "document_chunks", ["doc_type"], schema="ai_tutor")
    # One load per (school, original file). Partial: older rows have no hash.
    op.create_index(
        "uq_documents_school_sha256",
        "documents",
        ["school_id", "source_sha256"],
        unique=True,
        schema="ai_tutor",
        postgresql_where=sa.text("source_sha256 IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_documents_school_sha256", table_name="documents", schema="ai_tutor")
    op.drop_index("ix_document_chunks_doc_type", table_name="document_chunks", schema="ai_tutor")
    op.drop_index("ix_documents_doc_type", table_name="documents", schema="ai_tutor")
    op.drop_column("document_chunks", "doc_type", schema="ai_tutor")
    op.drop_column("documents", "embedding_model", schema="ai_tutor")
    op.drop_column("documents", "source_sha256", schema="ai_tutor")
    op.drop_column("documents", "doc_type", schema="ai_tutor")
    op.drop_column("documents", "board", schema="ai_tutor")
