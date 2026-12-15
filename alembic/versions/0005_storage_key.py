"""add storage_key to documents

The client's production deploy target is a KVM4 VPS with Cloudflare R2 for object storage
(S3-compatible). Original uploaded files (PDF/DOCX teacher uploads, or bulk-ingested
textbook PDFs) are now optionally persisted through the new StorageProvider abstraction
(app/providers/storage/ -- "local" for dev, "r2" for production) rather than being
extracted and discarded. storage_key records where the original lives: a local filesystem
path in dev, an R2 object key in production.

Nullable, not backfilled: nothing ingested before this migration has an original file
persisted anywhere to point at (source_filename was always just a display label, never a
retrievable location) -- this only starts applying to content ingested from here on.

Revision ID: 0005
Revises: 0004
Create Date: 2026-09-28

"""
import sqlalchemy as sa

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents", sa.Column("storage_key", sa.String(512), nullable=True), schema="ai_tutor"
    )


def downgrade() -> None:
    op.drop_column("documents", "storage_key", schema="ai_tutor")
