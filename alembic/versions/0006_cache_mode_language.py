"""scope answer_cache by tutor mode and answer language

/chat now has three modes (doubt, teaching_assistant, exam_prep) and an answer language. The
same question gets a different answer in each mode and language, so a cached answer must only
be served within the mode and language it was produced for -- otherwise an exam-prep answer
could come back for a plain doubt, or a Gujarati answer for a request that asked for English.

Existing rows were all produced by the doubt-style tutor, in the medium's own language, so they
are backfilled as mode='doubt' and language derived from medium (gujarati->gu, hindi->hi,
anything else->en).

Run `alembic upgrade head` after deploying (it is not automatic).

Revision ID: 0006
Revises: 0005
Create Date: 2026-10-02

"""
import sqlalchemy as sa

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "answer_cache",
        sa.Column("mode", sa.String(32), nullable=False, server_default="doubt"),
        schema="ai_tutor",
    )
    op.add_column(
        "answer_cache",
        sa.Column("language", sa.String(8), nullable=False, server_default="en"),
        schema="ai_tutor",
    )
    op.execute(
        "UPDATE ai_tutor.answer_cache SET language = CASE medium "
        "WHEN 'gujarati' THEN 'gu' WHEN 'hindi' THEN 'hi' ELSE 'en' END"
    )
    op.drop_index("ix_answer_cache_scope", table_name="answer_cache", schema="ai_tutor")
    op.create_index(
        "ix_answer_cache_scope",
        "answer_cache",
        ["school_id", "standard_id", "subject_id", "medium", "mode", "language"],
        schema="ai_tutor",
    )


def downgrade() -> None:
    op.drop_index("ix_answer_cache_scope", table_name="answer_cache", schema="ai_tutor")
    op.create_index(
        "ix_answer_cache_scope",
        "answer_cache",
        ["school_id", "standard_id", "subject_id", "medium"],
        schema="ai_tutor",
    )
    op.drop_column("answer_cache", "language", schema="ai_tutor")
    op.drop_column("answer_cache", "mode", schema="ai_tutor")
