import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import DateTime, Float, ForeignKey, Integer, Numeric, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from app.config import settings


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = {"schema": "ai_tutor"}

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title: Mapped[str] = mapped_column(String(255))
    # Tenant boundary: every retrieval query must filter on this. Without it, two schools
    # using the same standard_id/subject_id naming convention (e.g. both "grade-7"/"science")
    # could retrieve each other's ingested content -- see alembic/versions/0003_add_school_id.py.
    school_id: Mapped[str] = mapped_column(String(64), index=True)
    standard_id: Mapped[str] = mapped_column(String(64), index=True)
    subject_id: Mapped[str] = mapped_column(String(64), index=True)
    # Language of instruction the source content is written in (e.g. "gujarati", "english").
    # A different filter dimension from subject_id -- the same standard/subject combination
    # exists in more than one medium, and retrieval must never mix them (see 0004 migration).
    medium: Mapped[str] = mapped_column(String(32), index=True)
    # Library metadata (alembic 0007): which board, what kind of document, which exact file, and
    # which embedding model produced the vectors (vectors from different models never mix).
    board: Mapped[str | None] = mapped_column(String(16), nullable=True)
    doc_type: Mapped[str] = mapped_column(String(32), default="textbook", server_default="textbook", index=True)
    source_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    source_filename: Mapped[str | None] = mapped_column(String(512), nullable=True)
    # Reference into the active StorageProvider (a local path in dev, an R2 object key in
    # production) for the original uploaded file, if one was kept -- see
    # app/providers/storage/. Null for anything ingested via /ingest/text (no original file
    # to store) or ingested before this column existed.
    storage_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = {"schema": "ai_tutor"}

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("ai_tutor.documents.id", ondelete="CASCADE")
    )
    # Denormalized from the parent Document (not derived via a join) so retrieval's ORDER BY
    # embedding <-> query can filter on school_id directly in the same query.
    school_id: Mapped[str] = mapped_column(String(64), index=True)
    standard_id: Mapped[str] = mapped_column(String(64), index=True)
    subject_id: Mapped[str] = mapped_column(String(64), index=True)
    medium: Mapped[str] = mapped_column(String(32), index=True)
    # Denormalized from the parent Document, like the columns above, so retrieval can keep
    # textbook content apart from lesson plans / exam papers in the same query.
    doc_type: Mapped[str] = mapped_column(String(32), default="textbook", server_default="textbook", index=True)
    chunk_index: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    # Dimension must match EMBEDDING_DIM / the active embeddings provider's output size.
    embedding: Mapped[list[float]] = mapped_column(Vector(settings.embedding_dim))

    document: Mapped["Document"] = relationship(back_populates="chunks")


class ChatSession(Base):
    __tablename__ = "chat_sessions"
    __table_args__ = {"schema": "ai_tutor"}

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    student_id: Mapped[str] = mapped_column(String(128), index=True)
    school_id: Mapped[str] = mapped_column(String(64), index=True)
    standard_id: Mapped[str] = mapped_column(String(64))
    # Nullable: a caller that only knows the student's class (not which subject they're
    # asking about) starts a session scoped to the whole class instead of one subject.
    subject_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    medium: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class AnswerCache(Base):
    """Semantic + exact cache of prior question -> answer pairs, checked before any LLM call.

    Scoped identically to retrieval (school_id/standard_id/subject_id/medium) so a cached
    answer is never served across a tenant, class, or language boundary it wasn't produced
    for. See app/services/cache_service.py for the lookup logic and alembic 0004 for why
    this exists.
    """

    __tablename__ = "answer_cache"
    __table_args__ = {"schema": "ai_tutor"}

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    school_id: Mapped[str] = mapped_column(String(64), index=True)
    standard_id: Mapped[str] = mapped_column(String(64), index=True)
    subject_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    medium: Mapped[str] = mapped_column(String(32), index=True)
    # Tutor mode and answer language the cached answer was produced for (see alembic 0006) --
    # an answer is only ever reused within the same mode and language.
    mode: Mapped[str] = mapped_column(String(32), default="doubt", server_default="doubt")
    language: Mapped[str] = mapped_column(String(8), default="en", server_default="en")
    # The question after language normalization (Romanized -> native script) but before
    # embedding -- lets an exact-match lookup catch verbatim repeats cheaply, with no
    # vector search needed at all.
    question_normalized: Mapped[str] = mapped_column(Text)
    question_embedding: Mapped[list[float]] = mapped_column(Vector(settings.embedding_dim))
    answer: Mapped[str] = mapped_column(Text)
    citations: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    hit_count: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_used_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    __table_args__ = {"schema": "ai_tutor"}

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("ai_tutor.chat_sessions.id", ondelete="CASCADE")
    )
    role: Mapped[str] = mapped_column(String(16))  # "user" | "assistant"
    content: Mapped[str] = mapped_column(Text)
    citations: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class UsageLog(Base):
    """One OpenAI call: what it was for, its tokens and its estimated cost (see app/services/usage.py)."""

    __tablename__ = "usage_log"
    __table_args__ = {"schema": "ai_tutor"}

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
    kind: Mapped[str] = mapped_column(String(16))  # llm | embedding | stt | tts
    model: Mapped[str] = mapped_column(String(64))
    feature: Mapped[str] = mapped_column(String(96), index=True)  # a tool id (student.quiz_generator) or chat:<mode>
    portal: Mapped[str | None] = mapped_column(String(16), nullable=True)
    school_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cached_tokens: Mapped[int] = mapped_column(Integer, default=0)
    audio_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    characters: Mapped[int | None] = mapped_column(Integer, nullable=True)
    est_usd: Mapped[float | None] = mapped_column(Numeric(12, 6), nullable=True)
