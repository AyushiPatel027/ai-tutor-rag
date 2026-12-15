import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, require_admin
from app.db.base import get_db
from app.db.models import Document, DocumentChunk
from app.providers.embeddings.factory import get_embeddings_provider
from app.providers.storage.factory import get_storage_provider
from app.schemas.ingest import (
    BulkIngestFileResult,
    BulkIngestResponse,
    IngestResponse,
    TextIngestRequest,
)
from app.services.chunking import chunk_text
from app.services.extraction import extract_text

router = APIRouter()


def _require_school_id(user: CurrentUser) -> str:
    if not user.school_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Token missing school context"
        )
    return user.school_id


async def _ingest(
    db: AsyncSession,
    school_id: str,
    title: str,
    standard_id: str,
    subject_id: str,
    medium: str,
    text: str,
    source_filename: str | None = None,
    storage_key: str | None = None,
) -> tuple[uuid.UUID, int]:
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No extractable text content")

    embeddings = get_embeddings_provider()
    vectors = await embeddings.embed_documents(chunks)

    document = Document(
        title=title,
        school_id=school_id,
        standard_id=standard_id,
        subject_id=subject_id,
        medium=medium,
        source_filename=source_filename,
        storage_key=storage_key,
    )
    db.add(document)
    await db.flush()

    for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
        db.add(
            DocumentChunk(
                document_id=document.id,
                school_id=school_id,
                standard_id=standard_id,
                subject_id=subject_id,
                medium=medium,
                chunk_index=index,
                content=chunk,
                embedding=vector,
            )
        )
    await db.commit()
    return document.id, len(chunks)


@router.post("/ingest/text", response_model=IngestResponse)
async def ingest_text(
    payload: TextIngestRequest,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(require_admin),
) -> IngestResponse:
    school_id = _require_school_id(user)
    document_id, chunk_count = await _ingest(
        db, school_id, payload.title, payload.standard_id, payload.subject_id,
        payload.medium, payload.content,
    )
    return IngestResponse(document_id=str(document_id), chunks_created=chunk_count)


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(
    title: str = Form(...),
    standard_id: str = Form(...),
    subject_id: str = Form(...),
    medium: str = Form(...),
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(require_admin),
) -> IngestResponse:
    school_id = _require_school_id(user)
    content = await file.read()
    text = extract_text(file.filename or "upload.txt", content, medium=medium, subject_id=subject_id)

    # Persist the original (R2 in production, local disk in dev) so it's recoverable later
    # (re-OCR with an improved pipeline, "view original" in the app, etc.) -- previously the
    # uploaded bytes were extracted and discarded, nothing but the derived text survived.
    storage_key = f"{school_id}/{standard_id}/{medium}/{subject_id}/{uuid.uuid4()}_{file.filename}"
    storage = get_storage_provider()
    await storage.upload(storage_key, content, content_type=file.content_type)

    document_id, chunk_count = await _ingest(
        db, school_id, title, standard_id, subject_id, medium, text,
        source_filename=file.filename, storage_key=storage_key,
    )
    return IngestResponse(document_id=str(document_id), chunks_created=chunk_count)


@router.post("/ingest/bulk", response_model=BulkIngestResponse)
async def ingest_bulk(
    standard_id: str = Form(...),
    subject_id: str = Form(...),
    medium: str = Form(...),
    files: list[UploadFile] = File(...),
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(require_admin),
) -> BulkIngestResponse:
    """Upload several files (e.g. every chapter of one subject) in a single request.

    All files share one standard_id/subject_id/medium -- a teacher uploads one subject's
    worth of chapters at a time, same as the /ingest/file scope, just batched. Each file is
    processed independently (own try/except) so one bad file doesn't fail the whole batch,
    same pattern as scripts/ingest_corpus.py's per-item error handling.
    """
    school_id = _require_school_id(user)
    storage = get_storage_provider()
    results: list[BulkIngestFileResult] = []

    for upload in files:
        filename = upload.filename or "upload"
        try:
            content = await upload.read()
            text = extract_text(filename, content, medium=medium, subject_id=subject_id)

            storage_key = f"{school_id}/{standard_id}/{medium}/{subject_id}/{uuid.uuid4()}_{filename}"
            await storage.upload(storage_key, content, content_type=upload.content_type)

            title = filename.rsplit(".", 1)[0]
            document_id, chunk_count = await _ingest(
                db, school_id, title, standard_id, subject_id, medium, text,
                source_filename=filename, storage_key=storage_key,
            )
            results.append(
                BulkIngestFileResult(
                    filename=filename,
                    status="ingested",
                    document_id=str(document_id),
                    chunks_created=chunk_count,
                )
            )
        except HTTPException as exc:
            results.append(BulkIngestFileResult(filename=filename, status="skipped", detail=str(exc.detail)))
        except Exception as exc:  # noqa: BLE001 -- one bad file shouldn't fail the whole batch
            await db.rollback()
            results.append(BulkIngestFileResult(filename=filename, status="error", detail=str(exc)))

    return BulkIngestResponse(standard_id=standard_id, subject_id=subject_id, medium=medium, results=results)
