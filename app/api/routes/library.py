"""Original curriculum files (the PDFs the library text was extracted from), served to signed-in users.

The service has no public port: the ERP backend calls this with the user's own token and hands the file on to the app.
Files live on the server's disk, one per distinct source file, named by its SHA-256 (the same file can belong to several
standards or subjects, so it is stored once). Students and parents may open textbooks only; lesson plans, marking
schemes and past papers are for teachers and admins.
"""
import re
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import CurrentUser, get_current_user
from app.config import settings
from app.db.base import get_db
from app.db.models import Document
from app.services.tenancy import readable_school_ids

router = APIRouter()

_SHA = re.compile(r"^[0-9a-f]{64}$")
_STAFF_ROLES = {"teacher", "schooladmin", "admin", "superadmin"}


def original_path(sha256: str | None) -> Path | None:
    """The stored file for a source hash, or None if there is none (bad hash, or not uploaded)."""
    if not sha256 or not _SHA.match(sha256):
        return None
    path = Path(settings.library_files_dir) / f"{sha256}.pdf"
    return path if path.is_file() else None


async def _find_document(db: AsyncSession, document_id: uuid.UUID, school_id: str) -> Document | None:
    result = await db.execute(
        select(Document).where(Document.id == document_id, Document.school_id.in_(readable_school_ids(school_id)))
    )
    return result.scalar_one_or_none()


def _download_name(title: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._ -]+", "", title or "").strip() or "textbook"
    return f"{name[:120]}.pdf"


@router.get("/v1/library/documents/{document_id}/file")
async def original_file(
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
) -> FileResponse:
    if not user.school_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail="Token missing school context")
    doc = await _find_document(db, document_id, user.school_id)
    # A document of another school, one that does not exist and one a student may not open all look the same.
    if doc is None or (doc.doc_type != "textbook" and (user.role or "").lower() not in _STAFF_ROLES):
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="Document not found")
    path = original_path(doc.source_sha256)
    if path is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail="The original file is not available for this document")
    return FileResponse(
        path,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="{_download_name(doc.title)}"', "Cache-Control": "private, max-age=3600"},
    )
