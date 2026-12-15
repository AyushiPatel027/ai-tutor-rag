"""Which school ids a request may read curriculum content from.

Every query over documents/chunks must filter on school_id (the tenant boundary, see
CLAUDE.md). The one deliberate exception is the shared curriculum library: official textbooks
are public and identical for every school, so they are loaded once under a reserved tenant id
(settings.library_school_id) instead of once per school. A request may read its OWN school's
rows plus the library's. It can never read another school's, and it can never write library rows
(ingest endpoints always write under the caller's own school id).
"""
from app.config import settings


def readable_school_ids(school_id: str) -> list[str]:
    ids = [school_id]
    library = settings.library_school_id
    if library and library != school_id:
        ids.append(library)
    return ids
