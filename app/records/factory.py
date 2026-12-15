from functools import lru_cache

from app.config import settings
from app.records.repository import RecordsRepository


@lru_cache
def get_records_repository() -> RecordsRepository | None:
    """The configured records source, or None when none is configured.

    RECORDS_BACKEND:
      none  (default) -- records tools answer 503 "records not configured". Safe for production
                         until the ERP views exist: no student ever sees invented data.
      fake            -- in-memory demo data (app/records/fake.py). Development and tests only.
      sql             -- reads the ERP's read-only views. Not implemented yet.
    """
    backend = settings.records_backend.lower()
    if backend == "none":
        return None
    if backend == "fake":
        from app.records.fake import demo_records

        return demo_records()
    if backend == "sql":
        raise NotImplementedError("RECORDS_BACKEND=sql needs the ERP read-only views (S4 follow-up)")
    raise ValueError(f"Unknown RECORDS_BACKEND: {settings.records_backend}")
