"""Load the sample chapter into the demo school so textbook-grounded questions work on first launch.

Run inside the demo container: python scripts/demo_seed.py   (idempotent: does nothing if already loaded)
"""
import asyncio
from pathlib import Path

from sqlalchemy import func, select

from app.api.routes.ingest import _ingest
from app.db.base import AsyncSessionLocal
from app.db.models import Document
from app.services.extraction import extract_text

SCHOOL = "school-demo"
SAMPLE = Path(__file__).resolve().parent.parent / "demo" / "public_sample" / "photosynthesis.txt"
TITLE = "Science - Photosynthesis (public sample)"


async def main() -> None:
    async with AsyncSessionLocal() as db:
        existing = await db.scalar(select(func.count()).select_from(Document).where(Document.school_id == SCHOOL))
        if existing:
            print(f"Sample content already loaded ({existing} document(s)).")
            return
        text = extract_text(SAMPLE.name, SAMPLE.read_bytes(), medium="english", subject_id="science")
        _, chunks = await _ingest(db, SCHOOL, TITLE, "std-10-gseb", "science", "english", text, source_filename=SAMPLE.name)
        print(f"Loaded sample chapter: {chunks} chunks.")


asyncio.run(main())
