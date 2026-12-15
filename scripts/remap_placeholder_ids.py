"""One-time remap of the placeholder standard_id/subject_id/school_id scheme used by
tonight's pilot ingestion (std-7, slugified subject names, school_id=school-demo) onto the
real IDs backend-school actually uses, once those are known.

Takes a JSON mapping file, e.g.:
{
  "school_id": {"school-demo": "<real backend-school schoolId>"},
  "standard_id": {"std-7": "<real classroom id for grade 7>", "std-1": "..."},
  "subject_id": {"gujarati": "<real subject id>", "mathematics": "..."}
}
Any key not present in the mapping is left unchanged (so you can remap incrementally,
standard by standard, rather than needing the whole mapping up front).

Usage:
    python scripts/remap_placeholder_ids.py --mapping mapping.json [--dry-run]
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import update

from app.db.base import AsyncSessionLocal
from app.db.models import AnswerCache, ChatSession, Document, DocumentChunk

TABLES_BY_FIELD = {
    "school_id": [Document, DocumentChunk, ChatSession, AnswerCache],
    "standard_id": [Document, DocumentChunk, ChatSession, AnswerCache],
    "subject_id": [Document, DocumentChunk, ChatSession, AnswerCache],
}


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mapping", required=True, help="Path to the JSON mapping file")
    parser.add_argument("--dry-run", action="store_true", help="Print what would change without committing")
    args = parser.parse_args()

    mapping = json.loads(Path(args.mapping).read_text(encoding="utf-8"))

    async with AsyncSessionLocal() as db:
        for field, old_to_new in mapping.items():
            tables = TABLES_BY_FIELD.get(field)
            if not tables:
                print(f"Skipping unknown field '{field}' (not in TABLES_BY_FIELD)")
                continue
            for old_value, new_value in old_to_new.items():
                for table in tables:
                    column = getattr(table, field, None)
                    if column is None:
                        continue  # e.g. ChatSession has no subject_id-required column path
                    stmt = update(table).where(column == old_value).values(**{field: new_value})
                    if args.dry_run:
                        print(f"[dry-run] {table.__tablename__}.{field}: '{old_value}' -> '{new_value}'")
                    else:
                        result = await db.execute(stmt)
                        print(f"{table.__tablename__}.{field}: '{old_value}' -> '{new_value}' ({result.rowcount} rows)")
        if not args.dry_run:
            await db.commit()
            print("Committed.")
        else:
            print("Dry run only -- nothing committed.")


if __name__ == "__main__":
    asyncio.run(main())
