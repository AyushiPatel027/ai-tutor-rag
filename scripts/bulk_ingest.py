"""Bulk-ingest a folder tree of curriculum PDFs into the AI Tutor service.

Expected layout (matches the NCERT dataset used for testing):

    <dataset-root>/Class_7/Science/Class_7_Science_English.zip      (zip of chapter PDFs)
    <dataset-root>/Class_10/Science/Class_10_Science_English/*.pdf  (already-extracted chapter PDFs)

Each Class_* folder becomes one standard_id, each subject folder inside it becomes one
subject_id, and every PDF inside (whether zipped or already extracted) is ingested as its
own document. Re-running the script skips files it already ingested successfully, tracked
in a local state file - safe to re-run after fixing an error partway through a big batch.

IMPORTANT: standard_id/subject_id here default to the folder names (e.g. "Class_7",
"Science"). In production these must match the real classId/subjectId values used by the
app that will query this service - pass --standard-mapping / --subject-mapping (JSON files
of {"folder name": "real id"}) once you have those values from the real database. Without a
mapping, content is tagged with folder names and only queryable by those same folder-name
strings, which is fine for local testing but will not match a real deployment's classId.

Usage:
    python scripts/bulk_ingest.py --dataset-root "D:\\path\\to\\NCERT_Books" \\
        --api-base http://localhost:8000 --jwt-secret "$(grep JWT_ACCESS_SECRET .env | cut -d= -f2)"

    # with real ID mappings, and a real admin token instead of minting a local test one:
    python scripts/bulk_ingest.py --dataset-root "..." --api-base https://ai-tutor.example.com \\
        --token "<real admin JWT>" \\
        --standard-mapping standard_mapping.json --subject-mapping subject_mapping.json
"""

import argparse
import json
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import httpx
import jwt as pyjwt

DEFAULT_TIMEOUT = 120.0
RETRIES = 2


def mint_test_token(secret: str, sub: str = "bulk-ingest-admin") -> str:
    payload = {
        "sub": sub,
        "role": "admin",
        "tokenType": "access",
        "iat": int(time.time()),
        "exp": int(time.time()) + 3600 * 6,
    }
    return pyjwt.encode(payload, secret, algorithm="HS256")


def load_mapping(path: str | None) -> dict:
    if not path:
        return {}
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_state(path: Path) -> set:
    if not path.exists():
        return set()
    return set(json.loads(path.read_text(encoding="utf-8")))


def save_state(path: Path, done: set) -> None:
    path.write_text(json.dumps(sorted(done)), encoding="utf-8")


def iter_pdfs_in_subject_folder(subject_path: Path):
    """Yields (pdf_bytes, filename) for every PDF directly in this folder, or inside any
    zip file in this folder (each zip is extracted to a temp dir that's cleaned up after)."""
    for entry in sorted(subject_path.iterdir()):
        if entry.is_file() and entry.suffix.lower() == ".pdf":
            yield entry.read_bytes(), entry.name
        elif entry.is_file() and entry.suffix.lower() == ".zip":
            with tempfile.TemporaryDirectory() as tmp:
                with zipfile.ZipFile(entry) as zf:
                    zf.extractall(tmp)
                for pdf_path in sorted(Path(tmp).rglob("*.pdf")):
                    yield pdf_path.read_bytes(), pdf_path.name
        elif entry.is_dir():
            for pdf_path in sorted(entry.rglob("*.pdf")):
                yield pdf_path.read_bytes(), pdf_path.name


def ingest_file(
    client: httpx.Client, api_base: str, token: str, title: str, standard_id: str,
    subject_id: str, filename: str, content: bytes,
) -> dict:
    last_error = None
    for attempt in range(RETRIES + 1):
        try:
            resp = client.post(
                f"{api_base.rstrip('/')}/ingest/file",
                headers={"Authorization": f"Bearer {token}"},
                data={"title": title, "standard_id": standard_id, "subject_id": subject_id},
                files={"file": (filename, content, "application/pdf")},
                timeout=DEFAULT_TIMEOUT,
            )
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            last_error = exc
            if attempt < RETRIES:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed after {RETRIES + 1} attempts: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-root", required=True, help="Path to the Class_*/Subject/... folder tree")
    parser.add_argument("--api-base", default="http://localhost:8000")
    parser.add_argument("--token", help="A real admin/teacher access token. If omitted, --jwt-secret mints a local test one.")
    parser.add_argument("--jwt-secret", help="Secret matching the service's JWT_ACCESS_SECRET, used to mint a local test token.")
    parser.add_argument("--standard-mapping", help="JSON file: {\"Class_7\": \"<real classId>\", ...}")
    parser.add_argument("--subject-mapping", help="JSON file: {\"Science\": \"<real subjectId>\", ...}")
    parser.add_argument("--state-file", default="bulk_ingest_state.json")
    parser.add_argument("--dry-run", action="store_true", help="List what would be ingested without uploading")
    args = parser.parse_args()

    if not args.token and not args.jwt_secret:
        parser.error("Provide either --token (real token) or --jwt-secret (mint a local test one)")
    token = args.token or mint_test_token(args.jwt_secret)

    standard_mapping = load_mapping(args.standard_mapping)
    subject_mapping = load_mapping(args.subject_mapping)

    dataset_root = Path(args.dataset_root)
    if not dataset_root.is_dir():
        parser.error(f"Not a directory: {dataset_root}")

    state_path = Path(args.state_file)
    done = load_state(state_path)

    ingested, skipped, failed = 0, 0, 0

    with httpx.Client() as client:
        for class_dir in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
            standard_id = standard_mapping.get(class_dir.name, class_dir.name)

            for subject_dir in sorted(p for p in class_dir.iterdir() if p.is_dir()):
                subject_id = subject_mapping.get(subject_dir.name, subject_dir.name)

                for content, filename in iter_pdfs_in_subject_folder(subject_dir):
                    key = f"{standard_id}|{subject_id}|{filename}"
                    if key in done:
                        skipped += 1
                        continue

                    title = f"{class_dir.name} {subject_dir.name} - {Path(filename).stem}"
                    print(f"[{'DRY-RUN' if args.dry_run else 'INGEST'}] {standard_id} / {subject_id} / {filename}")

                    if args.dry_run:
                        continue

                    try:
                        result = ingest_file(client, args.api_base, token, title, standard_id, subject_id, filename, content)
                        print(f"  -> document_id={result['document_id']} chunks={result['chunks_created']}")
                        done.add(key)
                        save_state(state_path, done)
                        ingested += 1
                    except RuntimeError as exc:
                        print(f"  -> FAILED: {exc}", file=sys.stderr)
                        failed += 1

    print(f"\nDone. Ingested: {ingested}, skipped (already done): {skipped}, failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
