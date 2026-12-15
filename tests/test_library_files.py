"""Original PDFs: who may open which file. No database, no real files beyond a temp folder."""
import hashlib
import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.api.deps import CurrentUser, get_current_user
from app.api.routes import library
from app.config import settings
from app.db.base import get_db
from app.main import app

PDF = b"%PDF-1.4 test file"
SHA = hashlib.sha256(PDF).hexdigest()


@pytest.fixture
def lib(monkeypatch, tmp_path):
    (tmp_path / f"{SHA}.pdf").write_bytes(PDF)
    monkeypatch.setattr(settings, "library_files_dir", str(tmp_path))
    state = {"doc": SimpleNamespace(id=uuid.uuid4(), title="Class 10 Science: Acids & Bases", doc_type="textbook", source_sha256=SHA),
             "seen_schools": None, "role": "student"}

    async def fake_find(db, document_id, school_id):
        state["seen_schools"] = school_id
        return state["doc"]

    async def no_db():
        yield None

    monkeypatch.setattr(library, "_find_document", fake_find)
    app.dependency_overrides[get_db] = no_db
    app.dependency_overrides[get_current_user] = lambda: CurrentUser(student_id="u1", role=state["role"], school_id="school-a")
    yield TestClient(app), state
    app.dependency_overrides.clear()


def _get(client, doc_id=None):
    return client.get(f"/v1/library/documents/{doc_id or uuid.uuid4()}/file")


def test_a_student_can_open_a_textbook_pdf(lib):
    client, state = lib
    r = _get(client)
    assert r.status_code == 200 and r.content == PDF and r.headers["content-type"] == "application/pdf"
    assert "inline" in r.headers["content-disposition"] and "&" not in r.headers["content-disposition"]
    assert state["seen_schools"] == "school-a"  # the lookup is scoped to the caller's own school (plus the library)


def test_students_cannot_open_teacher_material_but_teachers_can(lib):
    client, state = lib
    state["doc"].doc_type = "previous_board_exam_papers"
    assert _get(client).status_code == 404
    state["role"] = "TEACHER"
    assert _get(client).status_code == 200


def test_a_document_that_is_not_visible_is_404(lib, monkeypatch):
    client, _ = lib

    async def none(db, document_id, school_id):
        return None

    monkeypatch.setattr(library, "_find_document", none)
    assert _get(client).status_code == 404


def test_a_document_without_an_uploaded_file_is_404_with_a_clear_message(lib):
    client, state = lib
    state["doc"].source_sha256 = "0" * 64
    r = _get(client)
    assert r.status_code == 404 and "not available" in r.json()["detail"]


def test_a_malformed_hash_never_reaches_the_filesystem():
    assert library.original_path("../../etc/passwd") is None
    assert library.original_path(None) is None
    assert library.original_path("A" * 64) is None  # upper case is not how hashes are stored


def test_a_token_without_a_school_is_refused(lib):
    client, _ = lib
    app.dependency_overrides[get_current_user] = lambda: CurrentUser(student_id="u1", role="student", school_id=None)
    assert _get(client).status_code == 400


def test_citations_carry_the_document_id_when_known():
    from app.api import assist_models
    import inspect

    fn = [f for n, f in inspect.getmembers(assist_models, inspect.isfunction) if "sources" in inspect.signature(f).parameters][0]
    out = fn([{"chunk_id": "c1", "document_title": "Book", "document_id": "d1"}, {"chunk_id": "c2", "document_title": "Other"}])
    assert out[0]["document_id"] == "d1" and "document_id" not in out[1]
