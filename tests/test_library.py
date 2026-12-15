"""S5: library loading -- manifest, page quality, extraction, artifacts, loader, shared-tenant
retrieval. No database, model, network or tesseract: OCR and embeddings are scripted fakes, and
PDFs are tiny ones generated on the fly."""
import csv
import importlib.util
import sys
from pathlib import Path

import fitz
import jwt
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql

from app.config import settings
from app.library import extract as ex
from app.library import loader
from app.library.manifest import LibraryEntry, load_manifest, parse_standards, select
from app.library.quality import assess_page, expected_script, script_letters
from app.main import app
from app.providers.embeddings import factory as emb_factory
from app.providers.embeddings.base import EmbeddingsProvider
from app.services import agent_tools, retrieval
from app.services.extraction import _determine_ocr_lang
from app.services.tenancy import readable_school_ids

GUJ = "આ એક ગુજરાતી પાઠ્યપુસ્તકનું પાનું છે જેમાં વિજ્ઞાનના પ્રકરણની માહિતી આપેલી છે અને વિદ્યાર્થીઓ તેને વાંચે છે"
DEV = "यह एक हिंदी पाठ्यपुस्तक का पृष्ठ है जिसमें विज्ञान के अध्याय की जानकारी दी गई है और छात्र इसे पढ़ते हैं"
ENG = "This is a page of an English textbook that describes how metals conduct heat and electricity."


def sql(stmt) -> str:
    return str(stmt.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))


# --- page quality ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "subject,medium,expected",
    [
        ("mathematics", "gujarati", "gujarati"),
        ("science", "hindi", "devanagari"),
        ("mathematics", "english", "latin"),
        ("english", "gujarati", "latin"),     # English book in a Gujarati-medium school
        ("gujarati", "english", "gujarati"),  # Gujarati book in an English-medium school
        ("hindi", "gujarati", "devanagari"),
        ("sanskrit", "english", "devanagari"),
    ],
)
def test_expected_script(subject, medium, expected):
    assert expected_script(subject, medium) == expected


def test_good_pages_pass():
    assert assess_page(GUJ, "gujarati") == (True, "ok")
    assert assess_page(DEV, "devanagari") == (True, "ok")
    assert assess_page(ENG, "latin") == (True, "ok")


def test_blank_and_tiny_pages_need_ocr():
    assert assess_page("", "gujarati") == (False, "no_text")
    assert assess_page("  12  \n", "latin") == (False, "no_text")


def test_legacy_font_garbage_is_rejected_for_an_indian_language_book():
    # A Gujarati book whose text layer decodes to Latin letters, the classic legacy-font failure.
    garbage = "Ak oYuh gk; rkjs foKku ds i`"
    assert assess_page(garbage * 4, "gujarati") == (False, "wrong_script")
    assert assess_page(garbage * 4, "devanagari") == (False, "wrong_script")


def test_the_same_latin_text_is_fine_for_an_english_book():
    assert assess_page(ENG, "latin") == (True, "ok")


def test_private_use_and_replacement_characters_are_bad_encoding():
    assert assess_page(ENG + "", "latin") == (False, "bad_encoding")
    assert assess_page("�" * 10 + ENG, "latin") == (False, "bad_encoding")


def test_a_few_latin_variables_do_not_condemn_a_gujarati_maths_page():
    page = GUJ + " x + y = 10 , a b c"
    assert assess_page(page, "gujarati") == (True, "ok")


def test_script_letters_counts():
    c = script_letters("abc " + GUJ)
    assert c["latin"] == 3 and c["gujarati"] > 20 and c["devanagari"] == 0


# --- manifest ---------------------------------------------------------------------------------

FIELDS = ["board", "medium", "standard", "stream", "subject", "textbook", "edition_year", "chapter_no",
          "chapter_title_original", "doc_type", "diksha_textbook_id", "source_url", "sha256",
          "size_bytes", "pages", "has_text_layer", "local_path", "status"]


def _row(**over):
    base = dict(board="gseb", medium="gujarati", standard="std-10", stream="", subject="science",
                textbook="(NEW) Science Class X", edition_year="", chapter_no="1",
                chapter_title_original="1- Chemical reactions", doc_type="textbook",
                diksha_textbook_id="d", source_url="", sha256="AB" * 32, size_bytes="1", pages="12",
                has_text_layer="false", local_path="rag_corpus/gseb/ch1.pdf", status="present")
    return {**base, **over}


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "rag_corpus" / "gseb").mkdir(parents=True)
    for name in ("ch1.pdf", "ch2.pdf", "ch3.pdf"):
        (tmp_path / "rag_corpus" / "gseb" / name).write_bytes(b"%PDF-1.4")
    rows = [
        _row(),
        _row(local_path="rag_corpus\\gseb\\ch2.pdf", chapter_no="2", sha256="CD" * 32, standard="std-5"),
        _row(local_path="rag_corpus/gseb/ch3.pdf", sha256="EF" * 32, doc_type="lesson_plan", board="cbse",
             medium="english", standard="std-2", subject="mathematics"),
        _row(local_path="rag_corpus/gseb/missing.pdf", sha256="01" * 32),   # file not on disk
        _row(standard="std-13", sha256="02" * 32),                          # bad standard
        _row(sha256=""),                                                    # no hash
        _row(doc_type="mystery", sha256="03" * 32),                         # unknown type
    ]
    manifest = tmp_path / "corpus_manifest.csv"
    with manifest.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return manifest, tmp_path


def test_manifest_keeps_good_rows_and_reports_bad_ones(corpus):
    manifest, root = corpus
    entries, problems = load_manifest(manifest, root)
    assert len(entries) == 3
    assert len(problems) == 4
    assert any("not found" in p for p in problems) and any("bad standard" in p for p in problems)
    assert any("missing sha256" in p for p in problems) and any("unknown doc_type" in p for p in problems)


def test_entry_ids_title_and_storage_key(corpus):
    manifest, root = corpus
    entry = next(e for e in load_manifest(manifest, root)[0] if e.chapter_no == 1)
    assert entry.standard_id == "std-10-gseb"
    assert entry.subject_id == "science" and entry.medium == "gujarati" and entry.board == "gseb"
    assert entry.sha256 == "ab" * 32  # normalised to lowercase
    assert entry.title == "Science Class X — Chemical reactions"  # "(NEW)" and the "1-" prefix removed
    assert entry.storage_key == f"library/pdf/gseb/gujarati/std-10/science/{'ab' * 6}-ch1.pdf"
    assert entry.has_text_layer is False and entry.pages == 12


@pytest.mark.parametrize(
    "raw,clean",
    [
        ("1- Chemical reactions", "Chemical reactions"),
        ("Chapter 3: Metals", "Metals"),
        ("પ્રકરણ 12. વિદ્યુત", "વિદ્યુત"),
        ("પ્રકરણ ૩. દ્વિચલ સુરેખ સમીકરણયુગ્મ", "દ્વિચલ સુરેખ સમીકરણયુગ્મ"),
        ("પ્રકરણ 1 - ભારતનો વારસો", "ભારતનો વારસો"),
        ("अध्याय 4. प्रकाश", "प्रकाश"),
        ("The Fun They Had", "The Fun They Had"),
        ("12", "12"),  # nothing left after the number: keep the original
    ],
)
def test_clean_chapter_name(raw, clean):
    from app.library.manifest import clean_chapter_name

    assert clean_chapter_name(raw) == clean


def test_windows_style_paths_in_the_manifest_resolve(corpus):
    manifest, root = corpus
    entries, _ = load_manifest(manifest, root)
    assert any(e.path.name == "ch2.pdf" for e in entries)


def test_select_defaults_to_textbooks_and_orders_lowest_standard_first(corpus):
    manifest, root = corpus
    entries, _ = load_manifest(manifest, root)
    chosen = select(entries)
    assert [e.standard for e in chosen] == [5, 10] and all(e.doc_type == "textbook" for e in chosen)
    assert [e.doc_type for e in select(entries, doc_types={"lesson_plan"})] == ["lesson_plan"]
    assert select(entries, boards={"cbse"}, doc_types={"lesson_plan"})[0].medium == "english"
    assert select(entries, standards={10})[0].standard == 10
    assert select(entries, mediums={"hindi"}) == []
    assert select(entries, subjects={"science"}, standards={5, 10}) == chosen


def test_parse_standards():
    assert parse_standards(None) is None and parse_standards("") is None
    assert parse_standards("1-3,7") == {1, 2, 3, 7}
    assert parse_standards(" 11 , 12 ") == {11, 12}
    for bad in ("0", "13", "1-13"):
        with pytest.raises(ValueError):
            parse_standards(bad)


# --- extraction --------------------------------------------------------------------------------


def _pdf(path: Path, pages: list[str]) -> Path:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


class RecordingOcr:
    def __init__(self, reply: str = GUJ) -> None:
        self.reply, self.calls = reply, []

    def __call__(self, image, lang):
        self.calls.append(lang)
        return self.reply


def test_text_layer_is_used_when_it_is_good_and_ocr_only_when_it_is_not(tmp_path):
    pdf = _pdf(tmp_path / "book.pdf", [ENG, "", ENG])  # middle page is blank, like a scan
    ocr = RecordingOcr(reply=ENG + " scanned")
    doc = ex.extract_pdf(pdf, "science", "english", sha256="s", ocr=ocr)
    assert [p.method for p in doc.pages] == ["text_layer", "ocr", "text_layer"]
    assert doc.pages[1].reason == "no_text" and doc.pages[0].reason == "ok"
    assert len(ocr.calls) == 1  # only the blank page paid for OCR
    stats = doc.stats()
    assert (stats["pages"], stats["text_layer_pages"], stats["ocr_pages"]) == (3, 2, 1)
    assert stats["ocr_reasons"] == {"no_text": 1}
    assert doc.text.count("scanned") == 1


def test_a_wrong_script_text_layer_is_replaced_by_ocr(tmp_path):
    # Gujarati textbook whose text layer is Latin garbage: must not be trusted.
    pdf = _pdf(tmp_path / "guj.pdf", ["Ak oYuh gk; rkjs foKku ds i` " * 3])
    ocr = RecordingOcr(reply=GUJ)
    doc = ex.extract_pdf(pdf, "gujarati", "english", ocr=ocr)
    assert doc.pages[0].method == "ocr" and doc.pages[0].reason == "wrong_script"
    assert doc.pages[0].text == GUJ


def test_ocr_language_follows_subject_then_medium(tmp_path):
    pdf = _pdf(tmp_path / "b.pdf", [""])
    for subject, medium, lang in [("mathematics", "gujarati", "guj+eng"), ("gujarati", "english", "guj+eng"),
                                  ("hindi", "english", "hin+eng"), ("science", "hindi", "hin+eng"),
                                  ("science", "english", "eng")]:
        ocr = RecordingOcr()
        ex.extract_pdf(pdf, subject, medium, ocr=ocr)
        assert ocr.calls == [lang]


def test_hindi_medium_books_are_ocrd_as_hindi():
    assert _determine_ocr_lang("mathematics", "hindi") == "hin+eng"
    assert _determine_ocr_lang("mathematics", "gujarati") == "guj+eng"  # unchanged
    assert _determine_ocr_lang("mathematics", "english") == "eng"       # unchanged
    assert _determine_ocr_lang("gujarati", "hindi") == "guj+eng"        # subject still wins


def test_an_empty_ocr_result_is_recorded_as_an_empty_page_not_text(tmp_path):
    doc = ex.extract_pdf(_pdf(tmp_path / "b.pdf", [""]), "science", "english", ocr=RecordingOcr(reply=" \n "))
    assert doc.pages[0].method == "empty" and doc.pages[0].text == "" and doc.text == ""


def test_nul_characters_are_stripped():
    assert ex._clean("ab\x00c  \n") == "abc"


def test_artifact_round_trip_is_atomic_and_versioned(tmp_path):
    doc = ex.ExtractedDoc("abc", "eng", "latin", [ex.PageText(1, ENG, "text_layer", "ok")])
    path = ex.save_artifact(tmp_path, doc)
    assert path == ex.artifact_path(tmp_path, "abc") and path.is_file()
    assert not list(path.parent.glob("*.part"))
    loaded = ex.load_artifact(tmp_path, "abc")
    assert loaded is not None and loaded.pages[0].text == ENG and loaded.ocr_lang == "eng"
    assert ex.load_artifact(tmp_path, "nope") is None
    path.write_text('{"version": 999}', encoding="utf-8")
    assert ex.load_artifact(tmp_path, "abc") is None


def test_worker_extracts_skips_and_never_raises(tmp_path, monkeypatch):
    pdf = _pdf(tmp_path / "b.pdf", [ENG])
    work = tmp_path / "work"
    job = (str(pdf), "science", "english", "sha1", str(work))
    first = ex.extract_to_artifact(job)
    assert first["skipped"] is False and first["text_layer_pages"] == 1
    assert ex.extract_to_artifact(job) == {"sha256": "sha1", "path": str(pdf), "skipped": True}
    bad = ex.extract_to_artifact((str(tmp_path / "nope.pdf"), "science", "english", "sha2", str(work)))
    assert "error" in bad and ex.load_artifact(work, "sha2") is None


# --- loader ------------------------------------------------------------------------------------


class FakeEmbeddings(EmbeddingsProvider):
    def __init__(self, dim: int | None = None, short: bool = False) -> None:
        self.dim, self.short, self.batches = dim or settings.embedding_dim, short, []

    async def embed(self, texts):
        self.batches.append(len(texts))
        n = len(texts) - 1 if self.short else len(texts)
        return [[0.1] * self.dim for _ in range(n)]


class FakeStorage:
    def __init__(self) -> None:
        self.uploads = []

    async def upload(self, key, content, content_type=None):
        self.uploads.append((key, content, content_type))
        return key


class StubDB:
    def __init__(self) -> None:
        self.added, self.committed, self.rolled_back = [], 0, 0

    def add(self, obj):
        self.added.append(obj)

    async def flush(self):
        for obj in self.added:
            if getattr(obj, "id", None) is None and obj.__class__.__name__ == "Document":
                import uuid
                obj.id = uuid.uuid4()

    async def commit(self):
        self.committed += 1

    async def rollback(self):
        self.rolled_back += 1


def _entry(tmp_path, **over) -> LibraryEntry:
    path = tmp_path / "ch1.pdf"
    path.write_bytes(b"%PDF-fake")
    base = dict(board="gseb", medium="gujarati", standard=10, stream="", subject="science",
                textbook="(NEW) Science", chapter_no=1, chapter_title="1- Reactions", doc_type="textbook",
                sha256="ab" * 32, pages=2, has_text_layer=False, path=path)
    return LibraryEntry(**{**base, **over})


def _extracted(text: str = "word " * 400) -> ex.ExtractedDoc:
    return ex.ExtractedDoc("ab" * 32, "guj+eng", "gujarati", [ex.PageText(1, text, "ocr", "no_text")])


@pytest.fixture
def not_loaded(monkeypatch):
    async def no(db, school, sha, *scope):
        return False

    monkeypatch.setattr(loader, "is_loaded", no)


async def test_load_writes_a_document_and_tagged_chunks(tmp_path, not_loaded):
    db, emb, storage = StubDB(), FakeEmbeddings(), FakeStorage()
    entry = _entry(tmp_path)
    result = await loader.load_document(db, emb, entry, _extracted(), school_id="__library__",
                                        embedding_model="m:1", storage=storage)
    assert result["status"] == "loaded" and result["chunks"] > 1 and db.committed == 1
    document, *chunks = db.added
    assert (document.title, document.school_id, document.standard_id) == ("Science — Reactions", "__library__", "std-10-gseb")
    assert (document.subject_id, document.medium, document.board, document.doc_type) == ("science", "gujarati", "gseb", "textbook")
    assert document.source_sha256 == "ab" * 32 and document.embedding_model == "m:1"
    assert document.storage_key == entry.storage_key and storage.uploads[0][0] == entry.storage_key
    assert storage.uploads[0][1] == b"%PDF-fake" and storage.uploads[0][2] == "application/pdf"
    assert len(chunks) == result["chunks"]
    assert all(c.school_id == "__library__" and c.doc_type == "textbook" and c.medium == "gujarati" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


async def test_load_without_storage_keeps_no_pdf_reference(tmp_path, not_loaded):
    db = StubDB()
    await loader.load_document(db, FakeEmbeddings(), _entry(tmp_path), _extracted(), school_id="s", embedding_model="m")
    assert db.added[0].storage_key is None


async def test_already_loaded_files_are_skipped_without_embedding(tmp_path, monkeypatch):
    async def yes(db, school, sha, *scope):
        return True

    monkeypatch.setattr(loader, "is_loaded", yes)
    db, emb = StubDB(), FakeEmbeddings()
    result = await loader.load_document(db, emb, _entry(tmp_path), _extracted(), school_id="s", embedding_model="m")
    assert result == {"status": "skipped", "chunks": 0} and emb.batches == [] and db.added == []


async def test_replace_deletes_then_reloads(tmp_path, monkeypatch):
    deleted = []

    async def yes(db, school, sha, *scope):
        return True

    async def delete(db, school, sha, *scope):
        deleted.append((school, sha))

    monkeypatch.setattr(loader, "is_loaded", yes)
    monkeypatch.setattr(loader, "delete_loaded", delete)
    result = await loader.load_document(StubDB(), FakeEmbeddings(), _entry(tmp_path), _extracted(),
                                        school_id="s", embedding_model="m", replace=True)
    assert result["status"] == "loaded" and deleted == [("s", "ab" * 32)]


async def test_a_document_with_no_text_is_reported_not_stored(tmp_path, not_loaded):
    db, storage = StubDB(), FakeStorage()
    result = await loader.load_document(db, FakeEmbeddings(), _entry(tmp_path), _extracted("  "),
                                        school_id="s", embedding_model="m", storage=storage)
    assert result["status"] == "no_text" and db.added == [] and storage.uploads == []


async def test_embeddings_are_sent_in_batches(tmp_path, not_loaded):
    emb = FakeEmbeddings()
    result = await loader.load_document(StubDB(), emb, _entry(tmp_path), _extracted("word " * 20000),
                                        school_id="s", embedding_model="m")
    assert sum(emb.batches) == result["chunks"] and max(emb.batches) <= loader.EMBED_BATCH and len(emb.batches) >= 2


async def test_wrong_embedding_dimension_is_refused_before_anything_is_written(tmp_path, not_loaded):
    db, storage = StubDB(), FakeStorage()
    with pytest.raises(ValueError, match="dimensions"):
        await loader.load_document(db, FakeEmbeddings(dim=settings.embedding_dim + 1), _entry(tmp_path),
                                   _extracted(), school_id="s", embedding_model="m", storage=storage)
    assert db.added == [] and storage.uploads == []


async def test_a_provider_returning_too_few_vectors_is_refused(tmp_path, not_loaded):
    with pytest.raises(ValueError, match="vectors"):
        await loader.load_document(StubDB(), FakeEmbeddings(short=True), _entry(tmp_path), _extracted(),
                                   school_id="s", embedding_model="m")


async def test_database_failure_rolls_back_and_raises(tmp_path, not_loaded):
    class Exploding(StubDB):
        async def commit(self):
            raise RuntimeError("db down")

    db = Exploding()
    with pytest.raises(RuntimeError):
        await loader.load_document(db, FakeEmbeddings(), _entry(tmp_path), _extracted(), school_id="s", embedding_model="m")
    assert db.rolled_back == 1


class _Rows:
    def __init__(self, rows):
        self.rows = rows

    def all(self):
        return self.rows


class ModelDB:
    def __init__(self, models):
        self.models = models

    async def execute(self, stmt):
        return _Rows([(m,) for m in self.models])


async def test_mixing_embedding_models_is_refused():
    with pytest.raises(loader.EmbeddingModelMismatch, match="Mixing models"):
        await loader.check_embedding_consistency(ModelDB(["openai:x:1536"]), "__library__", "st:y:384")


async def test_same_model_unknown_model_and_empty_tenant_are_fine():
    await loader.check_embedding_consistency(ModelDB(["m"]), "t", "m")
    await loader.check_embedding_consistency(ModelDB([None]), "t", "m")  # rows from before 0007
    await loader.check_embedding_consistency(ModelDB([]), "t", "m")


def test_embedding_model_name_identifies_provider_model_and_dimension(monkeypatch):
    monkeypatch.setattr(settings, "embeddings_provider", "openai")
    monkeypatch.setattr(settings, "openai_embedding_model", "text-embedding-3-small")
    monkeypatch.setattr(settings, "embedding_dim", 1536)
    assert emb_factory.embedding_model_name() == "openai:text-embedding-3-small:1536"


# --- shared-tenant retrieval ---------------------------------------------------------------------


class _Fetched:
    def __init__(self, rows):
        self.rows = rows

    def all(self):
        return self.rows


class CaptureDB:
    def __init__(self, rows=()):
        self.statements, self.rows = [], list(rows)

    async def execute(self, stmt):
        self.statements.append(stmt)
        return _Fetched(self.rows)


@pytest.fixture
def fake_embedder(monkeypatch):
    class E(EmbeddingsProvider):
        async def embed(self, texts):
            return [[0.0] * settings.embedding_dim for _ in texts]

    monkeypatch.setattr(retrieval, "get_embeddings_provider", lambda: E())


def test_readable_school_ids(monkeypatch):
    assert readable_school_ids("school-a") == ["school-a", "__library__"]
    assert readable_school_ids("__library__") == ["__library__"]
    monkeypatch.setattr(settings, "library_school_id", "")
    assert readable_school_ids("school-a") == ["school-a"]


async def test_retrieval_reads_own_school_and_library_textbooks_only(fake_embedder):
    db = CaptureDB()
    await retrieval.retrieve_chunks(db, "q", "school-a", "std-10-gseb", "science", "gujarati")
    text = sql(db.statements[0])
    assert "school_id IN ('school-a', '__library__')" in text
    assert "doc_type IN ('textbook')" in text
    assert "standard_id = 'std-10-gseb'" in text and "medium = 'gujarati'" in text and "subject_id = 'science'" in text
    assert "'school-b'" not in text


async def test_retrieval_can_ask_for_teacher_resources_explicitly(fake_embedder):
    db = CaptureDB()
    await retrieval.retrieve_chunks(db, "q", "s", "std-10-gseb", None, "english",
                                    doc_types=("lesson_plan", "marking_scheme_rubric"))
    assert "doc_type IN ('lesson_plan', 'marking_scheme_rubric')" in sql(db.statements[0])


async def test_retrieval_without_a_library_tenant_is_single_school(fake_embedder, monkeypatch):
    monkeypatch.setattr(settings, "library_school_id", "")
    db = CaptureDB()
    await retrieval.retrieve_chunks(db, "q", "school-a", "std-10", None, "english")
    assert "school_id IN ('school-a')" in sql(db.statements[0])


async def test_retrieval_distance_cutoff(fake_embedder, monkeypatch):
    class Chunk:
        def __init__(self, i):
            self.id, self.content, self.document_id = i, f"c{i}", f"d{i}"

    rows = [(Chunk(1), "T", 0.10), (Chunk(2), "T", 0.40), (Chunk(3), "T", 0.90)]
    out = await retrieval.retrieve_chunks(CaptureDB(rows), "q", "s", "std", None, "english", max_distance=0.5)
    assert [c["chunk_id"] for c in out] == ["1", "2"] and out[0]["distance"] == 0.10
    monkeypatch.setattr(settings, "retrieval_max_distance", 0.2)
    out = await retrieval.retrieve_chunks(CaptureDB(rows), "q", "s", "std", None, "english")
    assert [c["chunk_id"] for c in out] == ["1"]
    monkeypatch.setattr(settings, "retrieval_max_distance", None)
    assert len(await retrieval.retrieve_chunks(CaptureDB(rows), "q", "s", "std", None, "english")) == 3


async def test_list_chapters_includes_the_library_and_only_textbooks():
    db = CaptureDB(rows=[("Science — Reactions",)])
    titles = await agent_tools.list_chapters(db, "school-a", "std-10-gseb", "science", "gujarati")
    text = sql(db.statements[0])
    assert titles == ["Science — Reactions"]
    assert "school_id IN ('school-a', '__library__')" in text and "doc_type = 'textbook'" in text


def test_a_token_claiming_the_library_tenant_is_rejected():
    token = jwt.encode({"sub": "u", "role": "admin", "schoolId": "__library__"},
                       settings.jwt_access_secret, algorithm=settings.jwt_algorithm)
    r = TestClient(app).get("/v1/tools", headers={"Authorization": f"Bearer {token}"})
    assert r.status_code == 401
    ok = jwt.encode({"sub": "u", "role": "student", "schoolId": "school-a"},
                    settings.jwt_access_secret, algorithm=settings.jwt_algorithm)
    assert TestClient(app).get("/v1/tools", headers={"Authorization": f"Bearer {ok}"}).status_code == 200


# --- CLI ----------------------------------------------------------------------------------------


def _cli():
    spec = importlib.util.spec_from_file_location(
        "library_load_cli", Path(__file__).resolve().parent.parent / "scripts" / "library_load.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["library_load_cli"] = module
    spec.loader.exec_module(module)
    return module


def test_plan_reports_files_pages_and_ocr_estimate(corpus, tmp_path, capsys):
    manifest, root = corpus
    cli = _cli()
    args = cli.argparse.Namespace(manifest=str(manifest), root=str(root), workdir=str(tmp_path / "w"),
                                  boards=None, mediums=None, standards=None, subjects=None,
                                  doc_types="textbook", limit=None, workers=2)
    cli.cmd_plan(args)
    out = capsys.readouterr().out
    assert "files selected: 2   pages: 24" in out
    assert "still to extract: 2" in out and "no text layer): 24" in out
    assert "std-05" in out and "std-10" in out and out.index("std-05") < out.index("std-10")
    assert "4 manifest rows skipped" in out


def test_plan_counts_already_extracted_files(corpus, tmp_path, capsys):
    manifest, root = corpus
    work = tmp_path / "w"
    ex.save_artifact(work, ex.ExtractedDoc("ab" * 32, "eng", "latin", []))
    cli = _cli()
    cli.cmd_plan(cli.argparse.Namespace(manifest=str(manifest), root=str(root), workdir=str(work), boards=None,
                                        mediums=None, standards=None, subjects=None, doc_types="textbook",
                                        limit=None, workers=1))
    assert "already extracted (in " in capsys.readouterr().out


def test_extract_from_sidecar_uses_dataset_ocr_text(tmp_path):
    """Scanned books the dataset already OCR'd are read from its text file: no Tesseract, no rendering."""
    from app.library.extract import extract_from_sidecar, extract_to_artifact, load_artifact

    sidecar = tmp_path / "book.txt"
    sidecar.write_text("પહેલું પાનું " * 10 + "\f" + "બીજું પાનું " * 10 + "\f   \f" + "ચોથું પાનું " * 10, encoding="utf-8")

    doc = extract_from_sidecar(sidecar, "science", "gujarati", sha256="abc")
    assert [p.method for p in doc.pages] == ["ocr_sidecar", "ocr_sidecar", "empty", "ocr_sidecar"]
    assert "બીજું" in doc.text and "ત્રીજું" not in doc.text

    # the worker takes the sidecar from the 6th job field and never opens the (nonexistent) PDF
    result = extract_to_artifact((str(tmp_path / "missing.pdf"), "science", "gujarati", "abc", str(tmp_path), str(sidecar)))
    assert "error" not in result and result["pages"] == 4
    assert load_artifact(tmp_path, "abc").text == doc.text


# --- boundary-aware chunking -------------------------------------------------------------------------


def test_smart_chunks_start_and_end_at_sentence_boundaries():
    from app.services.chunking import chunk_text_smart

    sentence = "ઓહ્મનો નિયમ જણાવે છે કે પ્રવાહ વિદ્યુતસ્થિતિમાનના તફાવતના સમપ્રમાણમાં હોય છે."
    chunks = chunk_text_smart(" ".join([sentence] * 30), chunk_size=300, overlap=100)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)
    assert all(c.startswith("ઓહ્મનો") and c.endswith("છે.") for c in chunks)  # never cut mid-word


def test_smart_chunks_overlap_by_whole_sentences_and_cover_everything():
    from app.services.chunking import chunk_text_smart

    sentences = [f"Sentence number {i} is here." for i in range(40)]
    chunks = chunk_text_smart(" ".join(sentences), chunk_size=200, overlap=60)
    assert all(s in " ".join(chunks) for s in sentences)  # nothing lost
    # the first sentence of each later chunk was already the last one(s) of the previous chunk
    for before, after in zip(chunks, chunks[1:]):
        first = after.split(". ")[0].rstrip(".") + "."
        assert first in before


def test_smart_chunks_split_one_huge_sentence_at_words_and_join_pdf_line_wraps():
    from app.services.chunking import chunk_text_smart

    long_sentence = " ".join(f"word{i}" for i in range(200))  # no sentence end at all
    chunks = chunk_text_smart(long_sentence, chunk_size=100, overlap=20)
    assert all(len(c) <= 100 for c in chunks)
    assert " ".join(chunks).split() == long_sentence.split() or all(w.startswith("word") for c in chunks for w in c.split())

    wrapped = chunk_text_smart("first line of a\nsentence that wraps.\n\nNew paragraph here.", chunk_size=500)
    assert wrapped == ["first line of a sentence that wraps. New paragraph here."]


def test_smart_chunks_empty_and_devanagari_danda():
    from app.services.chunking import chunk_text_smart

    assert chunk_text_smart("  \n ") == []
    chunks = chunk_text_smart("यह पहला वाक्य है। यह दूसरा वाक्य है। यह तीसरा।", chunk_size=30, overlap=0)
    assert all(c.endswith("।") for c in chunks) and len(chunks) >= 2


async def test_the_same_pdf_in_another_medium_is_a_separate_copy(tmp_path, monkeypatch):
    """A book filed under two mediums must be loaded once per medium: the 'already loaded' check is
    keyed on the file hash AND standard/medium/subject, so loading the second filing is not skipped."""
    seen = []

    async def spy(db, school, sha, standard_id, medium, subject_id):
        seen.append((standard_id, medium, subject_id))
        return False

    monkeypatch.setattr(loader, "is_loaded", spy)
    await loader.load_document(StubDB(), FakeEmbeddings(), _entry(tmp_path), _extracted(), school_id="s", embedding_model="m")
    assert seen == [("std-10-gseb", "gujarati", "science")]


def test_same_copy_condition_includes_the_scope():
    cond = loader._same_copy("s", "ab" * 32, "std-10-cbse", "hindi", "english")
    text = " ".join(str(c) for c in cond)
    for column in ("school_id", "source_sha256", "standard_id", "medium", "subject_id"):
        assert column in text


class _CountingEmbeddings(FakeEmbeddings):
    """Pretends every text costs 10 tokens, like OpenAI's usage report."""

    async def embed(self, texts):
        self.tokens_used += 10 * len(texts)
        return await super().embed(texts)


async def test_embedding_cap_stops_before_the_next_batch(tmp_path, not_loaded):
    emb = _CountingEmbeddings()
    with pytest.raises(loader.EmbeddingBudgetExceeded):
        await loader.load_document(StubDB(), emb, _entry(tmp_path), _extracted("word " * 20000), school_id="s",
                                   embedding_model="m", max_embed_tokens=100)
    # whole batches only: the first batch is allowed, the second is refused
    assert emb.tokens_used == 10 * loader.EMBED_BATCH and len(emb.batches) == 1


async def test_no_cap_means_no_limit_and_tokens_are_counted(tmp_path, not_loaded):
    emb = _CountingEmbeddings()
    result = await loader.load_document(StubDB(), emb, _entry(tmp_path), _extracted("word " * 5000), school_id="s",
                                        embedding_model="m")
    assert result["status"] == "loaded" and emb.tokens_used == 10 * result["chunks"]


def test_openai_provider_adds_up_the_billed_tokens(monkeypatch):
    import asyncio
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")  # the client is replaced below; never called
    from types import SimpleNamespace

    from app.providers.embeddings.openai_provider import OpenAIEmbeddingsProvider

    provider = OpenAIEmbeddingsProvider()

    async def fake_create(model, input):
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.0]) for _ in input],
                               usage=SimpleNamespace(total_tokens=123))

    provider.client = SimpleNamespace(embeddings=SimpleNamespace(create=fake_create))
    asyncio.run(provider.embed(["a", "b"]))
    asyncio.run(provider.embed(["c"]))
    assert provider.tokens_used == 246
