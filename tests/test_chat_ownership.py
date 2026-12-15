"""A chat session may only be continued by the student who created it, in the same school."""
import uuid

import pytest

from app.db.models import ChatSession
from app.services import chat_service


class _Result:
    def scalars(self):
        return self

    def all(self):
        return []


class StubDB:
    def __init__(self, existing: ChatSession) -> None:
        self.existing = existing
        self.added: list = []

    async def get(self, model, key):
        return self.existing

    def add(self, obj):
        self.added.append(obj)

    async def flush(self):
        pass

    async def execute(self, stmt):
        return _Result()

    async def commit(self):
        pass


@pytest.fixture(autouse=True)
def stub_services(monkeypatch):
    async def fake_normalize(question, medium, llm):
        return question

    async def no_cache(*a, **k):
        return None

    async def fake_agent(*a, **k):
        return {"answer": "ok", "citations": []}

    async def noop(*a, **k):
        return None

    monkeypatch.setattr(chat_service, "get_llm_provider", lambda: object())
    monkeypatch.setattr(chat_service, "normalize_question", fake_normalize)
    monkeypatch.setattr(chat_service, "find_cached_answer", no_cache)
    monkeypatch.setattr(chat_service, "run_agent", fake_agent)
    monkeypatch.setattr(chat_service, "store_answer", noop)


def _existing(student_id="stu-1", school_id="school-a"):
    return ChatSession(
        id=uuid.uuid4(), student_id=student_id, school_id=school_id,
        standard_id="std-10", subject_id=None, medium="english",
    )


async def _ask(db, student_id, school_id="school-a"):
    return await chat_service.ask_question(
        db=db, school_id=school_id, student_id=student_id, standard_id="std-10",
        subject_id=None, medium="english", question="q", session_id=uuid.uuid4(),
    )


def _new_sessions(db):
    return [o for o in db.added if isinstance(o, ChatSession)]


async def test_same_student_continues_session():
    db = StubDB(_existing())
    await _ask(db, "stu-1")
    assert _new_sessions(db) == []


async def test_other_student_in_same_school_gets_a_new_session():
    db = StubDB(_existing(student_id="stu-1"))
    await _ask(db, "stu-2")
    assert len(_new_sessions(db)) == 1


async def test_other_school_gets_a_new_session():
    db = StubDB(_existing(school_id="school-a"))
    await _ask(db, "stu-1", school_id="school-b")
    assert len(_new_sessions(db)) == 1
