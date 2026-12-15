"""HTTP-level checks: auth, role gating and error mapping. No database or real model."""
import pytest
from fastapi.testclient import TestClient

from app.api.deps import CurrentUser, get_current_user
from app.api.routes.tools import get_llm
from app.db.base import get_db
from app.main import app
from tests.conftest import FakeLLM


@pytest.fixture
def make_client():
    holder = {}

    def build(role="student", school_id="school-a", llm=None):
        app.dependency_overrides[get_current_user] = lambda: CurrentUser(
            student_id="stu-1", role=role, school_id=school_id
        )
        app.dependency_overrides[get_llm] = lambda: llm or FakeLLM()

        async def no_db():
            yield None

        app.dependency_overrides[get_db] = no_db
        holder["client"] = TestClient(app)
        return holder["client"]

    yield build
    app.dependency_overrides.clear()


def test_requires_auth():
    assert TestClient(app).post("/v1/tools/run", json={}).status_code in (401, 403)
    assert TestClient(app).get("/v1/tools").status_code in (401, 403)


def test_student_lists_only_student_tools(make_client):
    r = make_client().get("/v1/tools")
    assert r.status_code == 200
    ids = {t["id"] for t in r.json()}
    assert len(ids) == 16 and all(i.startswith("student.") for i in ids)
    assert all("input_schema" in t for t in r.json())


def test_parent_sees_only_parent_tools_never_student_ones(make_client):
    ids = {t["id"] for t in make_client(role="parent").get("/v1/tools").json()}
    assert ids and all(i.startswith("parent.") for i in ids)
    assert not [i for i in ids if i.startswith(("student.", "teacher."))]
    admin_ids = {t["id"] for t in make_client(role="schooladmin").get("/v1/tools").json()}
    assert admin_ids and all(i.startswith("admin.") for i in admin_ids)
    assert make_client(role="accountant").get("/v1/tools").json() == []  # not served by the admin tools


def test_run_ungrounded_tool(make_client):
    r = make_client().post(
        "/v1/tools/run", json={"tool_id": "student.helper", "input": {"message": "hello"}}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["output"] == {"answer": "text"} and body["grounded"] is False


def test_unknown_tool_404(make_client):
    r = make_client().post("/v1/tools/run", json={"tool_id": "nope", "input": {}})
    assert r.status_code == 404


def test_wrong_role_403(make_client):
    r = make_client(role="parent").post(
        "/v1/tools/run", json={"tool_id": "student.helper", "input": {"message": "hi"}}
    )
    assert r.status_code == 403


def test_missing_school_400(make_client):
    r = make_client(school_id=None).post(
        "/v1/tools/run", json={"tool_id": "student.helper", "input": {"message": "hi"}}
    )
    assert r.status_code == 400


def test_invalid_input_422(make_client):
    r = make_client().post("/v1/tools/run", json={"tool_id": "student.helper", "input": {}})
    assert r.status_code == 422


def test_bad_language_422(make_client):
    r = make_client().post(
        "/v1/tools/run",
        json={"tool_id": "student.helper", "input": {"message": "hi"}, "language": "fr"},
    )
    assert r.status_code == 422


def test_client_cannot_supply_school_id(make_client):
    # school_id is not a request field: it is ignored if sent, never trusted.
    client = make_client()
    r = client.post(
        "/v1/tools/run",
        json={"tool_id": "student.helper", "input": {"message": "hi"}, "school_id": "other-school"},
    )
    assert r.status_code == 200
