"""Generate docs/AI_TUTOR.postman_collection.json: one ready-to-send request per Student contextType,
per tool, and per tutor mode, with sample bodies from app/tools/examples.py.

    python scripts/build_postman.py            # (re)generate
    python scripts/build_postman.py --check    # exit 1 if the file is out of date

Set the collection variables `base_url` and `token` (a JWT for the portal you test: student, teacher, parent or admin (role schooladmin); for local testing:
`python scripts/make_test_token.py --role student --school-id school-demo`).
"""
import json
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "docs" / "AI_TUTOR.postman_collection.json"


def _request(name: str, method: str, path: str, body: dict | None = None, description: str = "") -> dict:
    request: dict = {
        "method": method,
        "header": [{"key": "Content-Type", "value": "application/json"}] if body is not None else [],
        "url": {"raw": "{{base_url}}" + path, "host": ["{{base_url}}"], "path": [p for p in path.split("/") if p]},
    }
    if description:
        request["description"] = description
    if body is not None:
        request["body"] = {"mode": "raw", "raw": json.dumps(body, indent=2, ensure_ascii=False),
                           "options": {"raw": {"language": "json"}}}
    return {"name": name, "request": request}


def build() -> dict:
    from app.tools.examples import (
        ADMIN_EXAMPLES, ADMIN_PROMPTS, ASSIST_PROMPTS, PARENT_EXAMPLES, PARENT_PROMPTS, SAMPLE_SCOPE,
        TEACHER_EXAMPLES, TEACHER_PROMPTS, TOOL_EXAMPLES,
    )
    from app.tools.registry import list_tools
    from app.tools.student_assist import CONTEXT_ROUTES
    from app.tools.admin_assist import CONTEXT_ROUTES as ADMIN_ROUTES
    from app.tools.parent_assist import CONTEXT_ROUTES as PARENT_ROUTES
    from app.tools.teacher_assist import CONTEXT_ROUTES as TEACHER_ROUTES

    assist = []
    for ctx, route in CONTEXT_ROUTES.items():
        body = {"contextType": ctx, "prompt": ASSIST_PROMPTS[ctx]}
        if route.needs_class:
            body.update(SAMPLE_SCOPE)
        note = f"Answered by {route.kind} '{route.target}'."
        if route.needs_records:
            note += " Reads the student's own records; returns 503 until the ERP views are connected."
        assist.append(_request(ctx, "POST", "/v1/student/assist", body, note))

    tools = [_request("List my tools", "GET", "/v1/tools")]
    for spec in list_tools(portal="student"):
        body = {"tool_id": spec.id, "input": TOOL_EXAMPLES[spec.id], "language": "en"}
        if spec.grounded:
            body.update(SAMPLE_SCOPE)
        tools.append(_request(spec.id, "POST", "/v1/tools/run", body, spec.description))

    teacher_assist = []
    for ctx, route in TEACHER_ROUTES.items():
        body = {"contextType": ctx, "prompt": TEACHER_PROMPTS[ctx]}
        if route.needs_class:
            body.update(SAMPLE_SCOPE)
        note = f"Answered by tool '{route.target}'."
        if route.needs_records and route.kind == "tool":
            note += " Reads the teacher's own classes' records; returns 503 until the ERP views are connected."
        if route.kind == "pending":
            note = f"Not built yet ({route.target}): answers 503 so the ERP falls back to its own prompt."
        teacher_assist.append(_request(ctx, "POST", "/v1/teacher/assist", body, note))

    teacher_tools = [_request("List my tools (teacher token)", "GET", "/v1/tools")]
    for spec in list_tools(portal="teacher"):
        body = {"tool_id": spec.id, "input": TEACHER_EXAMPLES[spec.id], "language": "en"}
        if spec.grounded:
            body.update(SAMPLE_SCOPE)
        teacher_tools.append(_request(spec.id, "POST", "/v1/tools/run", body, spec.description))

    parent_assist = []
    for ctx, route in PARENT_ROUTES.items():
        body = {"contextType": ctx, "prompt": PARENT_PROMPTS[ctx]}
        if route.needs_class:
            body.update(SAMPLE_SCOPE)
        note = f"Answered by tool '{route.target}'."
        if route.needs_records:
            note += (" Reads the child's own records (the primary child; add \"child_id\" to choose another); "
                     "returns 503 until the ERP views are connected.")
        parent_assist.append(_request(ctx, "POST", "/v1/parent/assist", body, note))

    parent_tools = [_request("List my tools (parent token)", "GET", "/v1/tools")]
    for spec in list_tools(portal="parent"):
        body = {"tool_id": spec.id, "input": PARENT_EXAMPLES[spec.id], "language": "en"}
        if spec.grounded:
            body.update(SAMPLE_SCOPE)
        parent_tools.append(_request(spec.id, "POST", "/v1/tools/run", body, spec.description))

    admin_assist = []
    for ctx, route in ADMIN_ROUTES.items():
        note = f"Answered by tool '{route.target}'."
        if route.kind == "pending":
            note = f"Not built yet (waiting for: {route.target}): answers 503 so the ERP falls back to its own prompt."
        admin_assist.append(_request(ctx, "POST", "/v1/admin/assist",
                                     {"contextType": ctx, "prompt": ADMIN_PROMPTS[ctx]}, note))

    admin_tools = [_request("List my tools (admin token)", "GET", "/v1/tools")]
    for spec in list_tools(portal="admin"):
        admin_tools.append(_request(spec.id, "POST", "/v1/tools/run",
                                    {"tool_id": spec.id, "input": ADMIN_EXAMPLES[spec.id], "language": "en"},
                                    spec.description))

    chat = [
        _request(f"Tutor: {mode}", "POST", "/chat",
                 {**SAMPLE_SCOPE, "question": ASSIST_PROMPTS[key], "mode": mode})
        for mode, key in (("doubt", "doubt_solver"), ("teaching_assistant", "teaching_assistant"),
                          ("exam_prep", "exam_preparation"))
    ]
    return {
        "info": {
            "name": "AI Tutor service",
            "description": "Generated by scripts/build_postman.py. Set `base_url` and `token` (a student JWT for the Student folders, a teacher JWT for the Teacher folders).",
            "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json",
        },
        "auth": {"type": "bearer", "bearer": [{"key": "token", "value": "{{token}}", "type": "string"}]},
        "variable": [{"key": "base_url", "value": "http://localhost:8000"}, {"key": "token", "value": ""}],
        "item": [
            {"name": "Health", "item": [_request("Health", "GET", "/health")]},
            {"name": "Student assist (what the app calls)", "item": assist},
            {"name": "Student tools (structured)", "item": tools},
            {"name": "Textbook tutor (/chat)", "item": chat},
            {"name": "Teacher assist (what the app calls)", "item": teacher_assist},
            {"name": "Teacher tools (structured)", "item": teacher_tools},
            {"name": "Parent assist (what the app calls)", "item": parent_assist},
            {"name": "Parent tools (structured)", "item": parent_tools},
            {"name": "Admin assist (what the app calls)", "item": admin_assist},
            {"name": "Admin tools (structured)", "item": admin_tools},
        ],
    }


def render() -> str:
    return json.dumps(build(), indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    text = render()
    if "--check" in sys.argv:
        current = OUT.read_text(encoding="utf-8") if OUT.is_file() else ""
        if current != text:
            print("docs/AI_TUTOR.postman_collection.json is out of date: run `python scripts/build_postman.py`")
            return 1
        print("postman collection is up to date")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
