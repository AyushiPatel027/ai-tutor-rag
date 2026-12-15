"""Engine tools that work only on what the caller sends, so they need no school records: plagiarism
similarity (Teacher) and room allocation (Admin and Teacher). Both are rules-only: no model is called.

The free-text screens send one `prompt`, so the builders below read it: submissions separated by a line of
`---`, or a JSON object with `rooms` and `sessions`. The structured endpoint takes the same data as proper
fields.
"""
import dataclasses
import json
import re

from app.analytics import engines as eng
from app.tools.admin import ADMIN
from app.tools.assist_routes import PromptError
from app.tools.common import in_schema, str_field
from app.tools.registry import register
from app.tools.schema import array, integer, number, obj, text
from app.tools.spec import ToolSpec

TEACHER = frozenset({"teacher"})
_TIME = {"type": "string", "pattern": r"^([01]\d|2[0-3]):[0-5]\d$"}
MAX_SUBMISSIONS = 40
MAX_SESSIONS = 300


# --- plagiarism -------------------------------------------------------------------------------------------------


async def _plagiarism(ctx, tool_input):
    labels = [s["label"] for s in tool_input["submissions"]]
    if len(set(labels)) != len(labels):
        _bad("Each submission needs its own label")
    return eng.similarity_report(tool_input["submissions"])


def _bad(message: str):
    from app.services.tool_runner import ToolError  # imported here: tool_runner imports the registry

    raise ToolError(422, message)


_SPLIT = re.compile(r"^\s*-{3,}\s*$", re.MULTILINE)


def build_plagiarism(prompt: str) -> dict:
    parts = [p.strip() for p in _SPLIT.split(prompt) if p.strip()]
    if len(parts) < 2:
        raise PromptError("Paste at least two submissions, separated by a line containing only ---")
    return {"submissions": [{"label": f"Submission {i}", "text": p} for i, p in enumerate(parts, start=1)]}


register(ToolSpec(
    id="teacher.plagiarism_check", portal="teacher", title="Plagiarism Detection",
    description="Compares pasted student submissions with each other and lists the pairs that share a lot of wording, "
                "with the shared passages. A signal to review, not proof. No AI model involved.",
    roles=TEACHER, compute=_plagiarism, uses_llm=False, needs_records=False, system_prompt="",
    input_schema=in_schema(["submissions"], submissions={
        "type": "array", "minItems": 2, "maxItems": MAX_SUBMISSIONS,
        "items": in_schema(["label", "text"], label=str_field(80), text=str_field(20000))}),
    output_schema=obj(
        submissions=integer(), compared=integer(), too_short_to_compare=array(text()), pairs_checked=integer(),
        flagged_pairs=integer(),
        pairs=array(obj(a=text(), b=text(), similarity=number(), level=text(), shared_passages=array(text()))),
        thresholds=obj(review_at=number(), high_at=number(), min_words=integer()), note=text())))


# --- room allocation -----------------------------------------------------------------------------------------------


async def _rooms(ctx, tool_input):
    names = [r["name"] for r in tool_input["rooms"]]
    if len(set(names)) != len(names):
        _bad("Each room needs its own name")
    for s in tool_input["sessions"]:
        if s["end"] <= s["start"]:  # "HH:MM" strings of the same width compare correctly
            _bad(f"Session '{s['label']}' must end after it starts")
    return eng.allocate_rooms(tool_input["rooms"], tool_input["sessions"])


def build_rooms(prompt: str) -> dict:
    try:
        data = json.loads(prompt)
    except ValueError:
        data = None
    if not isinstance(data, dict) or not isinstance(data.get("rooms"), list) or not isinstance(data.get("sessions"), list):
        raise PromptError('Send the rooms and sessions as JSON: {"rooms": [{"name": "R-101", "capacity": 40}], '
                          '"sessions": [{"label": "Class 8A maths", "students": 32, "day": "Monday", '
                          '"start": "09:00", "end": "09:45"}]}')
    return {"rooms": data["rooms"], "sessions": data["sessions"]}


ROOMS_INPUT = in_schema(
    ["rooms", "sessions"],
    rooms={"type": "array", "minItems": 1, "maxItems": 200,
           "items": in_schema(["name", "capacity"], name=str_field(60), capacity={"type": "integer", "minimum": 1, "maximum": 5000})},
    sessions={"type": "array", "minItems": 1, "maxItems": MAX_SESSIONS,
              "items": in_schema(["label", "students", "day", "start", "end"], label=str_field(120),
                                 students={"type": "integer", "minimum": 0, "maximum": 5000}, day=str_field(20),
                                 start=_TIME, end=_TIME)})

ROOMS_OUTPUT = obj(
    sessions=integer(), assigned=integer(), unassigned_count=integer(),
    assignments=array(obj(label=text(), room=text(), day=text(), start=text(), end=text(), students=integer(),
                          room_capacity=integer())),
    unassigned=array(obj(label=text(), reason=text())), rooms_used=integer(), rooms=integer(), method=text())

_ROOMS = register(ToolSpec(
    id="admin.room_allocation", portal="admin", title="Room Allocation",
    description="Gives each session the smallest free room that fits it, biggest sessions first, and lists what could not be "
                "placed and why. A greedy plan, not a proven optimum. No AI model involved.",
    roles=ADMIN, compute=_rooms, uses_llm=False, needs_records=False, system_prompt="",
    input_schema=ROOMS_INPUT, output_schema=ROOMS_OUTPUT))
register(dataclasses.replace(_ROOMS, id="teacher.room_allocation", portal="teacher", roles=TEACHER))
