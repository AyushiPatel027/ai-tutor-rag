"""Turns a tool's structured output into readable Markdown for chat-style screens.

The app's AI screens are chat pages that show one text reply, while the tools return structured
JSON (so other screens can draw tables, quizzes and charts). Both are returned; this builds the
text. Output keys are rendered in the tool's schema order, so the layout does not depend on the
order the model happened to use.
"""
from typing import Any

_LETTERS = "abcdefghijklmnopqrstuvwxyz"


def _title(key: str) -> str:
    return key.replace("_", " ").strip().capitalize()


def _is_scalar(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool)) or value is None


def _lines(value: Any, depth: int = 0) -> list[str]:
    """Generic rendering: scalars as text, lists as bullets, objects as bold-labelled fields."""
    pad = "  " * depth
    if _is_scalar(value):
        return [f"{pad}{value}"] if str(value).strip() else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if _is_scalar(item):
                if str(item).strip():
                    out.append(f"{pad}- {item}")
            else:
                inner = _lines(item, depth + 1)
                if inner:
                    out.append(f"{pad}- {inner[0].strip()}")
                    out.extend(inner[1:])
        return out
    out = []
    for key, item in value.items():
        if _is_scalar(item):
            if str(item).strip():
                out.append(f"{pad}**{_title(key)}:** {item}")
        else:
            inner = _lines(item, depth + 1)
            if inner:
                out.append(f"{pad}**{_title(key)}:**")
                out.extend(inner)
    return out


def _ordered(data: dict[str, Any], schema: dict[str, Any] | None) -> dict[str, Any]:
    if not schema or "properties" not in schema:
        return data
    keys = [k for k in schema["properties"] if k in data]
    return {**{k: data[k] for k in keys}, **{k: v for k, v in data.items() if k not in keys}}


def _quiz(data: dict[str, Any]) -> str:
    parts = []
    for i, q in enumerate(data.get("questions", []), start=1):
        options = q.get("options", [])
        parts.append(f"**Q{i}. {q.get('question', '')}**")
        parts.extend(f"{_LETTERS[j]}) {o}" for j, o in enumerate(options[:26]))
        idx = q.get("answer_index")
        if isinstance(idx, int) and 0 <= idx < len(options):
            parts.append(f"*Answer: {_LETTERS[idx]}) {options[idx]}*")
        if q.get("explanation"):
            parts.append(f"{q['explanation']}")
        parts.append("")
    return "\n".join(parts).strip()


def _questions(data: dict[str, Any]) -> str:
    parts = []
    for i, q in enumerate(data.get("questions", []), start=1):
        marks = q.get("marks")
        suffix = f" ({marks} mark{'s' if marks != 1 else ''})" if isinstance(marks, int) else ""
        parts.append(f"{i}. {q.get('question', '')}{suffix}")
        if q.get("hint"):
            parts.append(f"   *Hint: {q['hint']}*")
    return "\n".join(parts)


def _reminders(data: dict[str, Any]) -> str:
    items = data.get("reminders", [])
    if not items:
        return "No upcoming classes in this period."
    lines = [f"Reminders ({data.get('lead_minutes')} minutes before each class):"]
    for r in items:
        where = f", {r['room']}" if r.get("room") else ""
        day, start = r["start"].split("T")
        lines.append(f"- {day} {start[:5]} {r['subject']}{where} (remind at {r['remind_at'].split('T')[1][:5]})")
    return "\n".join(lines)


def _study_plan(data: dict[str, Any]) -> str:
    lines = []
    for day in data.get("plan", []):
        lines.append(f"**Day {day.get('day')}**")
        for s in day.get("sessions", []):
            lines.append(f"- {s.get('subject')}: {s.get('topic')} ({s.get('minutes')} min)")
    for heading, key in (("Assumptions", "assumptions"), ("Tips", "tips")):
        items = [i for i in data.get(key, []) if str(i).strip()]
        if items:
            lines += ["", f"**{heading}:**"] + [f"- {i}" for i in items]
    return "\n".join(lines)


def _answer_only(data: dict[str, Any]) -> str:
    return str(data.get("answer", "")).strip()


def _notes(data: dict[str, Any], *pairs: tuple[str, str]) -> list[str]:
    out: list[str] = []
    for key, heading in pairs:
        items = [i for i in data.get(key, []) if str(i).strip()]
        if items:
            out += ["", f"**{heading}:**"] + [f"- {i}" for i in items]
    return out


def _marks(n: Any) -> str:
    return f"{n} mark{'s' if n != 1 else ''}" if isinstance(n, int) else ""


def _teacher_quiz(data: dict[str, Any]) -> str:
    lines = [f"**{data['title']}**", ""] if data.get("title") else []
    for i, q in enumerate(data.get("questions", []), start=1):
        meta = ", ".join(x for x in (_marks(q.get("marks")), q.get("difficulty"), q.get("bloom")) if x)
        lines.append(f"**Q{i}.** {q.get('question', '')} *({meta})*")
        lines += [f"{_LETTERS[j]}) {o}" for j, o in enumerate((q.get("options") or [])[:26])]
        lines += [f"*Answer: {q.get('answer', '')}*", ""]
    lines.append(f"**Total marks:** {data.get('total_marks')}")
    return "\n".join(lines + _notes(data, ("rubric_notes", "Rubric notes"), ("assumptions", "Assumptions")))


def _teacher_questions(data: dict[str, Any]) -> str:
    lines = []
    for i, q in enumerate(data.get("questions", []), start=1):
        meta = ", ".join(x for x in (_marks(q.get("marks")), q.get("difficulty"), q.get("bloom")) if x)
        lines.append(f"{i}. {q.get('question', '')} *({meta})*")
        if q.get("expected_answer"):
            lines.append(f"   *Expected answer: {q['expected_answer']}*")
    return "\n".join(lines + _notes(data, ("assumptions", "Assumptions")))


def _paper(data: dict[str, Any]) -> str:
    lines = [f"**{data.get('title', 'Question paper')}**",
             f"Total marks: {data.get('total_marks')}   Duration: {data.get('duration_minutes')} minutes", ""]
    lines += [f"- {i}" for i in data.get("instructions", [])]
    for s in data.get("sections", []):
        lines += ["", f"**{s.get('name')}** ({_marks(s.get('marks'))})"]
        if s.get("instructions"):
            lines.append(f"*{s['instructions']}*")
        for q in s.get("questions", []):
            bloom = f", {q['bloom']}" if q.get("bloom") else ""
            lines.append(f"{q.get('number')}. {q.get('question')} [{_marks(q.get('marks'))}{bloom}]")
    if data.get("answer_key"):
        lines += ["", "**Answer key:**"] + [f"{a.get('number')}. {a.get('answer')}" for a in data["answer_key"]]
    return "\n".join(lines + _notes(data, ("blueprint_notes", "Blueprint notes"), ("assumptions", "Assumptions")))


def _grading(data: dict[str, Any]) -> str:
    lines = ["**Suggested marks (for the teacher to review):**"]
    for c in data.get("criteria", []):
        lines.append(f"- {c.get('criterion')}: {c.get('awarded_marks')}/{c.get('max_marks')} — {c.get('rationale')}")
    if data.get("criteria"):
        lines.append(f"**Total: {data.get('total_awarded')}/{data.get('total_max')}**")
    lines.append(f"Confidence: {data.get('confidence')}")
    if data.get("feedback_for_student"):
        lines += ["", f"**Draft feedback:** {data['feedback_for_student']}"]
    return "\n".join(lines + _notes(data, ("partial_credit_notes", "Partial credit"), ("notes", "Notes")))


def _messages(data: dict[str, Any]) -> str:
    labels = {"sms": "SMS", "app_notice": "App notice", "email": "Email"}
    parts = []
    for o in data.get("options", []):
        head = f"**{labels.get(o.get('channel'), o.get('channel'))}**"
        if o.get("subject"):
            head += f" — Subject: {o['subject']}"
        parts.append(f"{head}\n{o.get('body', '')}")
    return "\n\n".join(parts + ["\n".join(_notes(data, ("tone_notes", "Tone notes"))).strip()]).strip()


def _lesson_plan(data: dict[str, Any]) -> str:
    lines = [f"**{data.get('title', 'Lesson plan')}** ({data.get('duration_minutes')} minutes)"]
    for key, heading in (("objectives", "Objectives"), ("materials", "Materials")):
        if data.get(key):
            lines += ["", f"**{heading}:**"] + [f"- {i}" for i in data[key]]
    if data.get("hook"):
        lines += ["", f"**Hook:** {data['hook']}"]
    if data.get("activities"):
        lines += ["", "**Activities:**"]
        lines += [f"- {a.get('name')} ({a.get('minutes')} min): {a.get('description')}" for a in data["activities"]]
    diff = data.get("differentiation") or {}
    for key, heading in (("support", "Support"), ("extension", "Extension")):
        if diff.get(key):
            lines += ["", f"**{heading}:**"] + [f"- {i}" for i in diff[key]]
    if data.get("assessment"):
        lines += ["", "**Assessment:**"] + [f"- {i}" for i in data["assessment"]]
    if data.get("homework"):
        lines += ["", f"**Homework:** {data['homework']}"]
    return "\n".join(lines + _notes(data, ("assumptions", "Assumptions")))


def _task_priority(data: dict[str, Any]) -> str:
    if not data.get("tasks"):
        return "No open tasks."
    lines = [f"**Your open tasks, most urgent first** ({data.get('overdue')} overdue, {data.get('due_today')} due today):"]
    for t in data["tasks"]:
        due = f", due {t['due']}" if t.get("due") else ""
        lines.append(f"{t['rank']}. {t['title']} ({t['estimated_minutes']} min{due}): {t['rationale']}")
    return "\n".join(lines)


def _teacher_reminders(data: dict[str, Any]) -> str:
    items = data.get("reminders", [])
    if not items:
        return "No upcoming classes or tasks in this period."
    lines = [f"Reminders ({data.get('lead_minutes')} minutes before each class):"]
    for r in items:
        when = r["when"].replace("T", " ")[:16]
        extra = f" ({r['detail']})" if r.get("detail") else ""
        lines.append(f"- {r['kind'].capitalize()}: {r['title']} at {when}{extra}")
    return "\n".join(lines)


def _attendance_alerts(data: dict[str, Any]) -> str:
    labels = {"alert": "Alert", "watch": "Watch", "info": "Note"}
    lines = []
    if data.get("overall_rate") is not None:
        lines.append(f"**Attendance: {data['overall_rate']:.0f}%** over {data.get('days_recorded')} recorded days")
        if data.get("last_30_days_rate") is not None:
            lines.append(f"Last 30 days: {data['last_30_days_rate']:.0f}% ({data.get('absent_days_last_30')} days absent)")
        lines.append("")
    lines += [f"- **{labels.get(a['level'], a['level'])}:** {a['message']}" for a in data.get("alerts", [])]
    return "\n".join(lines)


def _staff_flags(data: dict[str, Any]) -> str:
    """Staff alerts for the admin reply: counts by kind. The staff ids stay in `output`; the app joins names."""
    flagged = data.get("flagged", [])
    if not flagged:
        return "No staff members are flagged."
    kinds: dict[str, int] = {}
    for row in flagged:
        for f in row.get("flags", []):
            kinds[f["flag"]] = kinds.get(f["flag"], 0) + 1
    lines = [f"**{data.get('flagged_count', len(flagged))} of {data.get('staff')} staff members flagged:**"]
    lines += [f"- {n} with {kind.replace('_', ' ')}" for kind, n in sorted(kinds.items())]
    lines.append("Who they are is in `output` as staff ids: match them to names in the app.")
    return "\n".join(lines)


def _fee_exam_event_reminders(data: dict[str, Any]) -> str:
    items = data.get("items", [])
    if not items:
        return f"Nothing to remind you about in the next {data.get('horizon_days')} days."
    kinds = {"fee": "Fee", "exam": "Exam", "event": "Event"}
    lines = [f"**Coming up in the next {data.get('horizon_days')} days** ({data.get('fees_overdue')} overdue fee(s)):"]
    for i in items:
        detail = f" - {i['detail']}" if i.get("detail") else ""
        lines.append(f"- {kinds.get(i['kind'], i['kind'])}: {i['title']} on {i['when']}{detail} (remind from {i['remind_on']})")
    return "\n".join(lines)


_SPECIAL = {
    "student.quiz_generator": _quiz,
    "student.question_generator": _questions,
    "student.schedule_reminders": _reminders,
    "student.study_planner": _study_plan,
    "student.helper": _answer_only,
    "teacher.helper": _answer_only,
    "teacher.quiz_generator": _teacher_quiz,
    "teacher.question_generator": _teacher_questions,
    "teacher.question_paper_generator": _paper,
    "teacher.auto_grading": _grading,
    "teacher.message_generator": _messages,
    "teacher.lesson_plan": _lesson_plan,
    "teacher.task_prioritization": _task_priority,
    "admin.task_prioritization": _task_priority,
    "admin.teacher_attendance_pattern": _staff_flags,
    "admin.teacher_workload_alerts": _staff_flags,
    "teacher.schedule_reminders": _teacher_reminders,
    "parent.helper": _answer_only,
    "admin.helper": _answer_only,
    "admin.message_generator": _messages,
    "parent.attendance_alerts": _attendance_alerts,
    "parent.fee_exam_event_reminders": _fee_exam_event_reminders,
}


def render_markdown(tool_id: str, output: dict[str, Any], schema: dict[str, Any] | None = None) -> str:
    special = _SPECIAL.get(tool_id)
    if special is not None:
        text = special(output)
        if text:
            return text
    return "\n".join(_lines(_ordered(output, schema))).strip()
