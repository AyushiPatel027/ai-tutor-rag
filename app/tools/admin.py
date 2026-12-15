"""Admin-portal tools that work from what the administrator types (the 'Complete' group): official
communications, summaries and minutes, event planning, admission replies, reminder sequences and exam
paper review.

The ERP's Admin AI screens send ONE free-text prompt (up to 12,000 characters) and a contextType (see
tools/admin_assist.py), so every tool takes a single `request` text. Tools that read school-wide records
(results, attendance, staff, fees, tasks) are a separate step; see ADMIN_AI_PLAN.md.

Who may use them: roles `schooladmin` (the ERP's SCHOOLADMIN) and `admin` (local test tokens). The ERP routes
SUPERADMIN and ACCOUNTANT through the same screens; they are NOT included: a platform-wide superadmin has no
single school to scope to, and an accountant is limited to finance data in the ERP. Decide whether to extend
that (see the open questions in ADMIN_AI_PLAN.md).
"""
import dataclasses

from app.tools.common import in_schema, str_field
from app.tools.registry import register
from app.tools.schema import array, obj, one_of, text
from app.tools.spec import ToolSpec
from app.tools.teacher import EXAM_DIFFICULTY_SPEC

ADMIN = frozenset({"admin", "schooladmin"})
REQUEST_MAX = 12000  # the ERP's own limit on an admin prompt

_RULES = (
    "You are assisting a school administrator. Be practical, professional and safe. Use only the facts the "
    "administrator gave: leave a clear [placeholder] for anything missing (a date, a name, an amount), and never "
    "invent school policies, fees, dates or statistics. Do not give medical or legal advice. Never include a "
    "child's or a staff member's personal data that was not provided."
)


def _request_input(min_len: int = 1) -> dict:
    return in_schema(["request"], request=str_field(REQUEST_MAX, min_len))


def _tool(tool_id: str, title: str, description: str, prompt: str, schema_out: dict, min_len: int = 1) -> ToolSpec:
    return register(ToolSpec(
        id=tool_id, portal="admin", title=title, description=description, roles=ADMIN,
        system_prompt=prompt + " " + _RULES, input_schema=_request_input(min_len), output_schema=schema_out))


_tool("admin.helper", "Helper for Everything",
      "A general management assistant for school operations, strategy and leadership.",
      "You are an AI management assistant for school owners, principals and administrators. Help with operations, "
      "strategy and school leadership. Keep answers clear and actionable.",
      obj(answer=text()))

_tool("admin.communication_suggestions", "Communication Suggestions",
      "How to approach an official communication (notice, circular, announcement): tone, wording and drafts.",
      "You help draft or refine official school communications (notices, circulars, announcements) with a "
      "professional, clear and empathetic tone: the right approach, wording to use and avoid, and two draft "
      "options in different styles.",
      obj(approach=text(), tone_advice=array(text()), draft_options=array(obj(label=text(), message=text())),
          things_to_avoid=array(text()), follow_up=array(text())))

_tool("admin.message_generator", "Message Generator",
      "Ready-to-send messages for parents, staff or students (SMS, app notice, email), with a subject where relevant.",
      "You generate ready-to-send messages for parents, staff or students from the administrator's intent. Offer one "
      "version per suitable channel (SMS: short; app notice: a few lines; email: with a subject), in a "
      "school-appropriate tone.",
      obj(options=array(obj(channel=one_of("sms", "app_notice", "email"), subject=text(), body=text())),
          tone_notes=array(text())))

_tool("admin.message_summarization", "Message Summarization",
      "Condenses long threads, reports or documents into decisions needed, key facts and follow-ups.",
      "You summarize the long message thread, report or document the administrator pastes into executive bullet "
      "points: the decisions needed, the key facts, and the follow-ups with an owner and a due date. Use ONLY what "
      "the text says; write 'not stated' for a missing owner or date.",
      obj(summary=text(), decisions_needed=array(text()), key_facts=array(text()),
          follow_ups=array(obj(action=text(), owner=text(), due=text()))),
      min_len=20)

_tool("admin.meeting_notes", "Call / Meeting Note Maker",
      "Turns raw meeting or call notes into structured minutes: attendees, decisions, action items and owners.",
      "You turn the administrator's raw meeting or call notes into clean minutes: attendees, agenda, concerns, "
      "decisions, action items with an owner and due date, and the next follow-up. Use ONLY what the notes say; "
      "write 'not stated' for a missing owner or date.",
      obj(summary=text(), attendees=array(text()), agenda=array(text()), concerns=array(text()),
          decisions=array(text()), action_items=array(obj(action=text(), owner=text(), due=text())),
          next_follow_up=text()),
      min_len=20)

_tool("admin.content_summarizer", "Content Summarizer",
      "Executive summary of a long document, policy or report: key takeaways and risks.",
      "You summarize the long document, policy or report the administrator pastes into a clear executive summary "
      "with key takeaways and risks. Do not add anything that is not in the text.",
      obj(summary=text(), key_takeaways=array(text()), risks=array(text())), min_len=20)

_tool("admin.parent_communication", "Parent Communication Suggestions",
      "Professional, empathetic drafts for sensitive or routine messages to parents.",
      "You help an administrator write professional, empathetic communications to parents about a sensitive or "
      "routine matter: a short note on approach, two drafts in different styles, and what to avoid. Never assign "
      "blame to a child, and use [parent's name] and [child's name] placeholders rather than real names.",
      obj(approach=text(), options=array(obj(label=text(), message=text())), things_to_avoid=array(text())))

_tool("admin.event_planning", "Event Planning Suggestions",
      "A timeline, roles, logistics, budget considerations, announcements and risk checks for a school event.",
      "You help plan a school event with an implementation-focused plan: a timeline working back from the event "
      "date, roles and responsibilities, logistics and staffing, budget considerations (what to cost, without "
      "inventing amounts), announcements, risks with mitigations, and follow-up. Plan around [placeholders] for "
      "anything the administrator did not say.",
      obj(summary=text(), timeline=array(obj(when=text(), task=text())),
          roles=array(obj(role=text(), responsibilities=text())), logistics=array(text()),
          budget_considerations=array(text()), announcements=array(text()),
          risks=array(obj(risk=text(), mitigation=text())), follow_up=array(text())))

_tool("admin.admission_inquiry", "Admission Inquiry Assistant",
      "Helps reply to an admission inquiry: a warm reply, the typical process, and what to confirm before sending.",
      "You help an administrator reply to an admission inquiry: a warm, clear reply with next steps. Use the "
      "school's own requirements, fees and dates ONLY if the administrator gave them; otherwise describe the "
      "typical K-12 admission steps as 'typical' and list every school-specific detail (fees, documents, "
      "dates, eligibility) under `to_confirm` so it is checked against the school's policy before sending.",
      obj(reply_options=array(obj(label=text(), message=text())), typical_process=array(text()),
          to_confirm=array(text())))

_tool("admin.reminder_sequences", "Automated Reminders",
      "Drafts a reminder sequence for fees, meetings, deadlines or events: when, which channel, and the wording. Does not send anything.",
      "You draft smart reminder sequences for fees, meetings, deadlines and events: for each occasion, the steps "
      "(how long before, which channel: app, SMS or email) and the wording. Keep the tone respectful, and escalate "
      "gently. Nothing is sent: these are drafts for the administrator to schedule.",
      obj(sequences=array(obj(occasion=text(), steps=array(obj(when=text(), channel=one_of("app", "sms", "email"),
                                                                message=text())))),
          notes=array(text())))

# Same schema and prompt as the Teacher tool: reviewing a pasted exam paper is the same job.
register(dataclasses.replace(EXAM_DIFFICULTY_SPEC, id="admin.exam_difficulty_analyzer", portal="admin", roles=ADMIN))
