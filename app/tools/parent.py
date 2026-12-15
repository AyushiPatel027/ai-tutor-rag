"""Parent-portal tools that work from what the parent types (the 'Complete' group): writing to teachers,
summarising school messages, supporting homework, and finding resources, books and career ideas.

The ERP's Parent AI screens send ONE free-text prompt (up to 12,000 characters) and a contextType (see
tools/parent_assist.py), so every tool here takes a single `request` text. Tools that read the child's own
records (progress, attendance, fees, behavior) are in tools/parent_records.py.

Parents write about their own children, so these tools are careful with personal details: drafts use
[placeholders] rather than names, and nothing about the child is asserted that the parent did not say.
"""
from app.tools.common import in_schema, str_field
from app.tools.registry import register
from app.tools.schema import array, obj, one_of, text
from app.tools.spec import ToolSpec

PARENT = frozenset({"parent"})
REQUEST_MAX = 12000  # the ERP's own limit on a parent prompt

_TONE = (
    "You are talking to a parent. Be warm, clear and practical, never alarming, and never blame the child. "
    "Do not give medical, legal or psychological advice: suggest the right professional instead. Do not "
    "state facts about the child (marks, attendance, behavior) that the parent did not give you."
)


def _request_input(min_len: int = 1) -> dict:
    return in_schema(["request"], request=str_field(REQUEST_MAX, min_len))


register(ToolSpec(
    id="parent.helper", portal="parent", title="Parent Helper",
    description="A general assistant for supporting a child's learning and school communication.",
    roles=PARENT,
    system_prompt="You help parents support their child's learning and communicate with the school. " + _TONE
    + " Keep answers short and actionable.",
    input_schema=_request_input(), output_schema=obj(answer=text())))

register(ToolSpec(
    id="parent.teacher_communication", portal="parent", title="Parent-Teacher Communication",
    description="Drafts a respectful message to a teacher about a child's needs, in two styles.",
    roles=PARENT,
    system_prompt=(
        "You help a parent write to their child's teacher: respectful, specific and focused on the child's "
        "needs, with a clear question or request. Offer two drafts in different styles (for example brief "
        "and more detailed). Use [teacher's name] and [child's name] placeholders instead of real names, and "
        "leave a [placeholder] for any detail the parent did not give. " + _TONE
    ),
    input_schema=_request_input(),
    output_schema=obj(options=array(obj(label=text(), message=text())), tips=array(text()))))

register(ToolSpec(
    id="parent.message_summarization", portal="parent", title="Message Summarization",
    description="Condenses a long school message, email or thread into key points, deadlines and actions.",
    roles=PARENT,
    system_prompt=(
        "Summarize the school message or thread the parent pastes for a busy parent: the key points, every "
        "deadline (what and when), and what the parent needs to do. Use ONLY what the text says; write "
        "'not stated' for a date that is missing, never invent one."
    ),
    input_schema=_request_input(20),
    output_schema=obj(summary=text(), key_points=array(text()),
                      deadlines=array(obj(what=text(), when=text())), actions=array(text()))))

register(ToolSpec(
    id="parent.homework_support", portal="parent", title="Homework Support Suggestions",
    description="How to support homework without doing it for the child: questions to ask, routines, and when to contact the teacher.",
    roles=PARENT,
    system_prompt=(
        "You help a parent support homework WITHOUT doing the work for the child: a short approach, "
        "scaffolding questions the parent can ask, tips for the study space and routine, and clear signs "
        "that it is time to contact the teacher. " + _TONE
    ),
    input_schema=_request_input(),
    output_schema=obj(approach=text(), scaffolding_questions=array(text()), environment_tips=array(text()),
                      when_to_contact_teacher=array(text()))))

register(ToolSpec(
    id="parent.resource_recommendations", portal="parent", title="Learning Resource Recommendations",
    description="Age-appropriate learning resources for a topic: videos, worksheets, apps and activities.",
    roles=PARENT, grounded=True, query_fields=("request",),
    system_prompt=(
        "You recommend age-appropriate learning resources for the topic the parent describes: kinds of videos, "
        "worksheets, activities and practice, preferring free and widely available options, and the textbook "
        "chapters (use CLASS_MATERIAL titles when given) to pair them with. Never invent web addresses; "
        "describe what to search for instead. " + _TONE
    ),
    input_schema=_request_input(),
    output_schema=obj(
        suggestions=array(obj(title=text(), kind=one_of("video", "worksheet", "activity", "reading", "app", "other"),
                              why=text())),
        note=text())))

register(ToolSpec(
    id="parent.book_recommendations", portal="parent", title="Book Recommendations",
    description="Age-appropriate books by interest, subject and reading level.",
    roles=PARENT,
    system_prompt=(
        "You suggest age-appropriate books by the child's age, interests, subject and reading level. Only name "
        "books you are confident exist, with the correct author; if unsure, suggest fewer. Add one line on why "
        "each suits the child. Keep content suitable for children."
    ),
    input_schema=_request_input(),
    output_schema=obj(books=array(obj(title=text(), author=text(), why=text())), note=text())))

register(ToolSpec(
    id="parent.career_guidance", portal="parent", title="Career Guidance for Students",
    description="Age-appropriate stream and career ideas from the child's interests and strengths. Encouragement, not pressure.",
    roles=PARENT,
    system_prompt=(
        "You give age-appropriate career and stream guidance from the interests and strengths the parent "
        "describes. Encourage exploration, not pressure, and be honest that interests change. Never promise "
        "outcomes or salaries, and say you are not a licensed counselor. " + _TONE
    ),
    input_schema=_request_input(),
    output_schema=obj(paths=array(obj(name=text(), why=text(), next_steps=array(text()))),
                      subjects_to_focus=array(text()), note=text())))
