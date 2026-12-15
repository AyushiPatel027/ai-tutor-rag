"""Teacher-portal tools that work from what the teacher types (the 'Complete' group): lesson
planning, assessment writing and checking, and communication.

The ERP's Teacher AI screens send ONE free-text prompt (up to 8,000 characters) and a contextType
(see tools/teacher_assist.py), so every tool here takes a single `request` text. Anything the
teacher leaves out (grade, duration, number of questions) the model must assume sensibly and then
state in `assumptions`, rather than guess silently.

Tools that read school records (class marks, attendance, syllabus progress, timetables) are a
separate module (T2), and similarity/optimiser tools another (T3).
"""
from typing import Any

from app.tools.common import in_schema, str_field
from app.tools.registry import register
from app.tools.schema import array, boolean, integer, obj, one_of, text
from app.tools.spec import ToolSpec

TEACHER = frozenset({"teacher"})
REQUEST_MAX = 8000  # the ERP's own limit on a teacher prompt


def _request_input(min_len: int = 1) -> dict:
    return in_schema(["request"], request=str_field(REQUEST_MAX, min_len))


_ASSUME = (
    "If the request leaves out something you need (grade, duration, number of questions, marks), "
    "assume something sensible and list each assumption in `assumptions` (an empty list if none). "
    "Do not invent syllabus topics the teacher did not mention."
)
_BLOOM = one_of("remember", "understand", "apply", "analyze", "evaluate", "create")
_DIFFICULTY = one_of("easy", "medium", "hard")


# --- output safety nets ---------------------------------------------------------------------------


def _quiz_problem(data: dict[str, Any]) -> str | None:
    for i, q in enumerate(data["questions"], start=1):
        if q["type"] == "mcq" and len(q["options"]) < 2:
            return f"question {i} is multiple-choice but has fewer than 2 options"
        if q["marks"] < 0:
            return f"question {i} has negative marks"
    return None


def _quiz_totals(data: dict[str, Any]) -> dict[str, Any]:
    return {**data, "total_marks": sum(q["marks"] for q in data["questions"])}


def _paper_totals(data: dict[str, Any]) -> dict[str, Any]:
    sections = []
    for s in data["sections"]:
        sections.append({**s, "marks": sum(q["marks"] for q in s["questions"])})
    notes = list(data["blueprint_notes"])
    total = sum(s["marks"] for s in sections)
    if total != data["total_marks"]:
        notes.append(f"Total marks recalculated from the questions: {total} (the draft said {data['total_marks']}).")
    return {**data, "sections": sections, "total_marks": total, "blueprint_notes": notes}


def _grading_problem(data: dict[str, Any]) -> str | None:
    if any(c["max_marks"] < 0 or c["awarded_marks"] < 0 for c in data["criteria"]):
        return "negative marks in a criterion"
    return None


def _grading_final(data: dict[str, Any]) -> dict[str, Any]:
    """Marks are arithmetic, so code does it: clamp each award to its maximum, recompute the totals,
    and always require the teacher's review (a suggestion is never a mark)."""
    criteria, notes = [], list(data["notes"])
    for c in data["criteria"]:
        awarded = min(c["awarded_marks"], c["max_marks"])
        if awarded != c["awarded_marks"]:
            notes.append(f"'{c['criterion']}': award reduced to the maximum of {c['max_marks']}.")
        criteria.append({**c, "awarded_marks": awarded})
    return {
        **data,
        "criteria": criteria,
        "total_awarded": sum(c["awarded_marks"] for c in criteria),
        "total_max": sum(c["max_marks"] for c in criteria),
        "needs_teacher_review": True,
        "notes": notes,
    }


# --- planning and teaching -----------------------------------------------------------------------

register(
    ToolSpec(
        id="teacher.lesson_plan",
        portal="teacher",
        title="Lesson Plan Generator",
        description="Builds a classroom-ready lesson plan: objectives, hook, timed activities, differentiation, assessment.",
        roles=TEACHER,
        grounded=True,
        query_fields=("request",),
        doc_types=("textbook", "lesson_plan", "lesson_plan_resource"),
        system_prompt=(
            "You are an expert K-12 teaching coach. Produce a structured, classroom-ready lesson plan "
            "from the teacher's request: objectives, materials, a hook, timed activities (the minutes "
            "must add up to the lesson length), differentiation for learners who need support and for "
            "those who need extension, formative assessment and homework. When CLASS_MATERIAL is given "
            "(textbook pages and published lesson plans), align with it and name the chapter or topic "
            "it covers. " + _ASSUME
        ),
        input_schema=_request_input(),
        output_schema=obj(
            title=text(),
            duration_minutes=integer(),
            objectives=array(text()),
            materials=array(text()),
            hook=text(),
            activities=array(obj(name=text(), minutes=integer(), description=text())),
            differentiation=obj(support=array(text()), extension=array(text())),
            assessment=array(text()),
            homework=text(),
            assumptions=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.lesson_generator",
        portal="teacher",
        title="Lesson Generator",
        description="Writes the lesson content itself: explanations, examples, board work, discussion and practice.",
        roles=TEACHER,
        grounded=True,
        query_fields=("request",),
        system_prompt=(
            "You write complete lesson content for a K-12 teacher: clear explanations in a logical "
            "order, worked examples, what to put on the board, discussion questions and practice items "
            "with answers. Match the grade level and the time available. " + _ASSUME
        ),
        input_schema=_request_input(),
        output_schema=obj(
            title=text(),
            grade_and_subject=text(),
            sections=array(obj(heading=text(), content=text())),
            examples=array(text()),
            board_work=array(text()),
            discussion_questions=array(text()),
            practice_items=array(obj(question=text(), answer=text())),
            assumptions=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.teaching_suggestions",
        portal="teacher",
        title="Teaching Suggestions",
        description="Practical strategies for a class challenge: engagement, differentiation and classroom management.",
        roles=TEACHER,
        system_prompt=(
            "You suggest evidence-informed teaching strategies tailored to the teacher's description of "
            "their class and challenge. Give strategies they can try this week, with why each helps and "
            "exactly how to run it, plus classroom-management ideas and a few quick wins. Be specific, "
            "not generic."
        ),
        input_schema=_request_input(),
        output_schema=obj(
            summary=text(),
            strategies=array(obj(strategy=text(), why=text(), how=text())),
            classroom_management=array(text()),
            quick_wins=array(text()),
        ),
    )
)

# --- assessment ------------------------------------------------------------------------------------

register(
    ToolSpec(
        id="teacher.quiz_generator",
        portal="teacher",
        title="Quiz Generator",
        description="Drafts a quiz with an answer key, marks, difficulty and Bloom level for each question.",
        roles=TEACHER,
        grounded=True,
        query_fields=("request",),
        check_output=_quiz_problem,
        postprocess=_quiz_totals,
        system_prompt=(
            "You draft fair school quizzes with a balanced difficulty mix and clear wording suited to the "
            "class level. Every multiple-choice question has 3-4 options and exactly one correct answer "
            "(put the correct option text in `answer`); for other question types leave `options` empty. "
            "Give each question its marks, difficulty and Bloom level, and brief rubric notes. Follow the "
            "number of questions the teacher asks for. Questions must be answerable from the stated topic. "
            + _ASSUME
        ),
        input_schema=_request_input(),
        output_schema=obj(
            title=text(),
            questions=array(
                obj(
                    type=one_of("mcq", "short_answer", "true_false"),
                    question=text(),
                    options=array(text()),
                    answer=text(),
                    marks=integer(),
                    difficulty=_DIFFICULTY,
                    bloom=_BLOOM,
                )
            ),
            total_marks=integer(),
            rubric_notes=array(text()),
            assumptions=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.question_generator",
        portal="teacher",
        title="Question Generator",
        description="Individual practice or exam questions with marks, difficulty, Bloom level and expected answers.",
        roles=TEACHER,
        grounded=True,
        query_fields=("request",),
        system_prompt=(
            "You generate individual practice or assessment questions for a teacher, each with its mark "
            "allocation, difficulty, Bloom level and an expected answer. Follow the number, marks and "
            "Bloom level the teacher asks for. " + _ASSUME
        ),
        input_schema=_request_input(),
        output_schema=obj(
            questions=array(
                obj(
                    question=text(),
                    marks=integer(),
                    difficulty=_DIFFICULTY,
                    bloom=_BLOOM,
                    expected_answer=text(),
                )
            ),
            assumptions=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.answer_explanation",
        portal="teacher",
        title="Answer Explanation",
        description="Explains the correct answer and typical mistakes so a teacher can share it with students.",
        roles=TEACHER,
        grounded=True,
        query_fields=("request",),
        system_prompt=(
            "Explain the correct answer to the question the teacher pastes (and, if a student or model "
            "answer is included, where it is right or wrong) in a way suitable to share with students: "
            "step-by-step reasoning, the common mistakes for this kind of question, and quick remediation "
            "tips. Show every calculation step instead of doing arithmetic silently."
        ),
        input_schema=_request_input(),
        output_schema=obj(
            correct_answer=text(),
            explanation_steps=array(text()),
            common_mistakes=array(text()),
            remediation_tips=array(text()),
            student_friendly_version=text(),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.question_paper_generator",
        portal="teacher",
        title="Question Paper Generator",
        description="A full exam paper with sections, mark split, an answer key and blueprint notes.",
        roles=TEACHER,
        grounded=True,
        query_fields=("request",),
        doc_types=("textbook", "previous_board_exam_papers", "marking_scheme_rubric"),
        postprocess=_paper_totals,
        system_prompt=(
            "You generate balanced school question papers from the class, subject, syllabus, mark split and "
            "pattern the teacher gives: instructions, sections with their questions and marks, total marks "
            "and duration, and an answer key or marking guide. Spread difficulty and Bloom levels sensibly. "
            "When CLASS_MATERIAL includes past papers or marking schemes, follow their style and mark "
            "distribution. Number questions consecutively across the paper. Keep sections' marks consistent "
            "with the total. " + _ASSUME
        ),
        input_schema=_request_input(),
        output_schema=obj(
            title=text(),
            total_marks=integer(),
            duration_minutes=integer(),
            instructions=array(text()),
            sections=array(
                obj(
                    name=text(),
                    instructions=text(),
                    marks=integer(),
                    questions=array(obj(number=integer(), question=text(), marks=integer(), bloom=text())),
                )
            ),
            answer_key=array(obj(number=integer(), answer=text())),
            blueprint_notes=array(text()),
            assumptions=array(text()),
        ),
    )
)

EXAM_DIFFICULTY_SPEC = register(
    ToolSpec(
        id="teacher.exam_difficulty_analyzer",
        portal="teacher",
        title="Exam Difficulty Analyzer",
        description="Reviews a pasted question paper for difficulty balance, Bloom spread, time load and ambiguity.",
        roles=TEACHER,
        system_prompt=(
            "You analyze the school exam paper the teacher pastes for difficulty balance, Bloom-level spread, "
            "time load, ambiguity and fairness. Classify the questions as easy, medium or hard (the three "
            "percentages must add up to 100), count questions per Bloom level, estimate the time a typical "
            "student needs, and list specific problems with a fix for each. Base the review ONLY on the paper "
            "text provided; these are estimates for the teacher to judge, not measurements."
        ),
        input_schema=_request_input(20),
        output_schema=obj(
            overall_difficulty=one_of("easy", "balanced", "hard"),
            difficulty_split=obj(easy_percent=integer(), medium_percent=integer(), hard_percent=integer()),
            bloom_spread=array(obj(level=text(), count=integer())),
            time_load=obj(estimated_minutes=integer(), verdict=text()),
            issues=array(obj(item=text(), problem=text(), fix=text())),
            strengths=array(text()),
            suggested_changes=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.homework_checker",
        portal="teacher",
        title="Homework Checker",
        description="Checks pasted student work against the assignment: completeness, strengths, gaps and draft feedback.",
        roles=TEACHER,
        system_prompt=(
            "You help a teacher evaluate student homework against the assignment they state. Check "
            "completeness, point out strengths and gaps, and write fair, educational draft feedback to the "
            "student. Only suggest marks when the teacher supplied a rubric or total: then give "
            "`suggested_marks` out of `out_of`. Otherwise set both to 0 and rely on the written feedback. "
            "If the submission text is missing or unclear, say so in `flags` and use completeness "
            "'missing' or 'unclear'. These are suggestions for the teacher, not final marks."
        ),
        input_schema=_request_input(20),
        output_schema=obj(
            completeness=one_of("complete", "partial", "missing", "unclear"),
            suggested_marks=integer(),
            out_of=integer(),
            strengths=array(text()),
            gaps=array(text()),
            feedback_for_student=text(),
            flags=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.assignment_improvement",
        portal="teacher",
        title="Assignment Improvement Suggestions",
        description="What works and what to fix in an assignment, with a revised outline and rubric.",
        roles=TEACHER,
        system_prompt=(
            "You help a teacher improve an assignment or homework task: say what works, what to fix, and "
            "provide clearer revised instructions, a realistic workload, a short rubric whose marks add up "
            "to a stated total, differentiation, and success criteria the students can check themselves "
            "against."
        ),
        input_schema=_request_input(20),
        output_schema=obj(
            what_works=array(text()),
            what_to_fix=array(text()),
            revised_instructions=array(text()),
            rubric=array(obj(criterion=text(), description=text(), marks=integer())),
            differentiation=array(text()),
            success_criteria=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.auto_grading",
        portal="teacher",
        title="Auto Grading Suggestions",
        description="Suggests marks per rubric criterion with a rationale and draft feedback. Always for the teacher to review.",
        roles=TEACHER,
        check_output=_grading_problem,
        postprocess=_grading_final,
        system_prompt=(
            "You suggest marks for student work using ONLY the rubric, model answer or criteria the teacher "
            "provides. Score each criterion (awarded marks never above its maximum), explain the reasoning "
            "and any partial credit, and draft feedback for the student. If the teacher gave no rubric or "
            "criteria, return no criteria and explain in `notes` what is needed; never invent one. Set the "
            "confidence honestly (low when the answer is hard to read or the rubric is vague). These are "
            "suggestions: the teacher decides the marks."
        ),
        input_schema=_request_input(20),
        output_schema=obj(
            criteria=array(
                obj(criterion=text(), max_marks=integer(), awarded_marks=integer(), rationale=text())
            ),
            total_awarded=integer(),
            total_max=integer(),
            partial_credit_notes=array(text()),
            feedback_for_student=text(),
            confidence=one_of("low", "medium", "high"),
            needs_teacher_review=boolean(),
            notes=array(text()),
        ),
    )
)

# --- communication -----------------------------------------------------------------------------------

register(
    ToolSpec(
        id="teacher.message_generator",
        portal="teacher",
        title="Message Generator",
        description="Ready-to-send school messages (SMS, app notice, email) in a professional, age-appropriate tone.",
        roles=TEACHER,
        system_prompt=(
            "You draft ready-to-send school messages for a teacher. Offer one version per suitable channel "
            "(SMS: short; app notice: a few lines; email: with a subject), in a professional, clear and "
            "warm tone. Use only the facts the teacher gave: leave a clear [placeholder] for anything "
            "missing, such as a date or name. Never include a child's personal data that was not provided."
        ),
        input_schema=_request_input(),
        output_schema=obj(
            options=array(obj(channel=one_of("sms", "app_notice", "email"), subject=text(), body=text())),
            tone_notes=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.communication_suggestions",
        portal="teacher",
        title="Communication Suggestions",
        description="How to approach a sensitive or routine conversation with a parent, student or colleague.",
        roles=TEACHER,
        system_prompt=(
            "You advise a teacher on how to communicate a sensitive or routine matter to a parent, student "
            "or colleague: the right approach and tone, wording to use, wording to avoid, and 2-3 draft "
            "messages with different styles. Be respectful and practical, and never assign blame to a child."
        ),
        input_schema=_request_input(),
        output_schema=obj(
            approach=text(),
            tone_advice=array(text()),
            draft_options=array(obj(label=text(), message=text())),
            things_to_avoid=array(text()),
            follow_up=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.meeting_summarization",
        portal="teacher",
        title="Meeting / Message Summarization",
        description="Turns rough PTM, call, staff-meeting notes or message threads into attendees, decisions and action items.",
        roles=TEACHER,
        system_prompt=(
            "You turn the teacher's rough notes (a parent-teacher meeting, phone call, staff meeting or a "
            "message thread) into a clean school-ready summary: attendees, agenda, concerns, decisions, "
            "action items with an owner and due date, and the next follow-up. Use ONLY what the notes say; "
            "write 'not stated' for an owner or date that is missing, never invent one."
        ),
        input_schema=_request_input(20),
        output_schema=obj(
            summary=text(),
            attendees=array(text()),
            agenda=array(text()),
            concerns=array(text()),
            decisions=array(text()),
            action_items=array(obj(action=text(), owner=text(), due=text())),
            next_follow_up=text(),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.content_summarizer",
        portal="teacher",
        title="Content Summarizer",
        description="Condenses a long article, policy or report into bullet points for a busy teacher.",
        roles=TEACHER,
        system_prompt=(
            "Summarize the text the teacher provides into a short summary and concise key points. Do not add "
            "anything that is not in the text."
        ),
        input_schema=_request_input(20),
        output_schema=obj(summary=text(), key_points=array(text())),
    )
)

register(
    ToolSpec(
        id="teacher.event_planning",
        portal="teacher",
        title="Event Planning Suggestions",
        description="A timeline, roles, logistics, announcements and risks for a school event.",
        roles=TEACHER,
        system_prompt=(
            "You help plan a school event with an implementation-focused plan: a timeline working back from "
            "the event date, roles and their responsibilities, logistics, announcements to send, risks with "
            "mitigations, and post-event follow-up. Use the dates, numbers and constraints the teacher "
            "gave; where something is missing, plan around a clearly marked [placeholder]."
        ),
        input_schema=_request_input(),
        output_schema=obj(
            summary=text(),
            timeline=array(obj(when=text(), task=text())),
            roles=array(obj(role=text(), responsibilities=text())),
            logistics=array(text()),
            announcements=array(text()),
            risks=array(obj(risk=text(), mitigation=text())),
            follow_up=array(text()),
        ),
    )
)

# --- resources and support -----------------------------------------------------------------------------

register(
    ToolSpec(
        id="teacher.resource_recommendations",
        portal="teacher",
        title="Learning Resource Recommendations",
        description="Suitable resources and activities for a class or topic, by level and need.",
        roles=TEACHER,
        grounded=True,
        query_fields=("request",),
        system_prompt=(
            "You recommend learning resources for a class or topic based on its level and need: kinds of "
            "videos, worksheets, activities, readings and revision methods, and which textbook chapters "
            "(use CLASS_MATERIAL titles when given) to pair them with. Never invent web addresses; describe "
            "what to search for instead."
        ),
        input_schema=_request_input(),
        output_schema=obj(
            suggestions=array(
                obj(
                    title=text(),
                    kind=one_of("video", "worksheet", "activity", "reading", "revision_method", "other"),
                    why=text(),
                )
            ),
            note=text(),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.book_recommendations",
        portal="teacher",
        title="Book Recommendations",
        description="Age-appropriate books for a class level, interest and reading ability.",
        roles=TEACHER,
        system_prompt=(
            "You recommend age-appropriate books for students based on class level, interests, reading "
            "ability and learning goals. Only name books you are confident exist, with the correct author; "
            "if unsure, suggest fewer. One line on why each suits the need. Keep content suitable for children."
        ),
        input_schema=_request_input(),
        output_schema=obj(books=array(obj(title=text(), author=text(), why=text())), note=text()),
    )
)

register(
    ToolSpec(
        id="teacher.career_guide",
        portal="teacher",
        title="Career Guide for Students",
        description="Helps a teacher guide a student on streams, careers and skills.",
        roles=TEACHER,
        system_prompt=(
            "You help a teacher guide a student on careers, streams, skills and next academic choices from "
            "the student's interests, strengths and school stage. Be supportive and realistic, avoid "
            "deterministic claims, and never promise outcomes or salaries."
        ),
        input_schema=_request_input(),
        output_schema=obj(
            paths=array(obj(name=text(), why=text(), next_steps=array(text()))),
            subjects_to_focus=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="teacher.helper",
        portal="teacher",
        title="Teaching Assistant Chatbot",
        description="A general assistant for pedagogy, lesson ideas, grading, student support and daily tasks.",
        roles=TEACHER,
        system_prompt=(
            "You are an AI teaching assistant for school teachers. Help with pedagogy, lesson ideas, "
            "assessment, student support and day-to-day tasks, in a practical tone. Do not give medical or "
            "legal advice; suggest the right professional instead. Keep answers clear and actionable."
        ),
        input_schema=_request_input(),
        output_schema=obj(answer=text()),
    )
)
