"""Student-portal tools that generate content from a typed request (the 'Complete' group in the
Reference Brief). The curriculum Q&A tools (Doubt Solver, Teaching Assistant, Exam Preparation)
live in /chat, and the records-based ones (weak subject, progress, plans, reminders) are in
their own modules because they need ERP data.
"""
from app.tools.common import count_field, in_schema, str_field
from app.tools.registry import register
from app.tools.schema import array, integer, obj, one_of, text
from app.tools.spec import ToolSpec

STUDENT = frozenset({"student"})


_in, _str, _count = in_schema, str_field, count_field


register(
    ToolSpec(
        id="student.lesson_generator",
        portal="student",
        title="Lesson Generator",
        description="Explains a topic as a short lesson with objectives, sections and key terms.",
        roles=STUDENT,
        grounded=True,
        query_fields=("topic", "chapter"),
        system_prompt=(
            "You write a short, clear lesson for a school student on the requested topic, pitched "
            "at the student's grade. Use simple language, concrete examples and a logical order "
            "from basic to advanced. Keep it to at most 5 sections. The topic text may be a "
            "whole request (grade, examples, practice questions): follow what it asks for."
        ),
        input_schema=_in(["topic"], topic=_str(2000), chapter=_str(200)),
        output_schema=obj(
            title=text(),
            objectives=array(text()),
            sections=array(obj(heading=text(), body=text())),
            key_terms=array(obj(term=text(), meaning=text())),
            summary=text(),
        ),
    )
)

register(
    ToolSpec(
        id="student.quiz_generator",
        portal="student",
        title="Quiz Generator",
        description="Creates multiple-choice practice questions with answers and explanations.",
        roles=STUDENT,
        grounded=True,
        query_fields=("topic", "chapter"),
        system_prompt=(
            "Create multiple-choice questions on the requested topic for a school student. Each "
            "question has exactly 4 options and exactly one correct option. Set answer_index to "
            "the 0-based index of the correct option. Give a one or two sentence explanation. "
            "Produce exactly the requested number of questions (default 5). Match the requested "
            "difficulty (easy, medium or hard; default medium). The topic text may be a whole "
            "request: if it asks for a number of questions, a difficulty or a subject, follow it."
        ),
        input_schema=_in(
            ["topic"],
            topic=_str(2000),
            chapter=_str(200),
            num_questions=_count(5, 20),
            difficulty={"type": "string", "enum": ["easy", "medium", "hard"]},
        ),
        output_schema=obj(
            questions=array(
                obj(
                    question=text(),
                    options=array(text()),
                    answer_index=integer(),
                    explanation=text(),
                )
            )
        ),
    )
)

register(
    ToolSpec(
        id="student.question_generator",
        portal="student",
        title="Question Generator",
        description="Creates practice questions (short, long or mixed) with marks and a hint.",
        roles=STUDENT,
        grounded=True,
        query_fields=("topic", "chapter"),
        system_prompt=(
            "Create exam-style practice questions on the requested topic for a school student. "
            "kind 'short' means 1-2 mark questions, 'long' means 4-5 mark questions, 'mixed' "
            "means both. For each, give the marks and a brief hint pointing at the idea needed "
            "(not the full answer). Produce exactly the requested number (default 5). The topic text "
            "may be a whole request: if it asks for a number or a kind of question, follow it."
        ),
        input_schema=_in(
            ["topic"],
            topic=_str(2000),
            chapter=_str(200),
            num_questions=_count(5, 20),
            kind={"type": "string", "enum": ["short", "long", "mixed"]},
        ),
        output_schema=obj(
            questions=array(obj(question=text(), marks=integer(), hint=text()))
        ),
    )
)

register(
    ToolSpec(
        id="student.answer_explanation",
        portal="student",
        title="Answer Explanation",
        description="Explains how to reach the correct answer to a question, step by step.",
        roles=STUDENT,
        grounded=True,
        query_fields=("question",),
        system_prompt=(
            "Explain the answer to the student's question step by step. If the student gave "
            "their own answer, say plainly whether it is right and where it goes wrong. List "
            "common mistakes for this kind of question and give one short tip to remember. "
            "Do not do arithmetic mentally when a number is needed -- show each step."
        ),
        input_schema=_in(
            ["question"], question=_str(6000), student_answer=_str(6000)
        ),
        output_schema=obj(
            correct_answer=text(),
            student_answer_feedback=text(),
            steps=array(text()),
            common_mistakes=array(text()),
            tip=text(),
        ),
    )
)

register(
    ToolSpec(
        id="student.revision_assistant",
        portal="student",
        title="Revision Assistant",
        description="Builds a quick revision sheet for a topic or chapter.",
        roles=STUDENT,
        grounded=True,
        query_fields=("topic", "chapter"),
        system_prompt=(
            "Create a compact revision sheet for the requested topic for a school student: the "
            "key points, important formulas or facts, a few quick self-test questions with short "
            "answers, and memory tips. Fit the time the student has (minutes, default 15) by "
            "choosing fewer or more items."
        ),
        input_schema=_in(
            ["topic"],
            topic=_str(2000),
            chapter=_str(200),
            time_minutes={"type": "integer", "minimum": 5, "maximum": 180, "default": 15},
        ),
        output_schema=obj(
            key_points=array(text()),
            formulas_or_facts=array(text()),
            quick_questions=array(obj(question=text(), answer=text())),
            memory_tips=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="student.content_summarizer",
        portal="student",
        title="Content Summarizer",
        description="Summarizes text the student pastes in.",
        roles=STUDENT,
        grounded=False,
        system_prompt=(
            "Summarize the text the student provides in simple language. Do not add facts that "
            "are not in the text. Give a short summary and the key points."
        ),
        input_schema=_in(
            ["text"],
            text={"type": "string", "minLength": 20, "maxLength": 12000},
        ),
        output_schema=obj(summary=text(), key_points=array(text())),
    )
)

register(
    ToolSpec(
        id="student.study_planner",
        portal="student",
        title="Study Planner",
        description="Makes a day-by-day study plan from the student's goal and available time.",
        roles=STUDENT,
        grounded=False,
        system_prompt=(
            "Make a realistic day-by-day study plan. The student gives either a free-text request "
            "(exams, school hours, subjects) or structured fields (goal, days, hours_per_day, "
            "subjects). Spread subjects sensibly, include short breaks and a revision slot, and "
            "never exceed the hours per day. minutes is the length of each session. If the days "
            "or hours per day are not stated, assume 7 days and 2 hours a day, and list every "
            "assumption you made in assumptions (an empty list if none)."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "request": {"type": "string", "minLength": 1, "maxLength": 6000},
                "goal": _str(300),
                "days": {"type": "integer", "minimum": 1, "maximum": 60},
                "hours_per_day": {"type": "number", "minimum": 0.5, "maximum": 12},
                "subjects": {"type": "array", "items": _str(60), "minItems": 1, "maxItems": 12},
            },
            "required": [],
            # Either a free-text request, or all four structured fields.
            "anyOf": [
                {"required": ["request"]},
                {"required": ["goal", "days", "hours_per_day", "subjects"]},
            ],
            "additionalProperties": False,
        },
        output_schema=obj(
            plan=array(
                obj(
                    day=integer(),
                    sessions=array(obj(subject=text(), topic=text(), minutes=integer())),
                )
            ),
            assumptions=array(text()),
            tips=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="student.resource_recommendations",
        portal="student",
        title="Learning Resource Recommendations",
        description="Suggests kinds of resources and activities to learn a topic.",
        roles=STUDENT,
        grounded=True,
        query_fields=("topic",),
        system_prompt=(
            "Suggest ways and resources for the student to learn the topic: for example chapters "
            "of their own textbook (use CONTEXT titles when given), practice activities, "
            "experiments and videos to look for. Never invent web addresses. Describe what to "
            "search for instead. Say briefly why each suggestion helps."
        ),
        input_schema=_in(["topic"], topic=_str(2000)),
        output_schema=obj(
            suggestions=array(
                obj(
                    title=text(),
                    kind=one_of("textbook", "practice", "activity", "video", "other"),
                    why=text(),
                )
            )
        ),
    )
)

register(
    ToolSpec(
        id="student.book_recommendations",
        portal="student",
        title="Book Recommendations",
        description="Suggests age-appropriate books for the student's interests.",
        roles=STUDENT,
        grounded=False,
        system_prompt=(
            "Suggest age-appropriate books for a school student based on their interests and "
            "reading level. Only suggest books you are confident exist, with the correct author. "
            "If unsure, suggest fewer books. Add one line on why each suits the student. Keep "
            "content suitable for children."
        ),
        input_schema=_in(
            ["interests"],
            interests=_str(2000),
            reading_level={"type": "string", "enum": ["beginner", "intermediate", "advanced"]},
        ),
        output_schema=obj(
            books=array(obj(title=text(), author=text(), why=text())),
            note=text(),
        ),
    )
)

register(
    ToolSpec(
        id="student.productivity_suggestions",
        portal="student",
        title="Productivity Suggestions",
        description="Gives study-habit and time-management advice for the student's situation.",
        roles=STUDENT,
        grounded=False,
        system_prompt=(
            "Give practical, kind study-habit and time-management advice for the student's "
            "situation. Keep tips specific and doable this week, not generic. Suggest a simple "
            "daily routine."
        ),
        input_schema=_in(["situation"], situation=_str(2000)),
        output_schema=obj(tips=array(text()), daily_routine=array(text())),
    )
)

register(
    ToolSpec(
        id="student.career_guide",
        portal="student",
        title="Career Guide",
        description="Suggests career paths and subjects to focus on from the student's interests.",
        roles=STUDENT,
        grounded=False,
        system_prompt=(
            "Suggest a few career paths that fit the student's interests and strengths, with "
            "what to do next at their stage. Mention subjects to focus on. Be encouraging and "
            "honest that interests change. Do not promise outcomes or salaries."
        ),
        input_schema=_in(
            ["interests"], interests=_str(2000), strengths=_str(2000), standard=_str(40)
        ),
        output_schema=obj(
            paths=array(obj(name=text(), why=text(), next_steps=array(text()))),
            subjects_to_focus=array(text()),
        ),
    )
)

register(
    ToolSpec(
        id="student.helper",
        portal="student",
        title="Helper for Everything",
        description="General school-related help for the student.",
        roles=STUDENT,
        grounded=False,
        system_prompt=(
            "You are a friendly helper for a school student. Help with school-related questions "
            "and everyday study problems. If a question is not suitable for a child or is not "
            "something you can help with safely, say so kindly and suggest asking a trusted "
            "adult or teacher. Keep answers short and clear."
        ),
        input_schema=_in(["message"], message=_str(6000)),
        output_schema=obj(answer=text()),
    )
)
