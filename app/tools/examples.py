"""One realistic example per tool, and a sample prompt per ERP contextType.

Used to generate the Postman collection and the integration guide. tests/test_delivery.py checks
that every registered tool has an example that passes its input schema, so the documentation
cannot silently drift from the code.
"""

TOOL_EXAMPLES: dict[str, dict] = {
    "student.lesson_generator": {"topic": "Photosynthesis", "chapter": "How do organisms obtain nutrition"},
    "student.quiz_generator": {"topic": "Metals and non-metals", "num_questions": 5, "difficulty": "medium"},
    "student.question_generator": {"topic": "Acids, bases and salts", "num_questions": 4, "kind": "mixed"},
    "student.answer_explanation": {
        "question": "Why does iron rust faster near the sea?",
        "student_answer": "Because the sea is cold.",
    },
    "student.revision_assistant": {"topic": "Chemical reactions and equations", "time_minutes": 20},
    "student.content_summarizer": {
        "text": "Metals are good conductors of heat and electricity. They are malleable and ductile, "
        "and most of them have a shiny surface. Non-metals are poor conductors."
    },
    "student.study_planner": {"request": "Exams in 10 days, school till 3 pm. Subjects: maths, science, Gujarati."},
    "student.resource_recommendations": {"topic": "Electric current and circuits"},
    "student.book_recommendations": {"interests": "space and astronomy", "reading_level": "intermediate"},
    "student.productivity_suggestions": {"situation": "I keep checking my phone while studying."},
    "student.career_guide": {"interests": "drawing and computers", "strengths": "creative, patient", "standard": "10"},
    "student.helper": {"message": "How can I remember formulas better?"},
    "student.weak_subject_analysis": {},
    "student.improvement_plan": {"weeks": 4, "hours_per_week": 6},
    "student.progress_prediction": {},
    "student.schedule_reminders": {"lead_minutes": 15, "days": 2},
}

# Class scope the ERP supplies for textbook-grounded answers.
SAMPLE_SCOPE = {"standard_id": "std-10-gseb", "subject_id": "science", "medium": "english"}

ASSIST_PROMPTS: dict[str, str] = {
    "general": "How can I remember formulas better?",
    "lesson_generator": "Explain photosynthesis simply for Grade 10 with examples and 3 practice questions.",
    "quiz": "Quiz me on metals and non-metals, 5 questions.",
    "question_generator": "Chapter: Acids, bases and salts. Give me 4 practice questions.",
    "answer_explanation": "Why does iron rust faster near the sea? I wrote: because the sea is cold.",
    "learning_resource_recommendations": "I am studying electric current and circuits.",
    "book_recommendations": "I like space and astronomy. Grade 10.",
    "content_summarizer": "Metals are good conductors of heat and electricity. They are malleable and ductile.",
    "career_guide": "I enjoy drawing and computers and I am patient.",
    "improvement_plans": "Help me improve my weak subjects before the exam.",
    "weak_subject_analysis": "Which subjects should I work on?",
    "student_progress_prediction": "How am I doing this term?",
    "study_planner": "Exams in 10 days, school till 3 pm. Subjects: maths, science, Gujarati.",
    "schedule_reminders": "Remind me about tomorrow's classes.",
    "productivity_suggestions": "I keep checking my phone while studying.",
    "doubt_solver": "Why do metals conduct heat?",
    "exam_preparation": "Help me prepare for the chemical reactions chapter test.",
    "revision_assistant": "Quick revision of the human eye chapter.",
    "teaching_assistant": "What chapters are in my science book?",
}


# --- Teacher portal -----------------------------------------------------------------------------------

TEACHER_EXAMPLES: dict[str, dict] = {
    "teacher.participation_analysis": {},
    "teacher.plagiarism_check": {"submissions": [{'label': 'Student A', 'text': 'Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make glucose and release oxygen into the air through tiny pores called stomata.'}, {'label': 'Student B', 'text': 'Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make glucose and release oxygen into the air which is why forests matter so much.'}]},
    "teacher.room_allocation": {'rooms': [{'name': 'Hall', 'capacity': 120}, {'name': 'R-101', 'capacity': 40}, {'name': 'Lab-1', 'capacity': 30}], 'sessions': [{'label': 'PTM', 'students': 100, 'day': 'Saturday', 'start': '10:00', 'end': '12:00'}, {'label': 'Class 8A maths', 'students': 32, 'day': 'Monday', 'start': '09:00', 'end': '09:45'}, {'label': 'Class 8B science practical', 'students': 28, 'day': 'Monday', 'start': '09:00', 'end': '09:45'}, {'label': 'Class 8C maths', 'students': 35, 'day': 'Monday', 'start': '09:00', 'end': '09:45'}]},
    "teacher.lesson_plan": {"request": "Grade 10 science, 40 minutes, topic: chemical reactions and equations."},
    "teacher.lesson_generator": {"request": "Explain balancing chemical equations for Grade 10, 40 minutes, with examples."},
    "teacher.teaching_suggestions": {"request": "My Grade 8 class is restless after lunch and hard to keep focused in maths."},
    "teacher.quiz_generator": {"request": "Grade 10 science quiz on metals and non-metals, 5 questions, mixed difficulty."},
    "teacher.question_generator": {"request": "Grade 9 maths, linear equations: 4 questions, 2 marks each, apply level."},
    "teacher.answer_explanation": {"request": "Question: why does iron rust faster near the sea? Student answer: because the sea is cold."},
    "teacher.question_paper_generator": {"request": "Grade 10 science unit test, 25 marks, 45 minutes, chapters 1 and 2."},
    "teacher.exam_difficulty_analyzer": {
        "request": "Q1 Define metal (1). Q2 Explain why sodium is stored in kerosene (3). "
        "Q3 Derive the reactivity series using displacement reactions and predict three new reactions (8)."
    },
    "teacher.homework_checker": {
        "request": "Assignment: list three properties of metals (3 marks). Student wrote: metals are shiny and hard."
    },
    "teacher.assignment_improvement": {"request": "Assignment: write about metals. Students keep submitting one-line answers."},
    "teacher.auto_grading": {
        "request": "Rubric: definition 2 marks, example 1 mark, explanation 2 marks. Model answer: a metal conducts heat; "
        "iron is an example. Student: a metal is a shiny material, like gold."
    },
    "teacher.message_generator": {"request": "Tell Grade 8 parents about the science exhibition on 15 November at 10 am."},
    "teacher.communication_suggestions": {"request": "A parent is upset that her son was moved to the back bench."},
    "teacher.meeting_summarization": {
        "request": "PTM with Rahul's father. Concerns: missing homework in maths. Agreed daily diary check. "
        "Teacher will call after two weeks."
    },
    "teacher.content_summarizer": {
        "request": "The school policy states that homework must not exceed 45 minutes per day for Grades 6 to 8 "
        "and that teachers must record it in the diary."
    },
    "teacher.event_planning": {"request": "Annual sports day for 400 students on 20 December, outdoors, 3 hours."},
    "teacher.resource_recommendations": {"request": "Revision resources for Grade 10 electricity for weaker students."},
    "teacher.book_recommendations": {"request": "Books for Grade 7 students who enjoy adventure stories."},
    "teacher.career_guide": {"request": "A Grade 10 student likes drawing and computers and wants to know their options."},
    "teacher.helper": {"request": "How do I handle a student who talks constantly in class?"},
    # Records tools: they read the teacher's own classes' records; every input is optional.
    "teacher.class_performance": {},
    "teacher.marks_analysis": {"class_id": "class-8a"},
    "teacher.weak_student_detection": {},
    "teacher.student_progress_prediction": {},
    "teacher.improvement_plan": {"weeks": 4, "hours_per_week": 5},
    "teacher.syllabus_completion_alerts": {},
    "teacher.workload_analysis": {},
    "teacher.task_prioritization": {},
    "teacher.schedule_reminders": {"lead_minutes": 15, "days": 2},
}

TEACHER_PROMPTS: dict[str, str] = {
    "general": "How do I handle a student who talks constantly in class?",
    "teaching_assistant_chatbot": "Give me three ideas to start a lesson on fractions.",
    "homework": "Design homework on linear equations for Grade 9, about 20 minutes.",
    "lesson": "Grade 10 science, 40 minutes, topic: chemical reactions and equations.",
    "lesson_plan_generator": "Grade 7 maths, 35 minutes, topic: integers.",
    "lesson_generator": "Explain balancing chemical equations for Grade 10, 40 minutes, with examples.",
    "teaching_suggestions": "My Grade 8 class is restless after lunch and hard to keep focused in maths.",
    "quiz": "Grade 10 science quiz on metals and non-metals, 5 questions, mixed difficulty.",
    "quiz_generator": "Grade 9 maths quiz on linear equations, 6 questions.",
    "question_generator": "Grade 9 maths, linear equations: 4 questions, 2 marks each, apply level.",
    "answer_explanation": "Question: why does iron rust faster near the sea? Student answer: because the sea is cold.",
    "question_paper_generator": "Grade 10 science unit test, 25 marks, 45 minutes, chapters 1 and 2.",
    "exam_difficulty_analyzer": "Q1 Define metal (1). Q2 Explain why sodium is stored in kerosene (3). Q3 Derive the reactivity series (8).",
    "homework_checker": "Assignment: list three properties of metals (3 marks). Student wrote: metals are shiny and hard.",
    "assignment_improvement": "Assignment: write about metals. Students keep submitting one-line answers.",
    "auto_grading": "Rubric: definition 2 marks, example 1 mark. Model answer: a metal conducts heat; iron. Student: shiny, like gold.",
    "message_generator": "Tell Grade 8 parents about the science exhibition on 15 November at 10 am.",
    "communication": "Write to parents about the upcoming unit test on Friday.",
    "communication_suggestions": "A parent is upset that her son was moved to the back bench.",
    "meeting_summarization": "PTM with Rahul's father. Concerns: missing homework. Agreed daily diary check. Call after two weeks.",
    "meeting_notes": "Staff meeting: exam duty roster agreed; Mrs Shah will collect answer sheets by Monday.",
    "message_summarization": "Parent: my daughter was upset about the seating. Teacher: we will review it this week. Parent: thank you.",
    "content_summarizer": "Homework must not exceed 45 minutes per day for Grades 6 to 8 and must be recorded in the diary.",
    "learning_resource_recommendations": "Revision resources for Grade 10 electricity for weaker students.",
    "event_planning_suggestions": "Annual sports day for 400 students on 20 December, outdoors, 3 hours.",
    "book_recommendation": "Books for Grade 7 students who enjoy adventure stories.",
    "career_guide": "A Grade 10 student likes drawing and computers and wants to know their options.",
    # Not built yet: these answer 503 so the ERP falls back to its own prompt.
    "class_performance": "Class 8A averages: maths 52, science 61. Weak topics: fractions.",
    "marks_analysis": "Marks: Aman 45, Bhavna 78, Chirag 32.",
    "weak_student_detection": "Marks, attendance and notes for my class.",
    "student_progress_prediction": "Aman's last three test scores and attendance.",
    "personalized_improvement_plans": "Plan for Chirag, weak in algebra, exam in 6 weeks.",
    "improvement_plans": "Plan for Chirag, weak in algebra, exam in 6 weeks.",
    "participation_analysis": "Quiet students in 8A.",
    "performance_insights": "Term results for my classes.",
    "academic_insights": "Trends across my subjects this term.",
    "teaching_performance_analysis": "Reflect on my engagement and assessment data.",
    "syllabus_completion_alerts": "Units covered versus planned, exams in a month.",
    "workload_analysis": "My timetable and tasks this week.",
    "task_prioritization": "I have to set a paper, mark 40 notebooks and prepare a PTM.",
    "schedule_reminders": "Today's schedule and the PTM tomorrow.",
    "plagiarism_detection": 'Photosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make glucose and release oxygen into the air through tiny pores called stomata.\n---\nPhotosynthesis is the process by which green plants use sunlight, water and carbon dioxide to make glucose and release oxygen into the air which is why forests matter so much.',
    "room_allocation_optimization": '{"rooms": [{"name": "Hall", "capacity": 120}, {"name": "R-101", "capacity": 40}, {"name": "Lab-1", "capacity": 30}], "sessions": [{"label": "PTM", "students": 100, "day": "Saturday", "start": "10:00", "end": "12:00"}, {"label": "Class 8A maths", "students": 32, "day": "Monday", "start": "09:00", "end": "09:45"}, {"label": "Class 8B science practical", "students": 28, "day": "Monday", "start": "09:00", "end": "09:45"}, {"label": "Class 8C maths", "students": 35, "day": "Monday", "start": "09:00", "end": "09:45"}]}',
    "demand_prediction": "How many lab kits will we need next term?",
}


# --- Parent portal ------------------------------------------------------------------------------------

PARENT_EXAMPLES: dict[str, dict] = {
    "parent.helper": {"request": "How can I help my child stay organised with school work?"},
    "parent.teacher_communication": {"request": "I want to ask the maths teacher how my child can improve in fractions."},
    "parent.message_summarization": {
        "request": "Dear parents, the unit test begins on 12 October. Fees for term 2 are due by 15 October. "
        "Please sign and return the sports day permission slip by Friday."
    },
    "parent.homework_support": {"request": "My Grade 6 child gets stuck on maths word problems and gets frustrated."},
    "parent.resource_recommendations": {"request": "Practice for fractions for a Grade 6 child."},
    "parent.book_recommendations": {"request": "Books for an 11 year old who likes science and animals."},
    "parent.career_guidance": {"request": "My child is in Grade 9, loves drawing and building things with computers."},
    # Records tools: they read the child's own records; every input is optional.
    "parent.progress_insights": {},
    "parent.weak_subject_detection": {},
    "parent.marks_analysis": {},
    "parent.improvement_plans": {"weeks": 4, "hours_per_week": 5},
    "parent.behavior_analysis": {},
    "parent.event_notifications": {"days": 30},
    "parent.attendance_alerts": {},
    "parent.fee_exam_event_reminders": {"horizon_days": 14, "lead_days": 2},
}

PARENT_PROMPTS: dict[str, str] = {
    "general": "How can I help my child stay organised with school work?",
    "message_summarization": "Dear parents, the unit test begins on 12 October. Fees are due by 15 October. Return the permission slip by Friday.",
    "parent_teacher_communication": "I want to ask the maths teacher how my child can improve in fractions.",
    "homework_support_suggestions": "My Grade 6 child gets stuck on maths word problems and gets frustrated.",
    "learning_resource_recommendations": "Practice for fractions for a Grade 6 child.",
    "book_recommendations": "Books for an 11 year old who likes science and animals.",
    "career_guidance": "My child is in Grade 9, loves drawing and building things with computers.",
    "progress_insights": "How is my child doing this term?",
    "weak_subject_detection": "Which subjects does my child need help with?",
    "marks_analysis": "Please explain my child's recent results.",
    "improvement_plans": "Help me make a plan to improve my child's weak subject over the next month.",
    "behavior_analysis": "What has the school said about my child's behavior?",
    "attendance_alerts": "Is my child's attendance a concern?",
    "fee_exam_event_reminders": "What fees, exams and events are coming up?",
    "event_notifications": "Tell me about the upcoming school events.",
}


# --- Admin portal -------------------------------------------------------------------------------------

ADMIN_EXAMPLES: dict[str, dict] = {
    "admin.lesson_tracking": {},
    "admin.room_allocation": {'rooms': [{'name': 'Hall', 'capacity': 120}, {'name': 'R-101', 'capacity': 40}, {'name': 'Lab-1', 'capacity': 30}], 'sessions': [{'label': 'PTM', 'students': 100, 'day': 'Saturday', 'start': '10:00', 'end': '12:00'}, {'label': 'Class 8A maths', 'students': 32, 'day': 'Monday', 'start': '09:00', 'end': '09:45'}, {'label': 'Class 8B science practical', 'students': 28, 'day': 'Monday', 'start': '09:00', 'end': '09:45'}, {'label': 'Class 8C maths', 'students': 35, 'day': 'Monday', 'start': '09:00', 'end': '09:45'}]},
    # school-wide records tools: nothing to send, the school's own records are read
    "admin.class_performance": {},
    "admin.marks_analysis": {},
    "admin.academic_insights": {},
    "admin.weak_student_detection": {},
    "admin.student_progress_prediction": {},
    "admin.improvement_plans": {"weeks": 4},
    "admin.syllabus_completion_alerts": {},
    "admin.workload_analysis": {},
    "admin.behavior_participation": {},
    "admin.participation_analysis": {},
    "admin.performance_insights": {},
    "admin.report_generator": {},
    "admin.demand_prediction": {},
    "admin.teacher_attendance_pattern": {},
    "admin.teacher_workload_alerts": {},
    "admin.task_prioritization": {},
    "admin.helper": {"request": "What should a principal check before the new academic year starts?"},
    "admin.communication_suggestions": {"request": "A circular about the new school timings starting 1 November."},
    "admin.message_generator": {"request": "Tell parents that school is closed on 12 November for a local holiday."},
    "admin.message_summarization": {
        "request": "Thread: parent asks about bus delays; transport in-charge says the new route starts Monday; "
        "principal asks for a written update to all affected families by Friday."
    },
    "admin.meeting_notes": {
        "request": "Staff meeting: unit test schedule agreed for 12 October; Mrs Shah to prepare the exam roster; "
        "lab safety audit postponed to November."
    },
    "admin.content_summarizer": {
        "request": "The attendance policy requires a medical certificate after three consecutive absences and "
        "allows up to ten days of approved leave per year."
    },
    "admin.parent_communication": {"request": "Inform a parent that their child has been late to school ten times this term."},
    "admin.event_planning": {"request": "Annual day for 600 students on 20 December in the school hall, evening."},
    "admin.admission_inquiry": {"request": "A parent asks how to apply for Grade 3 next year and what documents are needed."},
    "admin.reminder_sequences": {"request": "Term 2 fee reminders and the parent-teacher meeting on 5 November."},
    "admin.exam_difficulty_analyzer": {
        "request": "Q1 Define metal (1). Q2 Explain why sodium is stored in kerosene (3). "
        "Q3 Derive the reactivity series using displacement reactions and predict three new reactions (8)."
    },
}

ADMIN_PROMPTS: dict[str, str] = {
    "general": "What should a principal check before the new academic year starts?",
    "communication_suggestions": "A circular about the new school timings starting 1 November.",
    "message_generator": "Tell parents that school is closed on 12 November for a local holiday.",
    "message_summarization": "Parent asks about bus delays; transport in-charge says the new route starts Monday; principal wants a written update by Friday.",
    "meeting_notes": "Staff meeting: unit test schedule agreed for 12 October; Mrs Shah to prepare the exam roster; lab audit postponed.",
    "content_summarizer": "The attendance policy requires a medical certificate after three consecutive absences and allows ten days of leave a year.",
    "parent_communication": "Inform a parent that their child has been late to school ten times this term.",
    "event_planning": "Annual day for 600 students on 20 December in the school hall, evening.",
    "admission_inquiry": "A parent asks how to apply for Grade 3 next year and what documents are needed.",
    "automated_reminders": "Term 2 fee reminders and the parent-teacher meeting on 5 November.",
    "exam_difficulty_analyzer": "Q1 Define metal (1). Q2 Explain why sodium is stored in kerosene (3). Q3 Derive the reactivity series (8).",
    # Not built yet: these answer 503 so the ERP falls back to its own prompt.
    "class_performance": "How are our Grade 8 classes performing this term?",
    "marks_analysis": "Analyse the unit test marks across the school.",
    "academic_insights": "Which subjects need attention across the school?",
    "weak_student_detection": "Which students are at risk this term?",
    "student_progress_prediction": "Which students may fall behind by the final exam?",
    "improvement_plans": "Plan to lift the weakest classes before the final exams.",
    "behavior_participation": "Are there patterns in student behavior and participation?",
    "participation_analysis": "How many students joined the last three events?",
    "teacher_attendance_pattern": "Look at teacher attendance patterns this term.",
    "teacher_workload_alerts": "Which teachers are overloaded?",
    "workload_analysis": "How is workload spread across departments?",
    "teaching_performance": "Support plan based on class outcomes for each teacher.",
    "syllabus_completion_alerts": "Which classes are behind on the syllabus?",
    "lesson_tracking": "Are lesson plans being prepared on time?",
    "task_prioritization": "Prioritise this week's administrative tasks.",
    "performance_insights": "Give me this month's school KPIs.",
    "report_generator": "Prepare the monthly principal's report.",
    "demand_prediction": "How many seats will we need next year?",
    "room_allocation": '{"rooms": [{"name": "Hall", "capacity": 120}, {"name": "R-101", "capacity": 40}, {"name": "Lab-1", "capacity": 30}], "sessions": [{"label": "PTM", "students": 100, "day": "Saturday", "start": "10:00", "end": "12:00"}, {"label": "Class 8A maths", "students": 32, "day": "Monday", "start": "09:00", "end": "09:45"}, {"label": "Class 8B science practical", "students": 28, "day": "Monday", "start": "09:00", "end": "09:45"}, {"label": "Class 8C maths", "students": 35, "day": "Monday", "start": "09:00", "end": "09:45"}]}',
}
