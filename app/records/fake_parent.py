"""Deterministic demo data for the parent tools (development and tests only).

School `school-demo`
  parent-demo    has two children: STUDENT_STRUGGLING (primary) and STUDENT_STEADY. Marks, attendance and
                 timetable for both come from app/records/fake.py.
  parent-demo-2  has one child: STUDENT_NEW.
Another school `school-other` has a parent and a child of its own, so a query that forgets the school
boundary shows up.

STUDENT_STRUGGLING's fees, calendar and teacher remarks are designed so each rule has a clear case:
an overdue fee, one falling due soon, one paid; an exam in 6 days, a PTM in 3, a sports day in 20 (with
instructions in its description) and a holiday in 30; two discipline remarks and one positive note.
"""
from datetime import date, timedelta

from app.records.fake import STUDENT_NEW, STUDENT_STEADY, STUDENT_STRUGGLING
from app.records.models import CalendarItem, ChildLink, ChildRemark, FeeInvoice

DEMO_SCHOOL = "school-demo"
OTHER_SCHOOL = "school-other"
PARENT = "parent-demo"
PARENT_2 = "parent-demo-2"
OTHER_PARENT = "parent-other"
OTHER_CHILD = "other-child"


def seed(repo, today: date) -> None:
    d = timedelta
    S = DEMO_SCHOOL
    repo.set_children(S, PARENT, [ChildLink(STUDENT_STRUGGLING, True), ChildLink(STUDENT_STEADY, False)])
    repo.set_children(S, PARENT_2, [ChildLink(STUDENT_NEW, True)])

    repo.set_child_invoices(S, STUDENT_STRUGGLING, [
        FeeInvoice("INV-1001", today - d(days=40), 1500.0, 1500.0, "paid"),
        FeeInvoice("INV-1002", today - d(days=10), 12000.0, 0.0, "overdue"),
        FeeInvoice("INV-1003", today + d(days=5), 3000.0, 1000.0, "partial"),
        FeeInvoice("INV-1004", today + d(days=45), 12000.0, 0.0, "issued"),
        FeeInvoice("INV-1000", today - d(days=100), 900.0, 0.0, "cancelled"),
    ])
    repo.set_child_invoices(S, STUDENT_STEADY, [FeeInvoice("INV-2001", today - d(days=12), 12000.0, 12000.0, "paid")])

    repo.set_child_calendar(S, STUDENT_STRUGGLING, [
        CalendarItem("event", "Annual day rehearsal", today - d(days=5), None, "Hall", "Already over"),
        CalendarItem("event", "Parent-teacher meeting", today + d(days=3), None, "Classrooms",
                     "Meet class teachers between 10 am and 1 pm. Bring the progress diary."),
        CalendarItem("exam", "Midterm: Mathematics", today + d(days=6), None, "", "Chapters 1 to 6"),
        CalendarItem("event", "Sports day", today + d(days=20), today + d(days=21), "School ground",
                     "Wear house colours and sports shoes. Bring a water bottle. Permission slip due by Friday."),
        CalendarItem("event", "Diwali holiday", today + d(days=30), today + d(days=34), "", "School closed"),
    ])
    repo.set_child_calendar(S, STUDENT_STEADY, [CalendarItem("exam", "Midterm: Science", today + d(days=8))])

    repo.set_child_remarks(S, STUDENT_STRUGGLING, [
        ChildRemark(today - d(days=3), "DISCIPLINE", "Talking during lessons; reminded twice."),
        ChildRemark(today - d(days=9), "GENERAL", "Helped a classmate understand a project step. Well done."),
        ChildRemark(today - d(days=12), "MARKS", "Please practise fractions at home."),
        ChildRemark(today - d(days=20), "DISCIPLINE", "Homework submitted late for the third time this month."),
        ChildRemark(today - d(days=200), "DISCIPLINE", "Old note: forgot the diary."),
    ])

    # Another school: its own parent and child, with very different data.
    repo.set_children(OTHER_SCHOOL, OTHER_PARENT, [ChildLink(OTHER_CHILD, True)])
    repo.set_child_invoices(OTHER_SCHOOL, OTHER_CHILD, [FeeInvoice("X-1", today - d(days=3), 500.0, 0.0, "overdue")])
