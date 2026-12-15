from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from app.tools.context import ComputeContext


@dataclass(frozen=True)
class ToolSpec:
    """One AI tool, described as data. Adding a tool means adding a ToolSpec, not an endpoint."""

    id: str
    portal: str  # student | teacher | admin | parent
    title: str
    description: str
    roles: frozenset[str]  # token roles allowed to run it (lowercase)
    system_prompt: str
    input_schema: dict[str, Any]  # validated by us (may use any JSON Schema keyword)
    output_schema: dict[str, Any]  # sent to the model -- must stay strict-mode compatible
    # Grounded tools search the class's library first. When nothing relevant is found they
    # still answer, from general knowledge, with grounded=False so the app can say so.
    grounded: bool = False
    # Input fields joined to form the retrieval query for grounded tools.
    query_fields: tuple[str, ...] = ()
    # Which kinds of library documents a grounded tool may search. Textbooks by default; teacher
    # tools add lesson plans, marking schemes or past papers where those are the right source.
    doc_types: tuple[str, ...] = ("textbook",)
    # Output safety nets, applied after the output matches its schema:
    #  check_output  -> a problem description if the output is wrong in a way a schema cannot
    #                   express (e.g. a multiple-choice question with no options). Counts as an invalid
    #                   reply, so the model gets one retry.
    #  postprocess   -> fixes what code can do better than a model: totals are recomputed from the
    #                   parts, marks are clamped, "needs review" flags are forced on.
    check_output: Callable[[dict[str, Any]], str | None] | None = None
    postprocess: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    #  check_against_data -> like check_output but also sees the computed data the model was given
    #                   (records tools): used to reject a narrative that repeats an opaque student id.
    check_against_data: Callable[[dict[str, Any], dict[str, Any]], str | None] | None = None
    # Records tools: `compute` reads school records and returns finished numbers as JSON. The
    # model only explains them (it never calculates); the JSON is also returned as `data` so
    # the app can draw charts. Raise NoRecordsError when there is nothing to work with.
    compute: Callable[[ComputeContext, dict[str, Any]], Awaitable[dict[str, Any]]] | None = None
    # False for engines that work only on what the caller sent (plagiarism, room allocation): compute then
    # runs without a records source, and the tool does not answer 503 while RECORDS_BACKEND=none.
    needs_records: bool = True
    # False = rules-only tool: the computed JSON IS the output (validated against output_schema)
    # and no model is called.
    uses_llm: bool = True
    # With grounded=True: skip the library search instead of failing when the caller gave no
    # standard_id/medium.
    grounding_optional: bool = False
    # Extra library search queries built from (tool input, computed data) -- e.g. the names of
    # the weak subjects -- used in addition to query_fields.
    queries_from_data: Callable[[dict[str, Any], dict[str, Any]], list[str]] | None = None
