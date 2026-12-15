"""Tool implementations + their OpenAI function-calling schemas for the tutor agent.

Each tool is a plain async function; `TOOL_SCHEMAS` is what gets passed to
`LLMProvider.generate_with_tools()`, and `dispatch_tool_call()` maps a tool name (as
returned by the model) back to the actual call, invoked by the agent loop in
app/services/agent_service.py.
"""
import json

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Document
from app.services import safe_math
from app.services.retrieval import retrieve_chunks
from app.services.tenancy import readable_school_ids


async def search_textbook(
    db: AsyncSession,
    school_id: str,
    standard_id: str,
    subject_id: str | None,
    medium: str,
    query: str,
) -> list[dict]:
    """The primary retrieval tool -- same underlying search as the old non-agentic /chat."""
    return await retrieve_chunks(db, query, school_id, standard_id, subject_id, medium)


async def list_chapters(
    db: AsyncSession,
    school_id: str,
    standard_id: str,
    subject_id: str | None,
    medium: str,
) -> list[str]:
    """Lets the agent tell a student what topics/chapters exist before diving into search --
    e.g. "what chapters are in this book?" doesn't need a semantic search, just a listing."""
    filters = [
        Document.school_id.in_(readable_school_ids(school_id)),
        Document.standard_id == standard_id,
        Document.medium == medium,
        Document.doc_type == "textbook",
    ]
    if subject_id:
        filters.append(Document.subject_id == subject_id)
    result = await db.execute(select(Document.title).where(*filters).distinct())
    return [row[0] for row in result.all()]


def solve_math(problem: str) -> dict:
    """Symbolic/numeric solver for arithmetic and single-variable equations, so the agent
    doesn't rely on an LLM's often-unreliable mental arithmetic for exact answers.

    Accepts either a bare expression ("2*(3+4)/7") or an equation in x containing "=" ("2*x+3=11").
    Returns a plain dict (JSON-serializable) since this is called from a tool-result message.
    """
    # `problem` is untrusted (built by the model from the student's question), so it goes
    # through app/services/safe_math.py -- a whitelist parser that never uses eval/sympify.
    # Failures come back as {"ok": False, "error": ...} for the model to relay, never raised.
    return safe_math.solve(problem)


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_textbook",
            "description": (
                "Search the student's actual textbook content for passages relevant to a "
                "question. Always try this before answering from general knowledge -- "
                "answers grounded in the textbook are what the student's exam actually covers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "A focused search query (not necessarily the student's exact wording).",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_chapters",
            "description": "List the chapter/document titles available for this student's class+subject+medium.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "solve_math",
            "description": (
                "Exactly evaluate an arithmetic expression or solve a single-variable equation. "
                "Use this instead of computing by hand whenever the question involves a concrete "
                "calculation -- it is exact where mental arithmetic can be wrong."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "problem": {
                        "type": "string",
                        "description": "e.g. '12*7+5' or '2*x+3=11'",
                    }
                },
                "required": ["problem"],
            },
        },
    },
]


async def dispatch_tool_call(
    name: str,
    arguments_json: str,
    db: AsyncSession,
    school_id: str,
    standard_id: str,
    subject_id: str | None,
    medium: str,
) -> tuple[str, list[dict] | None]:
    """Runs one tool call and returns (result_text_for_llm, citations_if_any).

    citations_if_any is populated only by search_textbook, and bubbled up by the agent
    service so the final API response still includes source passages exactly like before.
    """
    # Tool arguments are model output (and so student-influenced): never assume they are valid
    # JSON or have the right keys/types -- return a message the model can recover from.
    try:
        args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError:
        return "Invalid tool arguments (not valid JSON).", None
    if not isinstance(args, dict):
        return "Invalid tool arguments (expected an object).", None

    if name == "search_textbook":
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return "search_textbook needs a non-empty 'query' string.", None
        chunks = await search_textbook(db, school_id, standard_id, subject_id, medium, query[:500])
        if not chunks:
            return "No matching textbook passages found.", None
        text = "\n\n".join(f"[{c['document_title']}]\n{c['content']}" for c in chunks)
        return text, chunks

    if name == "list_chapters":
        titles = await list_chapters(db, school_id, standard_id, subject_id, medium)
        return json.dumps(titles, ensure_ascii=False), None

    if name == "solve_math":
        return json.dumps(solve_math(args.get("problem"))), None

    return f"Unknown tool: {name}", None
