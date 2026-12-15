# AI Tutor RAG Service

![ci](https://github.com/AyushiPatel027/ai-tutor-rag/actions/workflows/ci.yml/badge.svg)

A multilingual (English / Gujarati / Hindi) RAG tutor. Students ask a question by text or voice and get an
answer grounded in curriculum content, with citations. Built with FastAPI, Postgres + pgvector and
swappable LLM / embedding / speech providers.

**Highlights**
- Agentic answering: an LLM tool-calling loop (textbook search, chapter listing, a whitelist-parser math solver, never `eval`)
- Semantic answer cache (exact match, then cosine nearest neighbour) so repeated questions cost no LLM call
- OCR ingestion for scanned PDFs (Tesseract; Gujarati, Hindi, English)
- Role-based tool registry: tools are data (`ToolSpec`), not endpoints; strict JSON-schema outputs with one validated retry
- Strict multi-tenant isolation: every query is filtered by `school_id` taken from the JWT, never from the request body
- Provider abstraction: swap OpenAI / Anthropic / Ollama / sentence-transformers / Voyage with an env var

```
client -> FastAPI (JWT auth) -> chat_service
            -> answer cache (pgvector)  --hit--> reply
            -> agent loop (LLM + tools: search_textbook, list_chapters, solve_math)
            -> retrieval (pgvector, filtered by school / standard / subject / medium)
            -> reply { answer, citations, grounded }
```

## Test it (no API key, database or network)

```bash
python -m venv .venv && . .venv/bin/activate      # Python 3.11
pip install -r requirements-dev.txt
python -m pytest -q                                # ~1,185 tests, scripted FakeLLM; first run takes a few minutes
```

## Try it live (free, local)

```bash
docker-compose -f docker-compose.demo.yml up --build   # app + Postgres + a sample chapter on photosynthesis
streamlit run demo/streamlit_app.py                    # chat / ingest / voice console
```

The demo uses local, key-free providers by default (Ollama, sentence-transformers, edge-tts); set
`OPENAI_API_KEY` in `.env` to use OpenAI instead.
Mint a test token with `python scripts/make_test_token.py --role student --school-id school-demo`.

![Streamlit chat console: a question answered with source citations](docs/demo-chat.png)

Originally built as the AI backend for a school ERP; the ERP-specific parts are generic in this repo.

---

# AI Tutor Microservice

A standalone RAG-based AI tutor service for the school ERP app. Students ask questions
about a specific standard (grade) and subject, by text or voice, and get answers grounded
in ingested curriculum content (PDF/DOCX/text), with source citations.

This service is independent of the existing Dart/Flutter ERP backend: it owns its own
`ai_tutor` schema inside the same (or a separate) PostgreSQL instance, and never reads or
writes the ERP app's existing tables. It only trusts `standard_id`/`subject_id`/`student_id`
as opaque identifiers passed in from the ERP side.

## Architecture

```
FastAPI app
├── api/routes/        health, ingest, chat, voice endpoints
├── services/           extraction, chunking, retrieval, chat orchestration
├── providers/          swappable LLM / embeddings / STT / TTS backends
└── db/                  SQLAlchemy async models (documents, document_chunks, chat_sessions, chat_messages)
PostgreSQL (+ pgvector)  vector search lives in the same database, schema `ai_tutor`
```

### Provider abstraction (the key design decision)

`LLM_PROVIDER`, `EMBEDDINGS_PROVIDER`, `STT_PROVIDER`, and `TTS_PROVIDER` each select an
implementation of a small ABC (`app/providers/<kind>/base.py`) through a `factory.py` that
reads the env var and lazily imports/instantiates the right class. The rest of the app
(`services/`, `api/routes/`) only calls the ABC interface, never a concrete provider — so
swapping providers is a one-line `.env` change, not a code change.

Defaults are fully open-source/free so the service runs with zero API keys for demos:
- LLM: **Ollama** (local model server, e.g. `llama3.1`)
- Embeddings: **sentence-transformers** (`all-MiniLM-L6-v2`, runs on CPU)
- STT: **faster-whisper** (local Whisper reimplementation)
- TTS: **edge-tts** (free Microsoft Edge voices, no key required)

To upgrade quality for production, set `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` in `.env` and
flip the relevant `*_PROVIDER` var to `openai` or `anthropic` (LLM) / `openai` or `voyage`
(embeddings) / `openai` (STT/TTS) — no other code changes needed. Anthropic has no first-party
embeddings model, so `EMBEDDINGS_PROVIDER=voyage` (Voyage AI) is the recommended pairing when
`LLM_PROVIDER=anthropic`.

**Important:** if you change `EMBEDDINGS_PROVIDER` after content has already been ingested,
you must re-ingest everything — vectors from different models/dimensions aren't comparable,
and the `document_chunks.embedding` column's dimension (`EMBEDDING_DIM`) is fixed at migration
time.

### Auth

This service does not issue tokens — it validates the access token backend-school already
issues. That backend (`src/middlewares/auth.js`) signs **HS256** JWTs with `jsonwebtoken`
using a secret in its own `JWT_ACCESS_SECRET` env var; set this service's `JWT_ACCESS_SECRET`
to the *same* value. The payload (`buildJwtPayload`, `src/modules/auth/auth.handlers.js`) is
`{ sub, email, role, schoolId, branchId, tokenType: "access" }` — **no class or subject
claims**, so `standard_id`/`subject_id` are never trusted from the token; every chat/voice/
ingest request must supply them explicitly (the Flutter app already knows the logged-in
student's class from its own screens/API calls).

`is_admin` in this service is derived from the JWT's `role` claim (`admin` or `teacher` →
allowed to hit `/ingest/*`), not a separate boolean claim — backend-school's `User.role` is
the source of truth. If backend-school's role values differ from `admin`/`teacher`, update
`ADMIN_ROLES` in `app/api/deps.py`.

Note: backend-school's `Student`/`ClassRoom`/`Subject`/`ClassSubject` IDs are Prisma `cuid()`
strings, not UUIDs — this service already stores `standard_id`/`subject_id`/`student_id` as
plain `String` columns (see `app/db/models.py`) so they pass through unchanged whatever ID
format backend-school uses. This service deliberately does **not** query backend-school's
database to verify a student is actually enrolled in the requested class/subject — it trusts
the caller (the frontend), keeping the two services fully decoupled. Add that check later if
you need students not to be able to query classes they aren't enrolled in.

## Running locally

```bash
cp .env.example .env
docker-compose up -d db
pip install -r requirements.txt   # or use the .venv already in this repo
alembic upgrade head
uvicorn app.main:app --reload
```

Or run everything in Docker:

```bash
cp .env.example .env
docker-compose up --build
# in another shell, once the app container is up:
docker-compose exec app alembic upgrade head
```

**What `docker-compose up --build` actually does:** two services start, but only one is built.
`db` just pulls the stock `pgvector/pgvector:pg16` image from Docker Hub (nothing custom) and
waits until Postgres reports healthy. `app` is the one built from this repo's `Dockerfile` -
installs system packages (`ffmpeg`), installs everything in `requirements.txt`, copies in the
application code, and starts `uvicorn` on port 8000. Add `-d` to run both detached instead of
streaming logs to your terminal.

**Migrations are not run automatically.** The `ai_tutor` schema, its tables, and the pgvector
extension don't exist until `docker-compose exec app alembic upgrade head` is run once,
separately, after the containers are up. Skipping this means the app container starts fine but
every request fails with a database error. Re-run it again any time a new migration is added
later - it's not a one-time-ever step, just a one-time-per-migration step.

If `LLM_PROVIDER=ollama` and you're running the app in Docker, point `OLLAMA_BASE_URL` at
`http://host.docker.internal:11434` so the container can reach an Ollama server on your host.

## Example requests

All authenticated endpoints expect `Authorization: Bearer <jwt>`.

Ingest raw text (admin token, i.e. JWT with `is_admin: true`):

```bash
curl -X POST http://localhost:8000/ingest/text \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
        "title": "Photosynthesis Basics",
        "standard_id": "grade-7",
        "subject_id": "science",
        "content": "Photosynthesis is the process by which green plants..."
      }'
```

Ingest a PDF/DOCX file:

```bash
curl -X POST http://localhost:8000/ingest/file \
  -H "Authorization: Bearer $ADMIN_TOKEN" \
  -F "title=Chapter 3 - Fractions" \
  -F "standard_id=grade-5" \
  -F "subject_id=maths" \
  -F "file=@chapter3.pdf"
```

Ask a text question:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Authorization: Bearer $STUDENT_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
        "standard_id": "grade-7",
        "subject_id": "science",
        "question": "Why do plants need sunlight?"
      }'
```

Ask a voice question (returns transcript, text answer, citations, and base64 MP3 audio):

```bash
curl -X POST http://localhost:8000/voice \
  -H "Authorization: Bearer $STUDENT_TOKEN" \
  -F "standard_id=grade-7" \
  -F "subject_id=science" \
  -F "audio=@question.wav"
```

## Judgment calls made

- `alembic_version` is kept in the default schema, not `ai_tutor`, to avoid a chicken-and-egg
  dependency on `ai_tutor` existing before Alembic can bootstrap itself.
- Chat history is stored per `chat_sessions` row and replayed to the LLM in full on each turn;
  there's no summarization/windowing yet — fine for a demo, but long sessions will eventually
  hit context limits and should get truncation or summarization.
- The voice endpoint returns audio as base64 JSON rather than a streamed audio response, to
  keep the transcript/citations/audio bundled in one response for the mobile client to parse.
- `is_admin` is derived from the JWT `role` claim (`admin`/`teacher`) to match backend-school's
  actual token shape, confirmed by reading its auth code — see "Auth" above.
- No cross-service enrollment check: this service trusts whatever `standard_id`/`subject_id`
  the caller sends rather than querying backend-school's Prisma DB to verify enrollment,
  keeping the two services decoupled (see "Auth" above).
- `school_id` (tenant isolation) comes from the JWT's `schoolId` claim, never from a
  client-supplied request field — `standard_id`/`subject_id` alone aren't a safe tenant
  boundary, since two schools can (and in practice do) reuse the same class/subject naming
  convention. Every `Document`/`DocumentChunk`/`ChatSession` row is scoped to `school_id`,
  every retrieval query filters on it, and reusing a `session_id` across a school boundary
  is rejected (treated as "session not found", not an error, to avoid confirming another
  school's session exists at all). Added in migration `0003_add_school_id` — see that
  migration's docstring for why it's a breaking, re-ingest-required change rather than a
  backfilled one.

## Tool-calling agent, answer cache, OCR ingestion, medium scoping

See **`HANDOVER_RAG_AGENT.md`** for the agentic RAG layer built on top of the above:
Gujarati/English medium scoping, Romanized-input normalization, an OpenAI function-calling
agent (`search_textbook`/`list_chapters`/`solve_math` tools), a semantic+exact answer cache
so repeat questions skip the LLM entirely, and OCR-based ingestion for scanned textbook PDFs.
