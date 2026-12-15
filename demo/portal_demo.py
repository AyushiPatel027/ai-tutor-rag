"""Portal demo for the AI service: pick a portal, pick an ERP screen, send, see the reply.

Run with: streamlit run demo/portal_demo.py
For showing the client and the app developers how each ERP screen (contextType) behaves.
Standalone client of the HTTP API; the older demo/streamlit_app.py covers chat / ingest / voice.
"""
import json
import os
import sys
import time
from pathlib import Path

import jwt
import requests
import streamlit as st

# Sample prompts live next to the tools; fall back to a generic one if the app package isn't importable.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
try:
    from app.tools import examples as ex

    PROMPTS = {
        "student": ex.ASSIST_PROMPTS,
        "teacher": ex.TEACHER_PROMPTS,
        "parent": ex.PARENT_PROMPTS,
        "admin": ex.ADMIN_PROMPTS,
    }
    TOOL_INPUTS = {**ex.TOOL_EXAMPLES, **ex.TEACHER_EXAMPLES, **ex.PARENT_EXAMPLES, **ex.ADMIN_EXAMPLES}
except Exception:  # noqa: BLE001 - demo convenience only
    PROMPTS, TOOL_INPUTS = {}, {}

# Clickable starters per portal, grouped by what they demonstrate. (contextType, prompt); a None prompt uses the
# screen's own sample from app/tools/examples.py. The textbook ones fit the ingested sample chapter
# (Class 10 Science, chemical reactions and equations).
SAMPLES = {
    "student": {
        "From the textbook (needs class scope)": [
            ("doubt_solver", "What is a balanced chemical equation and why do we balance it?"),
            ("doubt_solver", "Why does iron rust? Is rusting a chemical reaction?"),
            ("quiz", "Quiz me on chemical reactions and equations, 5 questions."),
            ("lesson_generator", "Explain combination and decomposition reactions with examples."),
            ("answer_explanation", "Why does a magnesium ribbon burn with a dazzling flame? I wrote: because it is hot."),
        ],
        "From the student's own records (RECORDS_BACKEND=fake)": [
            ("weak_subject_analysis", None),
            ("student_progress_prediction", None),
            ("improvement_plans", None),
            ("schedule_reminders", None),
        ],
        "General help (no class data)": [
            ("study_planner", None),
            ("career_guide", None),
            ("productivity_suggestions", None),
        ],
    },
    "teacher": {
        "From the textbook (needs class scope)": [
            ("lesson_plan_generator", "Grade 10 science, 40 minutes, topic: chemical reactions and equations."),
            ("quiz_generator", "Grade 10 science quiz on balancing chemical equations, 5 questions."),
            ("homework", "Design homework on types of chemical reactions for Grade 10, about 20 minutes."),
        ],
        "From the teacher's classes (RECORDS_BACKEND=fake)": [
            ("class_performance", None),
            ("weak_student_detection", None),
            ("syllabus_completion_alerts", None),
        ],
        "No AI cost (rules only)": [
            ("plagiarism_detection", None),
            ("room_allocation_optimization", None),
        ],
    },
    "parent": {
        "From the child's records (RECORDS_BACKEND=fake)": [
            ("progress_insights", None),
            ("weak_subject_detection", None),
            ("attendance_alerts", None),
            ("fee_exam_event_reminders", None),
        ],
        "From typed text": [
            ("homework_support_suggestions", None),
            ("parent_teacher_communication", None),
            ("career_guidance", None),
        ],
    },
    "admin": {
        "From school-wide records (RECORDS_BACKEND=fake)": [
            ("class_performance", None),
            ("weak_student_detection", None),
            ("teacher_workload_alerts", None),
            ("syllabus_completion_alerts", None),
        ],
        "From typed text": [
            ("message_generator", None),
            ("event_planning", None),
            ("admission_inquiry", None),
        ],
        "No AI cost (rules only)": [("room_allocation", None)],
    },
}

PORTALS = {
    # portal: (token role, demo user id that exists in RECORDS_BACKEND=fake, endpoint prefix)
    "student": ("student", "stu-demo-struggling", "/v1/student"),
    "teacher": ("teacher", "teacher-demo", "/v1/teacher"),
    "parent": ("parent", "parent-demo", "/v1/parent"),
    "admin": ("schooladmin", "admin-demo", "/v1/admin"),
}
KIND_LABEL = {
    "tool": "AI tool",
    "tutor": "Tutor chat",
    "engine": "Rules engine (no AI)",
    "pending": "Not built yet",
}

st.set_page_config(page_title="AI Service - Portal Demo", page_icon="🧭", layout="wide")

with st.sidebar:
    st.header("Connection")
    api_base = st.text_input("API base URL", value=os.getenv("API_BASE", "http://localhost:8000"))
    secret = st.text_input("JWT secret (= API's JWT_ACCESS_SECRET)", type="password", value=os.getenv("DEMO_JWT_SECRET", "demo-only-access-secret-not-for-real-use"))

    st.header("Who is calling")
    portal = st.radio("Portal", list(PORTALS), format_func=str.capitalize)
    role, default_sub, prefix = PORTALS[portal]
    user_id = st.text_input("User id (sub)", value=default_sub, key=f"sub_{portal}")
    school_id = st.text_input("School id", value="school-demo")
    st.caption(
        "Records screens (marks, attendance, fees...) only return data when the API runs with "
        "`RECORDS_BACKEND=fake`. The default user ids above match that demo data."
    )

    st.header("Class scope (optional)")
    st.caption("Without it, answers use general knowledge (grounded = false). With it, textbooks are searched.")
    use_scope = st.checkbox("Send class scope", value=True)
    standard_id = st.text_input("standard_id", value="std-10-gseb", disabled=not use_scope)
    subject_id = st.text_input("subject_id", value="science", disabled=not use_scope)
    medium = st.selectbox("medium", ["english", "gujarati", "hindi"], disabled=not use_scope)
    language = st.selectbox("Reply language", ["(auto)", "en", "gu", "hi"])
    child_id = st.text_input("child_id (parent only)", value="") if portal == "parent" else ""

token = jwt.encode(
    {
        "sub": user_id, "email": f"{user_id}@example.com", "role": role, "schoolId": school_id,
        "branchId": "branch-1", "tokenType": "access", "iat": int(time.time()), "exp": int(time.time()) + 3600,
    },
    secret,
    algorithm="HS256",
)
HEADERS = {"Authorization": f"Bearer {token}"}


def call(method: str, path: str, **kw):
    started = time.time()
    try:
        resp = requests.request(method, f"{api_base}{path}", headers=HEADERS, timeout=300, **kw)
    except requests.RequestException as exc:
        return None, str(exc), 0.0
    return resp, None, time.time() - started


@st.cache_data(ttl=30, show_spinner=False)
def fetch_contexts(base: str, tok: str, path: str):
    try:
        r = requests.get(f"{base}{path}", headers={"Authorization": f"Bearer {tok}"}, timeout=15)
        return r.status_code, (r.json() if r.ok else r.text)
    except requests.RequestException as exc:
        return 0, str(exc)


def explain_error(status: int, detail) -> str:
    text = detail if isinstance(detail, str) else json.dumps(detail)
    hints = {
        401: "Token rejected: the JWT secret here must equal the API's JWT_ACCESS_SECRET.",
        403: "This role is not allowed on this portal.",
        404: "Not found (or not yours): other people's classes/children give the same 404 on purpose.",
        422: "The prompt could not be turned into input; the message says what format is expected.",
        503: "Not available yet: either the screen is marked pending, or it needs school records and "
        "the API runs with RECORDS_BACKEND=none (set it to `fake` for demo data).",
    }
    return f"**{status}** - {hints.get(status, 'Request failed.')}\n\n`{text[:600]}`"


st.title("AI Service - Portal Demo")
if os.getenv("DEMO_MODE"):
    st.info(
        "**Demo build.** Marks, attendance, fees and timetables on the records screens are **sample data**, not a real "
        "school. Every question calls the AI model live (no cached answers), so each click uses real OpenAI credit. "
        "Textbook questions use one sample chapter: Class 10 Science, chemical reactions and equations."
    )
st.caption(
    f"Calling as **{role}** `{user_id}` of `{school_id}` -> `{prefix}/assist`. "
    "Each ERP screen sends a free-text prompt and a contextType; the service picks the right tool."
)

try_tab, map_tab, tools_tab, health_tab = st.tabs(["Try a screen", "Screen map", "Tool runner", "Health"])

# ---- Try a screen --------------------------------------------------------------------------------
with try_tab:
    code, contexts = fetch_contexts(api_base, token, f"{prefix}/context-types")
    if code != 200:
        st.error(f"Could not load screens from `{prefix}/context-types` ({code}): {contexts}")
        st.info("Is the API running, and does the JWT secret match?")
    else:
        by_key = {c["contextType"]: c for c in contexts}
        keys = sorted(by_key)
        def _pick(ctx: str, text: str | None) -> None:
            st.session_state[f"ctx_{portal}"] = ctx
            st.session_state[f"p_{portal}_{ctx}"] = text or PROMPTS.get(portal, {}).get(ctx, "")

        st.subheader("Sample questions")
        st.caption("Click one to fill the screen and the prompt below, then press Send.")
        for segment, items in SAMPLES.get(portal, {}).items():
            items = [(c, t) for c, t in items if c in by_key]
            if not items:
                continue
            st.markdown(f"**{segment}**")
            cols = st.columns(min(len(items), 3))
            for i, (ctx, text) in enumerate(items):
                label = text if text and len(text) <= 70 else (text[:67] + "...") if text else ctx.replace("_", " ")
                cols[i % len(cols)].button(
                    label, key=f"s_{portal}_{segment}_{i}", on_click=_pick, args=(ctx, text), use_container_width=True,
                )
        st.divider()

        choice = st.selectbox(
            "ERP screen (contextType)",
            keys,
            key=f"ctx_{portal}",
            format_func=lambda k: f"{k}  -  {KIND_LABEL.get(by_key[k]['kind'], by_key[k]['kind'])}"
            + ("  [needs records]" if by_key[k].get("needs_records") else ""),
        )
        info = by_key[choice]
        cols = st.columns(4)
        cols[0].metric("Answered by", KIND_LABEL.get(info["kind"], info["kind"]))
        cols[1].metric("Tool", info["target"] or "-")
        cols[2].metric("Reads school records", "yes" if info.get("needs_records") else "no")
        cols[3].metric("Uses class textbooks", "yes" if (info.get("uses_class_textbooks") or info.get("uses_class_library")) else "no")

        sample = PROMPTS.get(portal, {}).get(choice, "Help me with this.")
        st.session_state.setdefault(f"p_{portal}_{choice}", sample)
        prompt = st.text_area("Prompt (what the user types in the app)", height=110, key=f"p_{portal}_{choice}")

        if st.button("Send", type="primary"):
            body = {"prompt": prompt, "contextType": choice}
            if use_scope:
                body.update(standard_id=standard_id, subject_id=subject_id, medium=medium)
            if language != "(auto)":
                body["language"] = language
            if child_id:
                body["childId"] = child_id
            with st.spinner("Calling the service..."):
                resp, err, secs = call("POST", f"{prefix}/assist", json=body)
            st.session_state["last"] = {"body": body, "resp": resp, "err": err, "secs": secs, "portal": portal}

        last = st.session_state.get("last")
        if last and last["portal"] == portal:
            resp, err = last["resp"], last["err"]
            st.divider()
            if err:
                st.error(f"Request failed: {err}")
            elif not resp.ok:
                try:
                    detail = resp.json().get("detail", resp.text)
                except ValueError:
                    detail = resp.text
                st.warning(explain_error(resp.status_code, detail))
            else:
                data = resp.json()
                badge = "Grounded in textbooks" if data.get("grounded") else "General knowledge (not from textbooks)"
                if data.get("cached"):
                    source = "⚡ FROM CACHE - no LLM call, no OpenAI cost"
                elif data.get("mode"):
                    source = "🤖 Fresh answer from the LLM (now saved in the cache for next time)"
                else:
                    source = "🤖 Generated by the LLM (this screen is not cached)"
                st.success(
                    f"200 OK in {last['secs']:.1f}s  |  {source}  |  {data.get('tool_id') or 'tutor: ' + str(data.get('mode'))}  |  {badge}"
                )
                r_tab, o_tab, d_tab, c_tab, raw_tab = st.tabs(
                    ["Reply (what the app shows)", "Structured output", "Computed data", "Citations", "Raw JSON"]
                )
                with r_tab:
                    st.markdown(data.get("reply", ""))
                with o_tab:
                    st.caption("`output` - what the app can use to build its own screen instead of Markdown.")
                    st.json(data.get("output"))
                with d_tab:
                    if "data" in data:
                        st.caption("`data` - numbers computed in code from school records, not written by the model.")
                        st.json(data["data"])
                    else:
                        st.caption("This screen returns no computed data.")
                with c_tab:
                    cites = data.get("citations") or []
                    if not cites:
                        st.caption("No textbook sources used.")
                    for c in cites:
                        st.markdown(f"**{c.get('document_title')}**")
                        st.caption(c.get("content"))
                with raw_tab:
                    st.json(data)
            with st.expander("For the app developer: the exact request"):
                st.code(
                    f"curl -X POST {api_base}{prefix}/assist \\\n"
                    f"  -H 'Authorization: Bearer <JWT from backend-school>' \\\n"
                    f"  -H 'Content-Type: application/json' \\\n"
                    f"  -d '{json.dumps(last['body'], ensure_ascii=False)}'",
                    language="bash",
                )

# ---- Screen map ----------------------------------------------------------------------------------
with map_tab:
    st.caption("Everything the selected portal supports, for explaining coverage to the client.")
    code, contexts = fetch_contexts(api_base, token, f"{prefix}/context-types")
    if code == 200:
        counts: dict[str, int] = {}
        for c in contexts:
            counts[c["kind"]] = counts.get(c["kind"], 0) + 1
        st.write("  |  ".join(f"**{KIND_LABEL.get(k, k)}**: {n}" for k, n in counts.items()) + f"  |  **Total**: {len(contexts)}")
        st.dataframe(
            [
                {
                    "Screen (contextType)": c["contextType"],
                    "Answered by": KIND_LABEL.get(c["kind"], c["kind"]),
                    "Tool": c["target"],
                    "Needs school records": c.get("needs_records", False),
                    "Uses textbooks": bool(c.get("uses_class_textbooks") or c.get("uses_class_library")),
                }
                for c in sorted(contexts, key=lambda c: c["contextType"])
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.error(f"{code}: {contexts}")

# ---- Tool runner ---------------------------------------------------------------------------------
with tools_tab:
    st.caption("`GET /v1/tools` and `POST /v1/tools/run`: call a tool directly with structured JSON input.")
    resp, err, _ = call("GET", "/v1/tools")
    if err or not resp.ok:
        st.error(err or f"{resp.status_code}: {resp.text}")
    else:
        tools = resp.json()
        tool = st.selectbox("Tool", tools, format_func=lambda t: f"{t['id']}  -  {t['title']}")
        st.write(tool["description"])
        with st.expander("Input schema"):
            st.json(tool["input_schema"])
        raw = st.text_area(
            "Input (JSON)", value=json.dumps(TOOL_INPUTS.get(tool["id"], {}), indent=2, ensure_ascii=False),
            height=170, key=f"in_{tool['id']}",
        )
        if st.button("Run tool"):
            try:
                tool_input = json.loads(raw)
            except json.JSONDecodeError as exc:
                st.error(f"Input is not valid JSON: {exc}")
            else:
                payload = {"tool_id": tool["id"], "input": tool_input}
                if use_scope:
                    payload.update(standard_id=standard_id, subject_id=subject_id, medium=medium)
                if language != "(auto)":
                    payload["language"] = language
                with st.spinner("Running..."):
                    resp, err, secs = call("POST", "/v1/tools/run", json=payload)
                if err:
                    st.error(err)
                elif resp.ok:
                    st.success(f"200 OK in {secs:.1f}s")
                    st.json(resp.json())
                else:
                    st.warning(explain_error(resp.status_code, resp.text))

# ---- Health --------------------------------------------------------------------------------------
with health_tab:
    if st.button("Check /health"):
        resp, err, _ = call("GET", "/health")
        if err:
            st.error(err)
        else:
            st.write(resp.status_code)
            st.json(resp.json() if resp.ok else {"detail": resp.text})
