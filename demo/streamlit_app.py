"""Manual test console for the AI Tutor microservice.

Run with: streamlit run demo/streamlit_app.py
Not part of the microservice itself - a standalone client for exercising its API.
"""

import time

import jwt
import requests
import streamlit as st

st.set_page_config(page_title="AI Tutor - Test Console", page_icon="🎓", layout="wide")

with st.sidebar:
    st.header("Connection")
    api_base = st.text_input("API base URL", value="http://localhost:8000")

    st.header("Auth token")
    st.caption("Paste a real token from the ERP backend, or generate a test one below.")
    token_mode = st.radio(
        "Token source", ["Generate test token", "Paste token"], label_visibility="collapsed", key="token_mode"
    )

    if token_mode == "Generate test token":
        jwt_secret = st.text_input(
            "JWT secret (must match the API's JWT_ACCESS_SECRET)",
            type="password",
            value="demo-only-access-secret-not-for-real-use",
        )
        student_id = st.text_input("sub (student id)", value="test-student-1")
        role = st.selectbox("role", ["admin", "teacher", "student"])
        school_id = st.text_input("schoolId", value="school-demo")
        branch_id = st.text_input("branchId", value="branch-1")
        token = ""
        if jwt_secret:
            payload = {
                "sub": student_id,
                "email": f"{student_id}@example.com",
                "role": role,
                "schoolId": school_id,
                "branchId": branch_id,
                "tokenType": "access",
                "iat": int(time.time()),
                "exp": int(time.time()) + 3600,
            }
            token = jwt.encode(payload, jwt_secret, algorithm="HS256")
            st.text_area("Generated token", value=token, height=80)
        else:
            st.warning("Enter the JWT secret to generate a token.")
    else:
        token = st.text_area("Access token", height=80)

    token = "".join(token.split()) if token else token

    st.header("Scope")
    standard_id = st.text_input("standard_id", value="std-10-gseb")
    subject_id = st.text_input("subject_id (blank = whole class)", value="english")
    medium = st.selectbox("medium", ["english", "gujarati", "hindi"])


def auth_headers():
    return {"Authorization": f"Bearer {token}"} if token else {}


def call_api(method, path, **kwargs):
    try:
        resp = requests.request(method, f"{api_base}{path}", headers=auth_headers(), timeout=420, **kwargs)
        return resp
    except requests.RequestException as exc:
        st.error(f"Request failed: {exc}")
        return None


st.title("AI Tutor - Test Console")

health_tab, chat_tab, ingest_tab, voice_tab = st.tabs(["Health", "Chat", "Ingest Content", "Voice"])

with health_tab:
    if st.button("Check /health"):
        resp = call_api("GET", "/health")
        if resp is not None:
            st.write(resp.status_code, resp.json() if resp.ok else resp.text)

with chat_tab:
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if msg.get("citations"):
                with st.expander(f"{len(msg['citations'])} source citation(s)"):
                    for c in msg["citations"]:
                        st.markdown(f"**{c['document_title']}**")
                        st.caption(c["content"])

    question = st.chat_input("Ask a question about this standard/subject...")
    if question:
        st.session_state.chat_history.append({"role": "user", "content": question})
        if not token:
            st.error("No auth token set - fill in the sidebar first.")
        else:
            with st.spinner("Thinking... (can take a while on CPU-only setups)"):
                resp = call_api(
                    "POST",
                    "/chat",
                    json={"standard_id": standard_id, "subject_id": subject_id, "medium": medium, "question": question},
                )
            if resp is not None:
                if resp.ok:
                    data = resp.json()
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": data["answer"], "citations": data.get("citations", [])}
                    )
                else:
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": f"Error {resp.status_code}: {resp.text}"}
                    )
        st.rerun()

    if st.button("Clear conversation"):
        st.session_state.chat_history = []
        st.rerun()

with ingest_tab:
    st.subheader("Ingest raw text")
    with st.form("ingest_text_form"):
        title = st.text_input("Title", value="Untitled")
        content = st.text_area("Content", height=200)
        submitted = st.form_submit_button("Ingest text")
    if submitted:
        if not token:
            st.error("No auth token set - fill in the sidebar first.")
        elif not content.strip():
            st.error("Content cannot be empty.")
        else:
            with st.spinner("Embedding and storing..."):
                resp = call_api(
                    "POST",
                    "/ingest/text",
                    json={"title": title, "standard_id": standard_id, "subject_id": subject_id, "medium": medium, "content": content},
                )
            if resp is not None:
                st.write(resp.status_code, resp.json() if resp.ok else resp.text)

    st.divider()
    st.subheader("Ingest a file (PDF / DOCX / TXT)")
    file_title = st.text_input("File title", value="Untitled document", key="file_title")
    uploaded = st.file_uploader("Choose a file", type=["pdf", "docx", "txt"])
    if st.button("Ingest file") and uploaded is not None:
        if not token:
            st.error("No auth token set - fill in the sidebar first.")
        else:
            with st.spinner("Extracting, chunking, and embedding..."):
                resp = call_api(
                    "POST",
                    "/ingest/file",
                    data={"title": file_title, "standard_id": standard_id, "subject_id": subject_id, "medium": medium},
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                )
            if resp is not None:
                st.write(resp.status_code, resp.json() if resp.ok else resp.text)

    st.divider()
    st.subheader("Bulk-ingest several files (one subject)")
    st.caption("standard_id / subject_id / medium above apply to every file in this batch.")
    bulk_uploaded = st.file_uploader(
        "Choose multiple files", type=["pdf", "docx", "txt"], accept_multiple_files=True, key="bulk_files"
    )
    if st.button("Ingest batch") and bulk_uploaded:
        if not token:
            st.error("No auth token set - fill in the sidebar first.")
        else:
            with st.spinner(f"Processing {len(bulk_uploaded)} files..."):
                resp = call_api(
                    "POST",
                    "/ingest/bulk",
                    data={"standard_id": standard_id, "subject_id": subject_id, "medium": medium},
                    files=[("files", (f.name, f.getvalue(), f.type)) for f in bulk_uploaded],
                )
            if resp is not None:
                st.write(resp.status_code)
                if resp.ok:
                    body = resp.json()
                    for r in body["results"]:
                        icon = {"ingested": "✅", "skipped": "⚠️", "error": "❌"}.get(r["status"], "•")
                        detail = f" — {r['detail']}" if r.get("detail") else f" — {r.get('chunks_created')} chunks"
                        st.write(f"{icon} {r['filename']}: {r['status']}{detail}")
                else:
                    st.write(resp.text)

with voice_tab:
    st.subheader("Ask by voice")
    input_mode = st.radio(
        "Input method", ["Record from microphone", "Upload audio file"], horizontal=True, key="voice_input_mode"
    )

    audio_input_widget = getattr(st, "audio_input", None) or getattr(st, "experimental_audio_input", None)

    audio_file = None
    if input_mode == "Record from microphone":
        if audio_input_widget is None:
            st.error("This Streamlit version doesn't support microphone recording - upgrade streamlit.")
            recording = None
        else:
            recording = audio_input_widget("Record your question")
        if recording is not None:
            audio_file = recording
            st.audio(recording)
    else:
        audio_file = st.file_uploader("Upload a question as audio (wav/mp3/m4a)", type=["wav", "mp3", "m4a", "ogg"])

    if st.button("Ask") and audio_file is not None:
        if not token:
            st.error("No auth token set - fill in the sidebar first.")
        else:
            filename = getattr(audio_file, "name", None) or "recording.wav"
            content_type = getattr(audio_file, "type", None) or "audio/wav"
            with st.spinner("Transcribing, retrieving, answering, and synthesizing speech..."):
                resp = call_api(
                    "POST",
                    "/voice",
                    data={"standard_id": standard_id, "subject_id": subject_id, "medium": medium},
                    files={"audio": (filename, audio_file.getvalue(), content_type)},
                )
            if resp is not None:
                if resp.ok:
                    data = resp.json()
                    st.markdown(f"**Transcript:** {data['transcript']}")
                    st.markdown(f"**Answer:** {data['answer']}")
                    if data.get("citations"):
                        with st.expander(f"{len(data['citations'])} source citation(s)"):
                            for c in data["citations"]:
                                st.markdown(f"**{c['document_title']}**")
                                st.caption(c["content"])
                    if data.get("audio_base64"):
                        import base64

                        st.audio(base64.b64decode(data["audio_base64"]), format="audio/mp3")
                else:
                    st.error(f"Error {resp.status_code}: {resp.text}")
