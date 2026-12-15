"""Retrieval inspector: watch the retrieval evaluation run, see exactly what was retrieved for every question,
compare runs, and try your own question.

    streamlit run demo/retrieval_inspector.py --server.port 8502

Free and local: it launches scripts/eval_retrieval.py and scripts/retrieve_probe.py as separate processes (one per
embedding setup, so each gets the right database and model) and reads their output. Every run is saved under
eval_runs/ in the project folder. Running the OpenAI setup costs a fraction of a cent (it embeds each question).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "eval_runs"
RUNS.mkdir(exist_ok=True)

DB_URL = "postgresql+asyncpg://ai_tutor:ai_tutor@localhost:5432/{db}"
SETUPS = {
    "OpenAI text-embedding-3-small": {"DATABASE_URL": DB_URL.format(db="ai_tutor_openai"), "EMBEDDING_DIM": "1536",
                                      "EMBEDDINGS_PROVIDER": "openai", "tag": "openai"},
    "Local multilingual-e5-small": {"DATABASE_URL": DB_URL.format(db="ai_tutor"), "EMBEDDING_DIM": "384",
                                    "EMBEDDINGS_PROVIDER": "sentence_transformers",
                                    "SENTENCE_TRANSFORMERS_MODEL": "intfloat/multilingual-e5-small", "tag": "e5"},
}

st.set_page_config(page_title="Retrieval inspector", page_icon="🔎", layout="wide")
st.title("🔎 Retrieval inspector")
st.caption("Does the tutor find the right chapter? Run a question set, see each retrieved passage, compare runs.")


def env_for(setup: str) -> dict:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env.update({k: v for k, v in SETUPS[setup].items() if k != "tag"})
    return env


def read_run(path: Path) -> dict:
    run = {"start": None, "questions": [], "controls": [], "summary": None}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        kind = rec["type"]
        if kind == "start":
            run["start"] = rec
        elif kind == "question":
            run["questions"].append(rec)
        elif kind == "control":
            run["controls"].append(rec)
        elif kind == "summary":
            run["summary"] = rec
    return run


def mark(rank) -> str:
    return "✅ 1st" if rank == 1 else (f"🟡 {rank}th" if rank and rank <= 5 else "❌ miss")


def metrics(questions: list[dict]) -> dict:
    n = len(questions)
    if not n:
        return {"n": 0}
    ranks = [q["rank"] for q in questions]
    out = {"n": n}
    for k in (1, 3, 5):
        out[f"top-{k}"] = f"{100 * sum(1 for r in ranks if r and r <= k) / n:.1f}%"
    out["MRR"] = f"{sum(1 / r for r in ranks if r) / n:.3f}"
    return out


def show_question(q: dict) -> None:
    st.markdown(f"**Question:** {q['question']}")
    st.markdown(f"**Expected chapter:** `{q['expected']}` &nbsp;|&nbsp; **Result:** {mark(q['rank'])} &nbsp;|&nbsp; "
                f"subject `{q['subject']}`, {q.get('seconds', '?')} s")
    for i, r in enumerate(q["results"], start=1):
        right = r["chapter"] == q["expected"]
        with st.expander(f"{'✅' if right else '▫️'} #{i}  {r['chapter']}   (distance {r['distance']})", expanded=right and i <= 2):
            st.caption(r["title"])
            st.write(r["content"])
            st.progress(max(0.0, min(1.0, 1 - r["distance"])), text=f"similarity {1 - r['distance']:.2f}")


run_tab, compare_tab, try_tab = st.tabs(["▶ Run an evaluation", "⇄ Compare runs", "💬 Try a question"])

# --------------------------------------------------------------------------------------------- run
with run_tab:
    sets = sorted((ROOT / "scripts").glob("eval_questions_*.jsonl"))
    c1, c2, c3 = st.columns([2, 3, 1])
    setup = c1.selectbox("Embedding setup", list(SETUPS))
    qfile = c2.selectbox("Question set", sets, format_func=lambda p: p.name)
    top_k = c3.number_input("Top-k", 3, 10, 5)
    board = "cbse" if "cbse" in qfile.name else "gseb"
    st.caption(f"Board `{board}` (from the file name). OpenAI setup: ~$0.0001 per run. Local setup needs the e5 model "
               "(first run loads it, ~20 s).")

    if st.button("Run evaluation", type="primary"):
        out = RUNS / f"{time.strftime('%Y%m%d_%H%M%S')}__{SETUPS[setup]['tag']}__{qfile.stem.replace('eval_questions_', '')}.jsonl"
        proc = subprocess.Popen(
            [sys.executable, str(ROOT / "scripts" / "eval_retrieval.py"), "--questions", str(qfile), "--board", board,
             "--top-k", str(top_k), "--details-out", str(out)],
            cwd=ROOT, env=env_for(setup), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")
        bar, live, table = st.progress(0.0, text="starting..."), st.empty(), st.empty()
        while True:
            done = proc.poll() is not None
            if out.exists():
                run = read_run(out)
                if run["start"]:
                    total = run["start"]["n_questions"]
                    bar.progress(min(1.0, len(run["questions"]) / max(total, 1)),
                                 text=f"{len(run['questions'])}/{total} questions   ({run['start']['model']})")
                    live.write(metrics(run["questions"]))
                    table.dataframe([{"#": q["i"], "result": mark(q["rank"]), "subject": q["subject"],
                                      "expected": q["expected"], "top result": (q["results"][0]["chapter"] if q["results"] else "-"),
                                      "question": q["question"]} for q in run["questions"]], hide_index=True, use_container_width=True)
            if done:
                break
            time.sleep(0.7)
        if proc.returncode != 0:
            st.error("The evaluation process failed:")
            st.code(proc.stdout.read()[-3000:] if proc.stdout else "")
        else:
            st.success(f"Done. Saved as {out.name}")
            st.session_state["last_run"] = str(out)

    last = st.session_state.get("last_run")
    saved = sorted(RUNS.glob("*.jsonl"), reverse=True)
    pick = st.selectbox("Inspect a saved run", saved, index=(saved.index(Path(last)) if last and Path(last) in saved else 0) if saved else None,
                        format_func=lambda p: p.name) if saved else None
    if pick:
        run = read_run(pick)
        if run["summary"]:
            st.subheader("Summary")
            st.write(run["summary"]["overall"])
            st.dataframe([{"subject": s, **m} for s, m in run["summary"]["by_subject"].items()], hide_index=True)
            cut = run["summary"]["cutoff"]
            st.caption(f"Distance check (relevant vs off-topic): {cut}")
        misses = [q for q in run["questions"] if not q["rank"] or q["rank"] > 3]
        show = st.radio("Show", ["Misses (not in top 3)", "All questions"], horizontal=True)
        for q in (misses if show.startswith("Misses") else run["questions"]):
            with st.expander(f"{mark(q['rank'])}   {q['question']}"):
                show_question(q)
        if run["controls"]:
            st.subheader("Off-topic control questions (should be far away)")
            st.dataframe([{"question": c["question"], "distance to nearest chunk": c["distance"], "nearest chapter": c["top_title"]}
                          for c in run["controls"]], hide_index=True, use_container_width=True)

# ----------------------------------------------------------------------------------------- compare
with compare_tab:
    saved = sorted(RUNS.glob("*.jsonl"), reverse=True)
    if len(saved) < 2:
        st.info("Run at least two evaluations (for example the same question set with each embedding setup) to compare them.")
    else:
        a_col, b_col = st.columns(2)
        a_path = a_col.selectbox("Run A", saved, format_func=lambda p: p.name, key="a")
        b_path = b_col.selectbox("Run B", saved, index=1, format_func=lambda p: p.name, key="b")
        a, b = read_run(a_path), read_run(b_path)
        st.dataframe([{"run": "A", "model": a["start"]["model"], **metrics(a["questions"])},
                      {"run": "B", "model": b["start"]["model"], **metrics(b["questions"])}], hide_index=True)
        bq = {q["question"]: q for q in b["questions"]}
        diffs = [(q, bq[q["question"]]) for q in a["questions"] if q["question"] in bq and q["rank"] != bq[q["question"]]["rank"]]
        st.subheader(f"Questions where A and B differ ({len(diffs)})")
        for qa, qb in diffs:
            with st.expander(f"A {mark(qa['rank'])}   vs   B {mark(qb['rank'])}   {qa['question']}"):
                left, right = st.columns(2)
                with left:
                    st.markdown("**A**"); show_question(qa)
                with right:
                    st.markdown("**B**"); show_question(qb)

# ------------------------------------------------------------------------------------------- probe
with try_tab:
    p1, p2 = st.columns([3, 2])
    q_text = p1.text_input("Your question", "What is Ohm's law and what is resistance?")
    setup2 = p2.selectbox("Embedding setup", list(SETUPS), key="probe_setup")
    d1, d2, d3, d4 = st.columns(4)
    std = d1.selectbox("Class", ["std-10-cbse", "std-10-gseb"])  # Std 10 is what is loaded so far
    med = d2.selectbox("Medium", ["english", "hindi", "gujarati"])
    subj = d3.text_input("Subject (blank = whole class)", "science")
    k = d4.number_input("Results", 1, 10, 5)
    if st.button("Retrieve"):
        with st.spinner("Searching..."):
            res = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "retrieve_probe.py"), "--question", q_text, "--standard-id", std,
                 "--medium", med, "--top-k", str(k)] + (["--subject", subj] if subj.strip() else []),
                cwd=ROOT, env=env_for(setup2), capture_output=True, text=True, encoding="utf-8")
        if res.returncode != 0:
            st.error("Search failed")
            st.code((res.stderr or res.stdout)[-2500:])
        else:
            data = json.loads(res.stdout.strip().splitlines()[-1])
            st.caption(f"model: {data['model']}")
            if not data["results"]:
                st.warning("Nothing found for that class, medium and subject.")
            for i, r in enumerate(data["results"], start=1):
                with st.expander(f"#{i}  {r['chapter']}   (distance {r['distance']})", expanded=i <= 2):
                    st.caption(r["title"])
                    st.write(r["content"])
