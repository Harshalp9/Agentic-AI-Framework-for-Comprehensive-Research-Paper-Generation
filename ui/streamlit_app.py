import csv
import io
import json
import os
import re
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests
import streamlit as st
from langgraph.types import Command
from dotenv import load_dotenv

from ui import api_client

load_dotenv()

st.set_page_config(
    page_title="PaperForge AI",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# STYLE


st.markdown(
    """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2rem; max-width: 1250px;}

.pf-hero {
    padding: 28px 32px; border-radius: 20px; margin-bottom: 22px;
    background: linear-gradient(120deg, rgba(99,102,241,.22), rgba(236,72,153,.18) 55%, rgba(14,165,233,.16));
    border: 1px solid rgba(128,128,128,.28);
}
.pf-hero h1 {
    margin: 0; font-size: 2.3rem; font-weight: 800; letter-spacing: -.5px;
    background: linear-gradient(90deg, #6366f1, #ec4899);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.pf-hero p {margin: 6px 0 0 0; font-size: 1.02rem; opacity: .85;}

.pf-chips {margin: 6px 0 14px 0;}
.pf-chip {
    display: inline-block; padding: 6px 13px; margin: 3px 4px 3px 0; border-radius: 999px;
    font-size: .82rem; border: 1px solid rgba(128,128,128,.35); opacity: .7;
}
.pf-chip.done {background: rgba(34,197,94,.15); border-color: rgba(34,197,94,.55); opacity: 1;}
.pf-chip.active {
    background: rgba(99,102,241,.22); border-color: rgba(99,102,241,.9); opacity: 1;
    animation: pf-pulse 1.3s ease-in-out infinite;
}
@keyframes pf-pulse {
    0%,100% {box-shadow: 0 0 0 0 rgba(99,102,241,.45);}
    50% {box-shadow: 0 0 0 7px rgba(99,102,241,0);}
}

.pf-card {
    padding: 16px 18px; border-radius: 14px; border: 1px solid rgba(128,128,128,.28);
    background: rgba(128,128,128,.06); margin-bottom: 10px;
}
.pf-tag {
    display: inline-block; padding: 2px 10px; border-radius: 8px; font-size: .75rem;
    background: rgba(99,102,241,.16); margin-right: 6px;
}
.pf-ok {color: #22c55e; font-weight: 600;}
.pf-bad {color: #ef4444; font-weight: 600;}
div[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,.28); border-radius: 14px; padding: 12px 16px;
    background: rgba(128,128,128,.05);
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading PaperForge engine...")
def load_engine():
    """Load the local engine only when the API service is unavailable."""
    import paper

    return paper


MIN_RELEVANT_SOURCES = 15


# CONSTANTS


# The Writer exposes each approved body section as a separate progress stage.
STAGES = [
    ("supervisor", "Supervisor", "🧭"),
    ("project_understanding", "Understand", "🧠"),
    ("research_planner", "Plan", "🗺️"),
    ("literature_research", "Literature", "📚"),
    ("paper_filtering", "Filter", "🧹"),
    ("literature_analysis", "Analyze", "🔬"),
    ("literature_synthesis", "Synthesize", "🧾"),
    ("research_gap", "Gap", "🎯"),
    ("paper_outline", "Outline", "📝"),
    ("human_approval", "Approval", "🧑‍⚖️"),
    ("introduction", "Introduction", "✍️"),
    ("motivation", "Motivation", "✍️"),
    ("related_work", "Related Work", "✍️"),
    ("research_gaps", "Research Gaps", "✍️"),
    ("proposed_work", "Proposed Work", "✍️"),
    ("formula_writer", "Project Formulas", "∑"),
    ("results_and_discussion", "Results & Discussion", "✍️"),
    ("conclusion_and_future_work", "Conclusion & Future Work", "✍️"),
    ("abstract", "Abstract", "✍️"),
    ("citation_verification", "Citations", "🔗"),
    ("claim_verification", "Claims", "✅"),
    ("consistency_verification", "Consistency", "🧩"),
    ("review", "Review", "🔎"),
    ("revision", "Revision", "🔁"),
    ("formatting", "Format", "🎨"),
    ("humanizer", "Humanize", "✨"),
    ("final_validation", "Validate", "🛡️"),
    ("napkin_request", "Architecture diagram", "🖼️"),
    ("document_export", "Export", "📦"),
]
STAGE_IDS = [s[0] for s in STAGES]

NODE_TO_STAGE = {
    "semantic_scholar": "literature_research",
    "collect_literature": "literature_research",
    "napkin_tool": "napkin_request",
    "napkin_result": "napkin_request",
}
STAY_ON_STAGE = {"literature_research", "semantic_scholar", "writer", "formula_writer"}

NODE_LABELS = {
    "supervisor": "Supervisor",
    "project_understanding": "Project understanding",
    "research_planner": "Research planner",
    "literature_research": "Literature agent",
    "semantic_scholar": "Literature search",
    "collect_literature": "Literature collection",
    "paper_filtering": "Paper filtering and ranking",
    "literature_analysis": "Paper analysis",
    "literature_synthesis": "Literature synthesis",
    "research_gap": "Research gap analysis",
    "paper_outline": "Paper outline",
    "human_approval": "Human approval",
    "writer": "Writer",
    "formula_writer": "Project formula writing",
    "citation_verification": "Citation verification",
    "claim_verification": "Claim verification",
    "consistency_verification": "Consistency verification",
    "review": "Academic review",
    "revision": "Revision",
    "formatting": "Formatting",
    "humanizer": "Humanization",
    "final_validation": "Final validation",
    "napkin_request": "Architecture diagram request",
    "napkin_tool": "Diagram generation",
    "napkin_result": "Architecture diagram result",
    "document_export": "Document export",
}

EXAMPLE_TEMPLATE = """Research problem: [what problem does your project address?]

Objective: [what do you want to achieve?]

Proposed solution / method: [model, algorithm or system you built]

Dataset: [name, size, source, train/test split]

Setup details (folded into Result & Discussion): [hardware, hyperparameters, baselines, tools]

Evaluation metrics: [e.g. accuracy, F1, latency]

Actual results: [ONLY real numbers you measured, e.g. Accuracy = 91.2%]

Architecture / component flow: [components and how they interact]

Mathematical model / equations: [define variables and assumptions, if relevant]

Algorithm and implementation steps: [inputs, outputs, parameters, numbered steps]

Limitations: [known weaknesses]
"""

MIME = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".pdf": "application/pdf",
    ".tex": "text/plain",
    ".json": "application/json",
    ".md": "text/markdown",
}


# SESSION STATE


DEFAULTS = {
    "phase": "setup",        # setup | running | awaiting_approval | done | error
    "thread_id": None,
    "pending": None,         # next graph input to run
    "payload": None,         # interrupt payload for approval
    "seen": [],              # nodes completed
    "last": None,            # last completed node
    "log": [],               # (node, message)
    "revisions": 0,
    "error": None,
    "max_rev": 2,
    "description_text": "",
    "paper_metadata": {},
    "api_mode": False,
    "api_run_id": None,
    "api_event_cursor": 0,
    "state_error": None,
    "run_started_at": None,
    "duration_seconds": None,
    "evaluation_report": None,
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
if st.session_state.thread_id is None:
    st.session_state.thread_id = f"paperforge-{uuid.uuid4().hex[:10]}"

ss = st.session_state


def config() -> dict:
    return {"configurable": {"thread_id": ss.thread_id}, "recursion_limit": 200}


def graph_values() -> dict:
    if ss.api_mode and ss.api_run_id:
        try:
            ss.state_error = None
            return api_client.get_state(ss.api_run_id)
        except Exception as exc:  # noqa: BLE001
            ss.state_error = str(exc)
            return {}
    try:
        engine = load_engine()
        return dict(engine.app.get_state(config()).values or {})
    except Exception:  # noqa: BLE001
        ss.state_error = None
        return {}


def reset_all():
    for k, v in DEFAULTS.items():
        ss[k] = v if not isinstance(v, (list, dict)) else type(v)()
    ss.thread_id = f"paperforge-{uuid.uuid4().hex[:10]}"
    ss.description_text = ""



# HELPERS



def stage_of(node: str) -> str:
    return NODE_TO_STAGE.get(node, node)


def render_chips(seen: list, last: str | None) -> str:
    seen_stages = {stage_of(n) for n in seen}
    active = None
    if last:
        cur = stage_of(last)
        if last in STAY_ON_STAGE and cur in STAGE_IDS:
            active = cur
        elif cur in STAGE_IDS:
            i = STAGE_IDS.index(cur)
            active = STAGE_IDS[i + 1] if i + 1 < len(STAGE_IDS) else None
    else:
        active = STAGE_IDS[0]

    html = ['<div class="pf-chips">']
    for sid, label, icon in STAGES:
        cls = "active" if sid == active else ("done" if sid in seen_stages else "")
        html.append(f'<span class="pf-chip {cls}">{icon} {label}</span>')
    html.append("</div>")
    return "".join(html)


def progress_value(seen: list) -> float:
    idx = [STAGE_IDS.index(stage_of(n)) for n in seen if stage_of(n) in STAGE_IDS]
    return min(1.0, (max(idx) + 1) / len(STAGE_IDS)) if idx else 0.0


def summarize(node: str, upd) -> str:
    upd = upd if isinstance(upd, dict) else {}
    try:
        if node == "collect_literature":
            return f"{len(upd.get('literature_results', []))} papers retrieved"
        if node == "paper_filtering":
            return f"{len(upd.get('literature_results', []))} complete sources selected"
        if node == "literature_analysis":
            return f"{len(upd.get('literature_matrix', []))} papers analysed"
        if node == "literature_synthesis":
            return f"{len(upd.get('literature_synthesis', {}).get('themes', []))} literature themes"
        if node == "writer":
            done = upd.get("completed_sections", [])
            return f"wrote **{done[-1]}**" if done else "writing..."
        if node == "paper_outline":
            t = upd.get("title_candidates", [])
            return f"{len(t)} title candidates, {len(upd.get('paper_outline', {}).get('sections', []))} sections"
        if node == "citation_verification":
            return f"{len(upd.get('citation_issues', []))} citation issues"
        if node == "claim_verification":
            return f"{len(upd.get('claim_issues', []))} claim issues"
        if node == "consistency_verification":
            return f"{len(upd.get('consistency_issues', []))} consistency issues"
        if node == "review":
            return "approved" if upd.get("is_approved") else f"{len(upd.get('review_issues', []))} review issues"
        if node == "revision":
            return f"cycle {upd.get('revision_count', '?')}: {str(upd.get('review_feedback', ''))[:120]}"
        if node == "final_validation":
            return f"status: **{upd.get('final_validation_status', '?')}**"
        if node == "document_export":
            return f"{len(upd.get('output_files', []))} files"
    except Exception:  # noqa: BLE001
        pass
    return "done"


def _coerce(v: str):
    try:
        return float(v) if "." in v else int(v)
    except (ValueError, TypeError):
        return v


def safe_ui_error(value: object) -> str:
    message = str(value)
    message = re.sub(
        r"\b(?:mistral|gemini|gpt-\d+(?:\.\d+)*|claude)[-_][A-Za-z0-9.-]+\b",
        "[model]",
        message,
        flags=re.IGNORECASE,
    )
    message = re.sub(
        r"\b(?:paperforge\s+api|fastapi|mistral|gemini|google_genai|semantic scholar|napkin|openai|anthropic)\b",
        "generation service",
        message,
        flags=re.IGNORECASE,
    )
    configured_model = os.getenv("GEMINI_MODEL", "").strip()
    if configured_model:
        message = re.sub(re.escape(configured_model), "[model]", message, flags=re.IGNORECASE)
    return message


def parse_results_files(files) -> dict:
    out = {}
    for f in files or []:
        stem, raw = Path(f.name).stem, f.getvalue()
        if f.name.lower().endswith(".json"):
            out[stem] = json.loads(raw.decode("utf-8", "ignore"))
        else:
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8", "ignore")))
            out[stem] = [{k: _coerce(v) for k, v in row.items()} for row in reader]
    return out


def save_uploads(files) -> list[str]:
    paths = []
    folder = Path("uploads") / ss.thread_id
    folder.mkdir(parents=True, exist_ok=True)
    for f in files or []:
        p = folder / f.name
        p.write_bytes(f.getvalue())
        paths.append(str(p))
    return paths



# SIDEBAR



def render_sidebar():
    with st.sidebar:
        st.markdown("### 📄 PaperForge AI")
        st.caption("Evidence-grounded, multi-agent research paper generator")
        st.divider()

        st.markdown("**Settings**")
        ss.max_rev = st.slider(
            "Max revision cycles", 0, 4, ss.max_rev,
            help="How many times the Revision agent may rewrite before the paper is exported anyway.",
            disabled=ss.phase in ("running",),
        )
        st.divider()

        if ss.log:
            with st.expander("Activity log", expanded=False):
                for node, msg in ss.log[-40:]:
                    st.markdown(f"**{NODE_LABELS.get(node, node)}** - {msg}")

        if st.button("🔄 New project", use_container_width=True, disabled=ss.phase == "running"):
            reset_all()
            st.rerun()

        st.caption("Tip: don't click anything while the pipeline is running; it would interrupt the run.")



# VIEWS



def render_header():
    st.markdown(
        """
<div class="pf-hero">
  <h1>PaperForge AI</h1>
  <p>Describe your project. Agents plan, search the literature, write, verify every claim and citation, and export an IEEE-style paper.</p>
</div>
""",
        unsafe_allow_html=True,
    )


def view_setup():
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("1 · Describe your project")
        c1, c2 = st.columns([1, 1])
        if c1.button("📋 Load template", help="Fill the box with a fill-in-the-blanks template"):
            ss.description_text = EXAMPLE_TEMPLATE
            st.rerun()
        if c2.button("🧹 Clear"):
            ss.description_text = ""
            st.rerun()

        ss.description_text = st.text_area(
            "Project description",
            value=ss.description_text,
            height=330,
            placeholder="Problem, architecture, model/equations, algorithm steps, dataset, setup, metrics, real results, limitations...",
            label_visibility="collapsed",
        )
        st.caption(
            "The more concrete detail you give (especially **real results**), the less the paper "
            "will say \"information is missing\". Nothing is invented by the agents."
        )

    with right:
        st.subheader("2 · Evidence (optional)")
        proj_files = st.file_uploader(
            "Project files (notes, README, code, logs)",
            type=["txt", "md", "csv", "json", "py", "tex"],
            accept_multiple_files=True,
        )
        result_files = st.file_uploader(
            "Experimental data (CSV or JSON), used to ground the Result & Discussion section",
            type=["csv", "json"],
            accept_multiple_files=True,
            help="Each file becomes a named evidence source, e.g. metrics.csv -> 'metrics'.",
        )
        diagram_generation_configured = bool(os.getenv("NAPKIN_API_KEY", "").strip())
        generate_diagram = st.checkbox(
            "Generate architecture diagram",
            value=diagram_generation_configured,
            disabled=not diagram_generation_configured,
            help=(
                "When enabled, a diagram is created from the Proposed Work section "
                "after final validation."
                if diagram_generation_configured
                else "Diagram generation is not configured for this installation."
            ),
        )
        with st.expander("Advanced: paste results as JSON"):
            results_json = st.text_area(
                "actual_results JSON",
                value="",
                height=120,
                placeholder='{"model_metrics": [{"model": "A", "accuracy": 0.91}]}',
                label_visibility="collapsed",
            )
        with st.expander("IEEE author block (optional)"):
            st.caption("Leave blank to omit author details. Add one author per line as Name | Department | Institution | City, Country | email. Exports number each author and arrange them in three centered columns.")
            author_lines = st.text_area(
                "Authors", value="", height=100,
                placeholder="A. Researcher | Department of AI | Example University | Pune, India | a@example.edu",
            )

    st.divider()
    go = st.button("🚀 Generate paper", type="primary", use_container_width=True)

    if go:
        if len(ss.description_text.strip()) < 30:
            st.warning("Please describe your project in a bit more detail (at least a couple of sentences).")
            return
        try:
            actual = parse_results_files(result_files)
            if results_json.strip():
                extra = json.loads(results_json)
                if not isinstance(extra, dict):
                    raise ValueError("Pasted results must be a JSON object.")
                actual.update(extra)
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the experimental data: {exc}")
            return

        ss.pending = {
            "project_description": ss.description_text.strip(),
            "max_revisions": ss.max_rev,
            "uploaded_files": save_uploads(proj_files),
            "messages": [],
            "actual_results": actual,
            "paper_metadata": {"authors": [line.strip() for line in author_lines.splitlines() if line.strip()]},
            "generate_architecture_diagram": generate_diagram,
        }
        ss.seen, ss.last, ss.log, ss.revisions, ss.error = [], None, [], 0, None
        ss.phase = "running"
        ss.run_started_at = time.perf_counter()
        ss.duration_seconds = None
        ss.evaluation_report = None
        st.rerun()


def _run_local_pipeline(graph_input: dict):
    try:
        engine = load_engine()
        engine.MAX_REVISIONS = ss.max_rev
        with st.status("Agents are working... this can take several minutes", expanded=True):
            for chunk in engine.app.stream(graph_input, config=config(), stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        ss.payload = update[0].value
                        ss.phase = "awaiting_approval"
                        continue
                    display_node = node
                    if node == "writer" and isinstance(update, dict):
                        completed = update.get("completed_sections", [])
                        if completed:
                            display_node = completed[-1]
                    ss.seen.append(display_node)
                    ss.last = display_node
                    if node == "revision" and isinstance(update, dict):
                        ss.revisions = update.get("revision_count", ss.revisions)
                    message = summarize(node, update)
                    ss.log.append((node, message))
                    st.markdown(f"✔️ **{NODE_LABELS.get(node, node)}** - {message}")
                    st.progress(progress_value(ss.seen))
                    st.markdown(render_chips(ss.seen, ss.last), unsafe_allow_html=True)
        if ss.phase == "running":
            ss.phase = "done"
            if ss.run_started_at is not None:
                ss.duration_seconds = max(0.0, time.perf_counter() - ss.run_started_at)
    except Exception:  # noqa: BLE001
        ss.error = traceback.format_exc()
        ss.phase = "error"
    st.rerun()


def _record_api_events(events: list[dict]):
    for event in events:
        sequence = event.get("sequence", 0)
        if sequence <= ss.api_event_cursor:
            continue
        node = event.get("node", "workflow")
        message = event.get("message", "completed")
        ss.seen.append(node)
        ss.last = node
        ss.log.append((node, message))
        ss.api_event_cursor = sequence


@st.fragment(run_every="1s")
def _watch_api_run():
    st.subheader("⚙️ Pipeline running")
    try:
        status = api_client.get_run(ss.api_run_id)
    except (requests.ConnectionError, requests.Timeout):
        st.warning("Connection to the generation backend was interrupted. Reconnecting…")
        st.progress(progress_value(ss.seen))
        st.markdown(render_chips(ss.seen, ss.last), unsafe_allow_html=True)
        return
    except Exception as exc:  # noqa: BLE001
        ss.error = str(exc)
        ss.phase = "error"
        st.rerun(scope="app")
        return

    _record_api_events(status.get("events", []))
    if status.get("duration_seconds") is not None:
        ss.duration_seconds = status["duration_seconds"]
    st.progress(progress_value(ss.seen))
    st.markdown(render_chips(ss.seen, ss.last), unsafe_allow_html=True)
    if ss.log:
        node, message = ss.log[-1]
        st.info(f"Latest completed stage: **{NODE_LABELS.get(node, node)}** — {message}")
    else:
        st.info("Starting project analysis. The first progress update will appear when the first agent finishes.")

    run_status = status.get("status")
    if run_status == "awaiting_approval":
        ss.payload = status.get("approval") or {}
        if ss.last != "human_approval":
            ss.seen.append("human_approval")
        ss.last = "human_approval"
        ss.phase = "awaiting_approval"
        st.rerun(scope="app")
    elif run_status == "completed":
        ss.phase = "done"
        st.rerun(scope="app")
    elif run_status == "failed":
        ss.error = status.get("error") or "The backend workflow failed."
        ss.phase = "error"
        st.rerun(scope="app")


def run_pipeline():
    graph_input = ss.pending
    ss.pending = None

    if ss.api_mode and ss.api_run_id:
        if isinstance(graph_input, Command):
            try:
                api_client.approve_run(ss.api_run_id, graph_input.resume)
            except Exception as exc:  # noqa: BLE001
                ss.error = f"Could not resume the generation run: {exc}"
                ss.phase = "error"
                st.rerun()
                return
        _watch_api_run()
        return

    if graph_input is None:
        ss.phase = "setup"
        st.rerun()
        return

    st.subheader("⚙️ Pipeline running")
    st.caption(
        "The workflow reports progress after each agent finishes. Project analysis and literature searches "
        "can take a little while; this page should remain visible while they run."
    )
    st.progress(progress_value(ss.seen))
    st.markdown(render_chips(ss.seen, ss.last), unsafe_allow_html=True)

    # Use the API backend whenever it is reachable; preserve standalone use by
    # falling back locally only when no API server is listening.
    try:
        api_client.health_check()
    except (requests.ConnectionError, requests.Timeout):
        st.caption("The generation backend is unavailable; continuing with local execution.")
        _run_local_pipeline(graph_input)
        return
    except Exception as exc:  # noqa: BLE001
        ss.error = str(exc)
        ss.phase = "error"
        st.rerun()
        return

    try:
        run = api_client.create_run(
            {
                "project_description": graph_input["project_description"],
                "actual_results": graph_input.get("actual_results", {}),
                "authors": graph_input.get("paper_metadata", {}).get("authors", []),
                "generate_architecture_diagram": graph_input.get("generate_architecture_diagram", False),
                "max_revisions": ss.max_rev,
            },
            graph_input.get("uploaded_files", []),
        )
        ss.api_mode = True
        ss.api_run_id = run["run_id"]
        ss.api_event_cursor = 0
        ss.thread_id = ss.api_run_id
        _watch_api_run()
    except requests.ConnectionError as exc:
        ss.error = f"The generation run could not be submitted: {exc}"
        ss.phase = "error"
        st.rerun()
    except requests.Timeout as exc:
        ss.error = f"The generation service did not confirm the run submission in time: {exc}"
        ss.phase = "error"
        st.rerun()
    except Exception as exc:  # noqa: BLE001
        ss.error = str(exc)
        ss.phase = "error"
        st.rerun()


def view_approval():
    payload = ss.payload or {}
    vals = graph_values()
    if ss.state_error:
        st.warning(f"Could not fetch the approval context: {safe_ui_error(ss.state_error)}")
    outline = payload.get("paper_outline", {})
    titles = payload.get("title_candidates", [])

    st.subheader("🧑‍⚖️ Review the paper outline")
    st.markdown(
        '<div class="pf-card">The Writer will follow this outline exactly. '
        "Approve it, or reject with feedback and the planner will redo the plan and outline.</div>",
        unsafe_allow_html=True,
    )

    missing = vals.get("missing_information", [])
    if missing:
        with st.expander(f"⚠️ {len(missing)} pieces of project information are missing", expanded=False):
            for m in missing:
                st.markdown(f"- {m}")
            st.caption("Consider rejecting and adding these details for a stronger paper.")

    t1, t2, t3 = st.tabs(["📝 Outline", "🎯 Research gap", "📚 Literature found"])

    with t1:
        if outline.get("abstract_plan"):
            st.markdown(f"**Abstract plan:** {outline['abstract_plan']}")
        for s in outline.get("sections", []):
            with st.expander(f"{s.get('section_number', '')} {s.get('title', '')}".strip(), expanded=False):
                st.markdown(f"**Purpose:** {s.get('purpose', '')}")
                for kp in s.get("key_points", []):
                    st.markdown(f"- {kp}")
                if s.get("evidence_needed"):
                    st.markdown("**Evidence needed:** " + "; ".join(s["evidence_needed"]))
                if s.get("related_sources"):
                    st.markdown(
                        "".join(f'<span class="pf-tag">{r}</span>' for r in s["related_sources"]),
                        unsafe_allow_html=True,
                    )
        if outline.get("writing_notes"):
            with st.expander("Writing notes"):
                for n in outline["writing_notes"]:
                    st.markdown(f"- {n}")

    with t2:
        gap = vals.get("research_gap", {})
        if gap:
            st.markdown(f"**Overall gap:** {gap.get('overall_gap') or '_not established_'}")
            st.markdown(f"**Confidence:** {gap.get('confidence') or '_n/a_'}")
            for label, key in [
                ("Identified gaps", "identified_gaps"),
                ("Evidence", "gap_evidence"),
                ("Limitations of existing work", "limitations_of_existing_work"),
            ]:
                if gap.get(key):
                    st.markdown(f"**{label}**")
                    for it in gap[key]:
                        st.markdown(f"- {it}")
        else:
            st.info("No research gap information available.")

    with t3:
        papers = vals.get("literature_results", [])
        if not papers:
            st.warning("No papers were retrieved. Literature search returned no sources; citations will be unsupported.")
        elif len(papers) < MIN_RELEVANT_SOURCES:
            st.warning(f"{len(papers)} complete sources were selected; the target is 15. The system exhausted its retrieval attempts without fabricating references.")
        else:
            st.success(f"{len(papers)} complete, ranked sources are available for the literature review.")
        for p in papers:
            with st.expander(f"[{p.get('source_id')}] {p.get('title')} ({p.get('year')})"):
                st.caption(", ".join(p.get("authors", [])[:6]))
                st.write((p.get("abstract") or "_no abstract_")[:900])
                if p.get("url"):
                    st.markdown(f"[Open source]({p['url']})")

    st.divider()
    st.markdown("#### Your decision")
    chosen = None
    if titles:
        chosen = st.radio("Choose the paper title", titles, index=0)
    feedback = st.text_area(
        "Feedback (only needed if you reject)",
        placeholder="e.g. Add more detail to the Result and Discussion section; focus the gap on scalability...",
        height=90,
    )

    c1, c2 = st.columns(2)
    if c1.button("✅ Approve and write the paper", type="primary", use_container_width=True):
        resume = {"status": "approved", "feedback": ""}
        if chosen:
            resume["selected_title"] = chosen
        ss.pending = Command(resume=resume)
        ss.phase = "running"
        st.rerun()
    if c2.button("↩️ Reject and re-plan", use_container_width=True):
        if not feedback.strip():
            st.warning("Please tell the planner what to change.")
        else:
            ss.pending = Command(resume={"status": "rejected", "feedback": feedback.strip()})
            ss.phase = "running"
            st.rerun()


def _issue_table(label: str, issues: list):
    with st.expander(f"{label} ({len(issues)})", expanded=bool(issues)):
        if issues:
            rows = [i if isinstance(i, dict) else {"issue": str(i)} for i in issues]
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.success("No issues.")


QUALITY_RATINGS = {
    "Select a rating": None,
    "1 — Poor": 1,
    "2 — Fair": 2,
    "3 — Good": 3,
    "4 — Very good": 4,
    "5 — Excellent": 5,
}


def _save_local_evaluation(report: dict) -> str:
    project_root = Path(__file__).resolve().parents[1]
    output_dir = project_root / "outputs" / "evaluations"
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_run_id = re.sub(r"[^A-Za-z0-9_-]", "_", ss.thread_id)
    destination = output_dir / f"{safe_run_id}.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(destination)
    return str(destination.relative_to(project_root))


def _render_evaluation(vals: dict):
    if ss.api_mode and ss.api_run_id and ss.evaluation_report is None:
        try:
            ss.evaluation_report = api_client.get_evaluation(ss.api_run_id)
        except Exception:  # noqa: BLE001 - no evaluation exists yet
            pass

    report = ss.evaluation_report
    if report:
        quality_scores = report.get("quality_scores", {})
        quality_average = report.get("quality_average")
        equation_average = report.get("equation_average")
        equation_ratings = [
            row.get("reviewer_correctness_rating") for row in report.get("equations", [])
            if row.get("reviewer_correctness_rating") is not None
        ]
        if quality_average is None and quality_scores:
            quality_average = sum(quality_scores.values()) / len(quality_scores)
        if equation_average is None and equation_ratings:
            equation_average = sum(equation_ratings) / len(equation_ratings)
        quality_text = f"{quality_average:.2f} / 5" if quality_average is not None else "not scored"
        equation_text = f"{equation_average:.2f} / 5" if equation_average is not None else "not applicable"
        with st.container(border=True):
            st.success("Evaluation saved.")
            c1, c2, c3 = st.columns(3)
            c1.metric("End-to-end runtime", f"{report.get('duration_seconds', 0):.1f} s")
            c2.metric("Paper quality", quality_text)
            c3.metric("Equation correctness", equation_text)
            st.caption(f"Saved at {report.get('evaluated_at', 'unknown time')}")
            with st.expander("Evaluation details"):
                st.json(report)
            st.download_button(
                "Download evaluation report",
                json.dumps(report, indent=2, ensure_ascii=False),
                file_name=f"{ss.thread_id}_evaluation.json",
                mime="application/json",
                key="evaluation_report_download",
            )
        return

    duration = ss.duration_seconds
    if duration is None and ss.run_started_at is not None:
        duration = max(0.0, time.perf_counter() - ss.run_started_at)
    st.metric("End-to-end generation time", f"{duration:.1f} s" if duration is not None else "unavailable")
    st.caption("Runtime includes time waiting for outline approval. Quality and equation scores are reviewer ratings, not AI judgments.")

    formulas = vals.get("formula_records", [])
    if formulas:
        st.markdown("**Equation checks** — SymPy parsing and evidence-quote grounding are automatic. Rate whether each equation is mathematically correct for the implemented method and whether its assumptions are appropriate.")
    else:
        st.info("No evidence-supported equations were generated. Equation correctness is not applicable for this paper.")

    with st.form("paper_evaluation_form", border=True):
        st.markdown("**Paper quality** — rate each dimension from 1 (poor) to 5 (excellent).")
        quality_labels = [
            ("Completeness", "quality_completeness"),
            ("Clarity and coherence", "quality_clarity"),
            ("Alignment with project evidence", "quality_project_alignment"),
            ("Academic structure", "quality_academic_structure"),
        ]
        quality_choices: dict[str, str] = {}
        quality_cols = st.columns(2)
        for index, (label, key) in enumerate(quality_labels):
            quality_choices[key] = quality_cols[index % 2].selectbox(
                label, list(QUALITY_RATINGS), key=f"eval_{key}"
            )

        equation_choices = []
        for index, formula in enumerate(formulas, start=1):
            st.markdown(f"**Equation {index}: {formula.get('subsection_title', 'Implemented operation')}**")
            st.code(formula.get("equation", ""), language=None)
            st.caption(
                "SymPy parse: passed · Evidence quote: grounded · Symbols: "
                + (", ".join(formula.get("symbols", [])) or "none")
            )
            if formula.get("where"):
                st.caption(f"Definitions and assumptions: {formula['where']}")
            if formula.get("evidence_quote"):
                st.caption(f"Evidence: “{formula['evidence_quote']}”")
            equation_choices.append(st.selectbox(
                f"Equation {index} correctness", list(QUALITY_RATINGS), key=f"eval_equation_{index}"
            ))

        quality_notes = st.text_area("Paper quality notes (optional)", max_chars=3000, key="eval_quality_notes")
        equation_notes = st.text_area("Equation review notes (optional)", max_chars=3000, key="eval_equation_notes")
        submitted = st.form_submit_button("Save evaluation", type="primary")

    if submitted:
        if any(choice == "Select a rating" for choice in quality_choices.values()):
            st.error("Rate all four paper quality dimensions before saving.")
            return
        if any(choice == "Select a rating" for choice in equation_choices):
            st.error("Rate every generated equation before saving.")
            return
        scores = {key: QUALITY_RATINGS[choice] for key, choice in quality_choices.items()}
        ratings = [QUALITY_RATINGS[choice] for choice in equation_choices]
        payload = {
            **scores,
            "equation_ratings": ratings,
            "quality_notes": quality_notes.strip(),
            "equation_notes": equation_notes.strip(),
        }
        try:
            if ss.api_mode and ss.api_run_id:
                api_client.submit_evaluation(ss.api_run_id, payload)
                report = api_client.get_evaluation(ss.api_run_id)
            else:
                quality_result = {
                    "completeness": scores["quality_completeness"],
                    "clarity": scores["quality_clarity"],
                    "project_alignment": scores["quality_project_alignment"],
                    "academic_structure": scores["quality_academic_structure"],
                }
                report = {
                    "run_id": ss.thread_id,
                    "title": vals.get("selected_title"),
                    "evaluated_at": datetime.now(timezone.utc).isoformat(),
                    "duration_seconds": round(duration or 0.0, 3),
                    "quality_scores": quality_result,
                    "quality_average": round(sum(quality_result.values()) / len(quality_result), 2),
                    "quality_notes": quality_notes.strip(),
                    "equations": [
                        {**formula, "reviewer_correctness_rating": ratings[index]}
                        for index, formula in enumerate(formulas)
                    ],
                    "equation_average": round(sum(ratings) / len(ratings), 2) if ratings else None,
                    "equation_notes": equation_notes.strip(),
                }
                report["report_path"] = _save_local_evaluation(report)
            ss.evaluation_report = report
            st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not save the evaluation: {safe_ui_error(exc)}")


def view_results():
    vals = graph_values()
    status = vals.get("final_validation_status", "n/a")
    if ss.state_error:
        st.warning(f"Could not fetch the manuscript state: {safe_ui_error(ss.state_error)}")
    files = [
        path for path in vals.get("output_files", [])
        if isinstance(path, str) and (ss.api_mode or os.path.isfile(path))
    ]

    st.subheader("🎉 Your manuscript")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Validation", status.replace("_", " ").title() if status else "n/a")
    m2.metric("Papers retrieved", len(vals.get("literature_results", [])))
    m3.metric("Sources cited", len(vals.get("citation_records", [])))
    m4.metric("Revision cycles", vals.get("revision_count", 0))
    m5.metric("Files exported", len(files))

    if status != "pass":
        st.warning(
            "The manuscript was exported with unresolved validation issues. Review the "
            "**Verification** tab before using it."
        )
    if not vals.get("literature_results"):
        st.warning("No literature was retrieved, so citations could not be grounded.")

    tab_ms, tab_ver, tab_lit, tab_eval, tab_dl = st.tabs(["📄 Manuscript", "🔍 Verification", "📚 Literature", "📊 Evaluation", "⬇️ Downloads"])

    manuscript = vals.get("final_manuscript", "")
    with tab_ms:
        if manuscript:
            with st.container(border=True):
                st.markdown(manuscript)
        else:
            st.info("No manuscript was produced.")

    with tab_ver:
        _issue_table("Citation issues", vals.get("citation_issues", []))
        _issue_table("Claim issues", vals.get("claim_issues", []))
        _issue_table("Consistency issues", vals.get("consistency_issues", []))
        _issue_table("Review issues", vals.get("review_issues", []))
        _issue_table("Final validation issues", vals.get("final_validation_issues", []))
        if vals.get("final_validation_warnings"):
            st.info("Warnings: " + "; ".join(map(str, vals["final_validation_warnings"])))

    with tab_lit:
        papers = vals.get("literature_results", [])
        if not papers:
            st.info("No literature retrieved.")
        for p in papers:
            with st.expander(f"[{p.get('source_id')}] {p.get('title')} ({p.get('year')})"):
                st.caption(", ".join(p.get("authors", [])[:8]))
                st.write((p.get("abstract") or "_no abstract_")[:1200])
                if p.get("doi"):
                    st.markdown(f"DOI: `{p['doi']}`")
                if p.get("url"):
                    st.markdown(f"[Open source]({p['url']})")

    with tab_eval:
        _render_evaluation(vals)

    with tab_dl:
        st.markdown("Download the generated files:")
        cols = st.columns(3)
        i = 0
        for path in files:
            ext = Path(path).suffix.lower()
            if ext in MIME:
                try:
                    file_data = (
                        api_client.download_file(ss.api_run_id, Path(path).name)
                        if ss.api_mode
                        else Path(path).read_bytes()
                    )
                    cols[i % 3].download_button(
                        f"⬇️ {Path(path).name}", file_data, file_name=Path(path).name,
                        mime=MIME[ext], use_container_width=True, key=f"dl_{i}",
                    )
                    i += 1
                except Exception as exc:  # noqa: BLE001
                    st.warning(f"Could not load {Path(path).name}: {safe_ui_error(exc)}")
        if manuscript:
            cols[i % 3].download_button(
                "⬇️ manuscript.md", manuscript, file_name="manuscript.md",
                mime="text/markdown", use_container_width=True, key="dl_md",
            )
            i += 1
        report = {
            "citation_issues": vals.get("citation_issues", []),
            "claim_issues": vals.get("claim_issues", []),
            "consistency_issues": vals.get("consistency_issues", []),
            "review_issues": vals.get("review_issues", []),
            "final_validation_issues": vals.get("final_validation_issues", []),
            "verification_history": vals.get("verification_results", []),
        }
        cols[i % 3].download_button(
            "⬇️ verification_report.json", json.dumps(report, indent=2, default=str),
            file_name="verification_report.json", mime="application/json",
            use_container_width=True, key="dl_report",
        )
        if not files:
            st.info("DOCX/PDF/LaTeX files were not generated (export needs validation to pass or the revision cap to be reached).")

    st.divider()
    if st.button("✨ Start a new paper", type="primary"):
        reset_all()
        st.rerun()


def view_error():
    st.error("The pipeline stopped because of an error.")
    err = ss.error or ""
    hints = []
    if "429" in err or "rate" in err.lower():
        hints.append("The AI writing service is rate limiting requests. Wait a minute, then try again or lower its request rate in `.env`.")
    if "NOT_FOUND" in err or "404" in err:
        hints.append("The configured AI writing service could not find its selected model. Check the AI settings in `.env`.")
    if "API key" in err or "401" in err or "api_key" in err.lower():
        hints.append("Check your **API keys** in `.env`.")
    for h in hints:
        st.info(h)
    with st.expander("Technical details", expanded=not hints):
        st.code(safe_ui_error(err))
    c1, c2 = st.columns(2)
    if c1.button("🔁 Back to setup", use_container_width=True):
        ss.phase = "setup"
        ss.error = None
        ss.pending = None
        ss.thread_id = f"paperforge-{uuid.uuid4().hex[:10]}"
        ss.api_mode = False
        ss.api_run_id = None
        ss.api_event_cursor = 0
        ss.seen, ss.last, ss.log = [], None, []
        st.rerun()
    if c2.button("🔄 New project", use_container_width=True):
        reset_all()
        st.rerun()



# MAIN


render_header()
render_sidebar()

if ss.phase == "setup":
    view_setup()
elif ss.phase == "running":
    run_pipeline()
elif ss.phase == "awaiting_approval":
    st.markdown(render_chips(ss.seen, ss.last), unsafe_allow_html=True)
    view_approval()
elif ss.phase == "done":
    st.markdown(render_chips(ss.seen, "document_export"), unsafe_allow_html=True)
    view_results()
elif ss.phase == "error":
    view_error()
