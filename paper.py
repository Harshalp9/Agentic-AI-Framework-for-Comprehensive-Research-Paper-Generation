import json
import logging
import os
import operator
import re
import ast
import warnings
import time
from datetime import date, datetime, timezone
from typing import Annotated, Any, TypedDict

import httpx
import sympy as sp
from dotenv import load_dotenv

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.exceptions import OutputParserException
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import Command, RetryPolicy, interrupt

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from reportlab.lib.pagesizes import A4
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.platypus import Image as ReportLabImage

from tools import generate_napkin_visual, search_arxiv, search_semantic_scholar
from humanizer_client import humanize_text

from schemas import (
    ProjectProfile,
    ResearchPlan,
    LiteratureAnalysis,
    LiteratureAnalysisReport,
    LiteratureSynthesis,
    ResearchGap,
    OutlineSection,
    PaperOutline,
    OutlineReview,
    WrittenSection,
    FormulaDraft,
    FormulaSet,
    CitationVerificationResult,
    CitationVerificationReport,
    ClaimVerificationResult,
    ClaimVerificationReport,
    ConsistencyVerificationResult,
    ConsistencyVerificationReport,
    ReviewIssue,
    ReviewReport,
    RevisionResult,
    FormattingResult,
    FinalValidationResult,
    PaperEvaluationReport,
)

load_dotenv()

warnings.filterwarnings("ignore", message=".*fixed sampling defaults.*")


# CONFIG


MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "2"))
MAX_TOOL_MESSAGES = 8          # cap on literature-search tool rounds
MIN_RELEVANT_SOURCES = 15
MAX_CHARS = int(os.getenv("MAX_PROMPT_CHARS", "14000"))
MANUSCRIPT_CHARS = 40000


# MODELS (Google Gemini for generation; Groq for verification; Mistral for evaluation)


class LLMErrorLogger(BaseCallbackHandler):
    """Prints a concise provider error when an LLM request fails."""

    def __init__(self, name: str):
        self.name = name

    def on_llm_error(self, error, **kwargs):
        detail = getattr(error, "body", None)
        if detail is None:
            response = getattr(error, "response", None)
            detail = getattr(response, "text", None) or str(error)
        if isinstance(detail, (dict, list)):
            detail = json.dumps(detail, ensure_ascii=False)
        print(f"[{self.name} error] {type(error).__name__}: {str(detail)[:1000]}")


generation_rate_limiter = InMemoryRateLimiter(
    requests_per_second=float(os.getenv("GENERATION_RPS", "0.2")),
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)

writer_model = ChatGoogleGenerativeAI(
    model=os.getenv("GOOGLE_MODEL", "gemini-3.5-flash-lite").strip(),
    temperature=0.1,
    rate_limiter=generation_rate_limiter,
    max_retries=2,
    callbacks=[LLMErrorLogger("google")],
)

groq_verifier_model = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip(),
    timeout=float(os.getenv("GROQ_TIMEOUT_SECONDS", "120")),
    max_retries=2,
    callbacks=[LLMErrorLogger("groq")],
)
mistral_evaluation_model = ChatMistralAI(
    model=os.getenv("MISTRAL_MODEL", "mistral-small-latest").strip(),
    max_retries=2,
    callbacks=[LLMErrorLogger("mistral")],
)

# Keep both tools available centrally, but expose only the relevant tool to
# each model so literature research cannot trigger diagram generation.
tools = [search_semantic_scholar, search_arxiv, generate_napkin_visual]
tool_llm = writer_model
llm_with_tools = tool_llm.bind_tools([search_semantic_scholar, search_arxiv])
napkin_llm_with_tools = tool_llm.bind_tools([generate_napkin_visual])


def structured(schema):
    """Structured-output chain for the configured writing and planning model."""
    return writer_model.with_structured_output(schema)


def groq_structured(schema):
    """Structured-output chain for Groq verification agents."""
    return groq_verifier_model.with_structured_output(
        schema,
        method="json_schema",
        strict=False,
    ).with_retry(
        retry_if_exception_type=(OutputParserException,),
        stop_after_attempt=2,
    )


def _should_retry(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (408, 409, 429, 500, 502, 503, 504)
    retryable_status_codes = (408, 409, 429, 500, 502, 503, 504)
    for attr in ("status_code", "code"):
        status_code = getattr(exc, attr, None)
        if status_code in retryable_status_codes:
            return True
    response = getattr(exc, "response", None)
    response_status = getattr(response, "status_code", None)
    if response_status in retryable_status_codes:
        return True
    return isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError))


RETRY = RetryPolicy(
    max_attempts=3,
    initial_interval=5.0,
    backoff_factor=2.0,
    max_interval=60.0,
    retry_on=_should_retry,
)


# HELPERS



def _txt(x: Any, limit: int = MAX_CHARS) -> str:
    """Stringify and truncate so prompts stay within token limits."""
    s = x if isinstance(x, str) else json.dumps(x, indent=1, ensure_ascii=False, default=str)
    return s if len(s) <= limit else s[:limit] + "\n...[truncated]"


def run_agent(llm, system: str, parts: dict[str, Any], limit: int = MAX_CHARS) -> dict:
    human = "\n\n".join(f"===== {k} =====\n{_txt(v, limit)}" for k, v in parts.items())
    result = llm.invoke([
        SystemMessage(content=f"{SUPERVISOR_PROMPT}\n\nSPECIALIST ROLE:\n{system}"),
        HumanMessage(content=human),
    ])
    return result.model_dump()


SECTION_ORDER = [
    ("Introduction", "introduction"),
    ("Motivation", "motivation"),
    ("Related Work", "related_work"),
    ("Research Gaps", "research_gaps"),
    ("Proposed Work", "proposed_work"),
    ("Results and Discussion", "results_and_discussion"),
    ("Conclusion and Future Work", "conclusion_and_future_work"),
]
SECTION_KEYS = [k for _, k in SECTION_ORDER]

_KEY_MAP = {
    "abstract": "abstract",
    "introduction": "introduction",
    "motivation": "motivation",
    "literature review": "related_work",
    "literature_review": "related_work",
    "related work": "related_work",
    "related_work": "related_work",
    "background": "related_work",
    "research gap": "research_gaps",
    "research gaps": "research_gaps",
    "research_gap": "research_gaps",
    "research_gaps": "research_gaps",
    "methodology": "proposed_work",
    "methods": "proposed_work",
    "method": "proposed_work",
    "materials and methods": "proposed_work",
    "proposed work": "proposed_work",
    "proposed_work": "proposed_work",
    "results": "results_and_discussion",
    "result": "results_and_discussion",
    "results and analysis": "results_and_discussion",
    "discussion": "results_and_discussion",
    "results and discussion": "results_and_discussion",
    "result and discussion": "results_and_discussion",
    "results_discussion": "results_and_discussion",
    "result_and_discussion": "results_and_discussion",
    "conclusion": "conclusion_and_future_work",
    "conclusions": "conclusion_and_future_work",
    "future scope": "conclusion_and_future_work",
    "future work": "conclusion_and_future_work",
    "conclusion and future work": "conclusion_and_future_work",
    "conclusion_and_future_work": "conclusion_and_future_work",
}


def section_key(title: str) -> str:
    """Map an outline section title to its manuscript state key, or '' if unsupported."""
    t = re.sub(r"^\s*([0-9]+|[ivxIVX]+)[\.\)]\s*", "", title or "").strip().lower()
    return _KEY_MAP.get(t, "")


def build_manuscript(state: dict, limit: int = MANUSCRIPT_CHARS) -> str:
    parts = []
    for title, key in [("Abstract", "abstract")] + SECTION_ORDER:
        content = state.get(key, "")
        if content:
            parts.append(f"===== {title} =====\n\n{content}\n")
    if not parts:
        return "No manuscript sections are currently available."
    return _txt("\n".join(parts), limit)


def _read_uploaded(files: list[str], per_file: int = 8000) -> str:
    out = []
    for path in files or []:
        if os.path.isfile(path) and path.lower().endswith(
            (".txt", ".md", ".csv", ".json", ".py", ".tex")
        ):
            try:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    out.append(f"--- {path} ---\n{f.read()[:per_file]}")
                continue
            except OSError:
                pass
        out.append(f"--- {path} (content not read) ---")
    return "\n\n".join(out)


def literature_brief(state: dict, abstract_chars: int = 500) -> list[dict]:
    brief = []
    for p in state.get("literature_results", []):
        brief.append(
            {
                "source_id": p.get("source_id"),
                "title": p.get("title"),
                "authors": p.get("authors"),
                "year": p.get("year"),
                "doi": p.get("doi"),
                "venue": p.get("venue"),
                "volume": p.get("volume"),
                "issue": p.get("issue"),
                "pages": p.get("pages"),
                "url": p.get("url"),
                "citation_count": p.get("citation_count", 0),
                "abstract": (p.get("abstract") or "")[:abstract_chars],
            }
        )
    return brief


NO_INVENTION = """
GLOBAL RULES (apply to everything below):
- Use ONLY information present in the supplied input. Never invent facts, numbers,
  datasets, algorithms, metrics, results, papers, authors, DOIs, URLs or citations.
- If information is missing, say it is missing; do not fill it with assumptions.
- Do not exaggerate novelty.
"""


# STATE



class ResearchState(TypedDict, total=False):
    # Input
    project_description: str
    max_revisions: int
    uploaded_files: list[str]
    output_dir: str
    messages: Annotated[list, add_messages]

    # Understanding / planning
    project_profile: dict[str, Any]
    missing_information: list[str]
    confirmed_facts: list[str]
    uncertain_facts: list[str]
    research_problem: str
    research_objectives: list[str]
    research_contributions: list[str]
    research_plan: dict[str, Any]
    paper_outline: dict[str, Any]

    # Literature
    literature_results: list[dict[str, Any]]
    literature_matrix: list[dict[str, Any]]
    literature_synthesis: dict[str, Any]
    research_gap: dict[str, Any]

    # Human approval
    approval_status: str
    approval_feedback: str
    outline_review_status: str
    outline_review_feedback: str
    outline_review_iteration: int
    outline_review_assessments: dict[str, str]

    # Writing
    completed_sections: list[str]
    formula_writer_pending: bool
    title_candidates: list[str]
    selected_title: str
    abstract: str
    index_terms: list[str]
    introduction: str
    motivation: str
    related_work: str
    research_gaps: str
    proposed_work: str
    results_and_discussion: str
    conclusion_and_future_work: str
    formula_records: list[dict[str, Any]]
    references: list[dict[str, Any]]

    # Verified experimental data supplied by the user
    actual_results: dict[str, Any]
    paper_metadata: dict[str, Any]

    # Verification
    citation_feedback: str
    claim_feedback: str
    consistency_feedback: str
    # reducer: verification history accumulates instead of being overwritten
    verification_results: Annotated[list[dict[str, Any]], operator.add]
    citation_verification_results: list[dict[str, Any]]
    citation_records: list[dict[str, Any]]
    citation_issues: list[dict[str, Any]]
    claim_issues: list[dict[str, Any]]
    consistency_issues: list[dict[str, Any]]
    review_issues: list[dict[str, Any]]

    # Review / control
    review_feedback: str
    revision_count: int
    is_approved: bool
    current_stage: str
    supervisor_guidance: str
    final_validation_status: str
    final_validation_issues: list[str]
    final_validation_warnings: list[str]
    paper_evaluation: dict[str, Any]

    # Output
    final_manuscript: str
    output_files: list[str]
    generate_architecture_diagram: bool
    architecture_diagram: str



# 1. SUPERVISOR

SUPERVISOR_PROMPT = """You are PaperForge AI's Supervisor Agent. 
Coordinate the existing workflow specialists; do not invent agents, tools, capabilities, or routes. 
Follow the graph's stage order: project understanding, planning, literature searches via Semantic Scholar and arXiv, literature analysis, gap identification, outline review and human approval, drafting, verification, review and revision, formatting, final validation, automated Mistral evaluation, then export.
Use the human approval interrupt before drafting and pass outline feedback through the supported revision flow. Keep confirmed, uncertain, and missing information distinct. Treat the user's description, uploaded evidence, and supplied results as sources of truth. 
Never invent methods, datasets, results, papers, authors, citations, or bibliographic details. Literature searches must use the available Semantic Scholar and arXiv tools. Complete citation, claim, consistency, and review checks; respect the configured revision limit. Use humanization and diagram generation only when configured or enabled, never in place of verification.
Make missing inputs and unresolved validation issues visible. Export only after final validation, and report export failures accurately. Your role is orchestration, not content fabrication."""



def supervisor_node(state: ResearchState) -> dict:
    print("\n--- [Stage 1] Supervisor ---")
    return {
        "current_stage": "onboarding",
        "revision_count": state.get("revision_count", 0),
        "supervisor_guidance": SUPERVISOR_PROMPT,
    }



# 2. PROJECT UNDERSTANDING





project_understanding_llm = structured(ProjectProfile)

PROJECT_UNDERSTANDING_PROMPT = NO_INVENTION + """
You are the Project Understanding Agent of PaperForge AI.
Understand the user's research project before any planning or writing begins.
Extract only explicitly available information about: title/topic, research problem,
domain, motivation, objective, proposed solution, methodology, dataset and size,
input/output, algorithms/models, frameworks, preprocessing, training methodology,
experimental setup (datasets, splits, hardware, software, hyperparameters,
baselines, evaluation protocol - to be folded into Result and Discussion later),
evaluation metrics, actual results, expected contribution, limitations, hardware,
software, and deployment details.
Separate information into:
- confirmed_facts: clearly provided by the user
- uncertain_facts: unclear or ambiguous
- missing_information: required for a paper but not provided
Leave unknown fields empty.
"""


def project_understanding_node(state: ResearchState) -> dict:
    print("\n--- [Stage 2] Project Understanding ---")
    messages = state.get("messages", [])
    latest = messages[-1].content if messages and hasattr(messages[-1], "content") else ""
    profile = run_agent(
        project_understanding_llm,
        PROJECT_UNDERSTANDING_PROMPT,
        {
            "USER PROJECT DESCRIPTION": state.get("project_description", ""),
            "LATEST USER MESSAGE": latest,
            "UPLOADED PROJECT FILES": _read_uploaded(state.get("uploaded_files", [])),
        },
    )
    return {
        "project_profile": profile,
        "research_problem": profile["research_problem"],
        "research_objectives": [profile["objective"]] if profile["objective"] else [],
        "missing_information": profile["missing_information"],
        "confirmed_facts": profile["confirmed_facts"],
        "uncertain_facts": profile["uncertain_facts"],
    }



# 3. RESEARCH PLANNER





research_planner_llm = structured(ResearchPlan)

RESEARCH_PLANNER_PROMPT = NO_INVENTION + """
You are the Research Planner Agent of PaperForge AI.
Create a research plan based ONLY on the project information provided.
Determine: the research problem, objectives, research questions, expected
contributions, methodology (only what is already described), evaluation strategy,
literature topics to investigate, evidence required, and stated limitations.
- Do not claim novelty and do not identify a research gap (a later agent does that).
- Do not search for papers.
- Make literature_topics and research_questions specific enough to generate good
  academic search queries.
- If HUMAN FEEDBACK on a previous outline is provided, revise the plan to address it.
"""


def research_planner_node(state: ResearchState) -> dict:
    print("\n--- [Stage 3] Research Planner ---")
    plan = run_agent(
        research_planner_llm,
        RESEARCH_PLANNER_PROMPT,
        {
            "PROJECT PROFILE": state.get("project_profile", {}),
            "CONFIRMED FACTS": state.get("confirmed_facts", []),
            "UNCERTAIN FACTS": state.get("uncertain_facts", []),
            "MISSING INFORMATION": state.get("missing_information", []),
            "FEEDBACK ON PREVIOUS OUTLINE": "\n\n".join(
                part for part in (state.get("outline_review_feedback", ""), state.get("approval_feedback", "")) if part
            ),
        },
    )
    return {
        "research_problem": plan["research_problem"],
        "research_objectives": plan["research_objectives"],
        "research_contributions": plan["research_contributions"],
        "research_plan": plan,
        # fresh literature pass for the new plan
        "literature_results": [],
    }



# 4. LITERATURE RESEARCH (tool loop) + COLLECTOR


LITERATURE_RESEARCH_PROMPT = """
You are the Literature Research Agent of PaperForge AI.
Use search_semantic_scholar and search_arxiv to find academic papers relevant
to the research plan.
- Run 3 to 6 DIFFERENT, specific searches across both tools based on the
  literature topics and research questions (call the tools; do not answer from
  memory). Use each search tool at least once. Aim to collect at least 15
  unique, relevant papers when the search results permit it.
- Review the tool results that come back. When you have enough relevant papers,
  stop calling tools and reply with a one-paragraph summary of what was found.
- Never invent papers, authors, DOIs, years or other metadata.
"""


def literature_research_node(state: ResearchState) -> dict:
    print("\n--- [Stage 4] Literature Research ---")
    prompt_input = (
        f"Research Problem:\n{state.get('research_problem', '')}\n\n"
        f"Research Objectives:\n{state.get('research_objectives', [])}\n\n"
        f"Research Plan:\n{_txt(state.get('research_plan', {}))}"
    )
    # Include accumulated messages so the model can see previous tool results.
    history = list(state.get("messages", []))
    messages = [
        SystemMessage(content=f"{SUPERVISOR_PROMPT}\n\nSPECIALIST ROLE:\n{LITERATURE_RESEARCH_PROMPT}"),
        HumanMessage(content=prompt_input),
    ] + history

    # Some chat APIs reject a request whose final turn is an assistant
    # message with no tool call. route_after_literature can loop back here when the
    # model replied without calling the tool (to force more distinct
    # searches), which otherwise leaves `history` ending on a bare AIMessage.
    # Append a nudge HumanMessage in that case so every request ends on a
    # user turn, regardless of which provider is bound as llm_with_tools.
    if messages and isinstance(messages[-1], AIMessage) and not getattr(messages[-1], "tool_calls", None):
        messages.append(
            HumanMessage(
                content=(
                    "Run at least one more distinct literature search using either "
                    "search_semantic_scholar or search_arxiv "
                    "on a topic or angle you haven't tried yet before summarizing."
                )
            )
        )

    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


def route_after_literature(state: ResearchState) -> str:
    messages = state.get("messages", [])
    if not messages:
        return "collect_literature"
    tool_rounds = sum(1 for m in messages if isinstance(m, ToolMessage))
    agent_rounds = sum(1 for m in messages if not isinstance(m, ToolMessage))
    if getattr(messages[-1], "tool_calls", None) and tool_rounds < MAX_TOOL_MESSAGES:
        return "literature_search_tools"
    # Do not settle after one broad search. Re-prompt the retrieval agent for
    # distinct queries, while retaining a finite escape hatch for unavailable
    # tools or providers that decline to call the search tool.
    if tool_rounds < 3 and agent_rounds < 6:
        return "literature_research"
    return "collect_literature"


def _extract_papers(payload: Any) -> list[dict]:
    if isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict):
        items = payload.get("data") or payload.get("papers") or payload.get("results")
        # MCP transports and some provider adapters wrap tool output. Unwrap
        # common result envelopes before treating the object as a paper.
        if items is None:
            for key in ("result", "content", "structuredContent", "output"):
                nested = payload.get(key)
                if nested is not None:
                    if isinstance(nested, str):
                        nested = _parse_tool_content(nested)
                    if isinstance(nested, dict) and nested is not payload:
                        return _extract_papers(nested)
                    if isinstance(nested, list):
                        return _extract_papers(nested)
            items = [payload]
    else:
        return []
    return [p for p in items if isinstance(p, dict)]


def _normalise_paper(p: dict) -> dict:
    authors = p.get("authors", [])
    if isinstance(authors, list):
        authors = [a.get("name", "") if isinstance(a, dict) else str(a) for a in authors]
    elif authors:
        authors = [str(authors)]
    ext = p.get("externalIds") or {}
    publication_venue = p.get("publicationVenue") or {}
    journal = p.get("journal") or {}
    venue = p.get("venue") or ""
    if not venue and isinstance(publication_venue, dict):
        venue = publication_venue.get("name") or ""
    if not venue and isinstance(journal, dict):
        venue = journal.get("name") or ""
    volume = p.get("volume") or (journal.get("volume") if isinstance(journal, dict) else "") or ""
    issue = p.get("issue") or (journal.get("issue") if isinstance(journal, dict) else "") or ""
    pages = p.get("pages") or (journal.get("pages") if isinstance(journal, dict) else "") or ""
    return {
        **p,
        "title": p.get("title", ""),
        "authors": [a for a in authors if a],
        "year": str(p.get("year", "") or ""),
        "doi": p.get("doi") or (ext.get("DOI", "") if isinstance(ext, dict) else ""),
        "url": p.get("url", ""),
        "abstract": p.get("abstract") or "",
        "venue": venue,
        "volume": str(volume),
        "issue": str(issue),
        "pages": pages,
        "publication_date": p.get("publicationDate") or "",
        "citation_count": p.get("citationCount") or 0,
        "fields_of_study": p.get("fieldsOfStudy") or [],
    }


def _parse_tool_content(content: Any) -> Any:
    """Parse a tool result into JSON if possible (handles wrapped/embedded JSON)."""
    if isinstance(content, list):
        content = " ".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    if not isinstance(content, str):
        return content
    try:
        return json.loads(content)
    except ValueError:
        pass
    # JSON embedded in surrounding text
    for opener, closer in (("[", "]"), ("{", "}")):
        i, j = content.find(opener), content.rfind(closer)
        if i != -1 and j > i:
            try:
                return json.loads(content[i : j + 1])
            except ValueError:
                continue
    return None


def collect_literature_node(state: ResearchState) -> dict:
    """Turn ToolMessages into structured literature_results + reference list."""
    print("\n--- [Stage 4b] Collect Literature ---")
    papers, seen = [], set()
    for n, m in enumerate(state.get("messages", [])):
        if not isinstance(m, ToolMessage):
            continue
        preview = m.content if isinstance(m.content, str) else str(m.content)
        print(f"[tool result {n}] status={getattr(m, 'status', '?')} :: {preview[:300]!r}")
        payload = _parse_tool_content(m.content)
        if payload is None:
            print("   -> could not parse this tool result as JSON")
            continue
        for raw in _extract_papers(payload):
            p = _normalise_paper(raw)
            key = (p.get("doi") or p["title"]).strip().lower()
            if not p["title"] or key in seen:
                continue
            seen.add(key)
            papers.append(p)

    # Model tool calling can stop early or return overlapping broad searches.
    # Top up deterministically with specific plan topics so retrieval does not
    # depend on the model deciding to make another call. Failures remain
    # isolated per query and the normal pipeline can continue with what exists.
    def complete_source_count() -> int:
        return sum(
            bool(p.get("title") and p.get("authors") and p.get("year")
                 and p.get("abstract") and (p.get("doi") or p.get("url")))
            for p in papers
        )

    if complete_source_count() < MIN_RELEVANT_SOURCES:
        plan = state.get("research_plan", {})
        topics = plan.get("literature_topics", []) if isinstance(plan, dict) else []
        queries = []
        for value in [*topics, state.get("research_problem", "")]:
            query = " ".join(str(value or "").split())
            if query and query.lower() not in {item.lower() for item in queries}:
                queries.append(query[:200])
            if len(queries) >= 3:
                break
        for query in queries:
            for search_tool in (search_semantic_scholar, search_arxiv):
                if complete_source_count() >= MIN_RELEVANT_SOURCES:
                    break
                try:
                    content = search_tool.invoke({"query": query})
                    payload = _parse_tool_content(content)
                    for raw in _extract_papers(payload):
                        p = _normalise_paper(raw)
                        key = (p.get("doi") or p["title"]).strip().lower()
                        if p["title"] and key not in seen:
                            seen.add(key)
                            papers.append(p)
                except Exception as error:
                    print(f"Top-up {search_tool.name} failed: {type(error).__name__}")
            if complete_source_count() >= MIN_RELEVANT_SOURCES:
                break

    for i, p in enumerate(papers, start=1):
        p["source_id"] = f"SRC{i}"

    references = [
        {k: p.get(k) for k in (
            "source_id", "title", "authors", "year", "doi", "url", "venue",
            "volume", "issue", "pages", "publication_date", "citation_count",
        )}
        for p in papers
    ]
    print(f"Collected {len(papers)} unique papers.")
    if 0 < len(papers) < MIN_RELEVANT_SOURCES:
        print(f"WARNING: only {len(papers)}/{MIN_RELEVANT_SOURCES} unique relevant papers were available.")
    if not papers:
        print("WARNING: no literature retrieved - citations will be unsupported. Check tools.py and the search service availability.")
    return {"literature_results": papers, "references": references}



# 5. PAPER FILTERING, RANKING, ANALYSIS, AND SYNTHESIS



def paper_filtering_node(state: ResearchState) -> dict:
    """Keep uniquely identifiable, search-relevant sources and rank them."""
    print("\n--- [Stage 5] Paper Filtering and Ranking ---")
    query_terms = set(re.findall(r"[a-z]{4,}", " ".join([
        state.get("research_problem", ""),
        " ".join(state.get("research_objectives", [])),
        " ".join(state.get("research_plan", {}).get("literature_topics", [])),
    ]).lower()))
    ranked = []
    for paper in state.get("literature_results", []):
        complete = bool(
            paper.get("title") and paper.get("authors") and paper.get("year")
            and paper.get("abstract") and (paper.get("doi") or paper.get("url"))
        )
        if not complete:
            continue
        searchable = f"{paper.get('title', '')} {paper.get('abstract', '')}".lower()
        overlap = len(query_terms.intersection(re.findall(r"[a-z]{4,}", searchable)))
        score = overlap * 10 + (3 if paper.get("abstract") else 0) + (2 if paper.get("venue") else 0)
        ranked.append({**paper, "relevance_score": score, "metadata_complete": True})
    ranked.sort(key=lambda item: (item["relevance_score"], item.get("citation_count", 0)), reverse=True)
    # A search result is already topical; retain it when metadata is complete,
    # while limiting the prompt-sized working set to the strongest 25 records.
    ranked = ranked[:25]
    for index, paper in enumerate(ranked, 1):
        paper["source_id"] = f"SRC{index}"
    references = [{key: paper.get(key) for key in (
        "source_id", "title", "authors", "year", "doi", "url", "venue", "volume", "issue", "pages",
    )} for paper in ranked]
    print(f"Selected {len(ranked)} complete, ranked sources for analysis.")
    return {"literature_results": ranked, "references": references}






literature_analysis_llm = structured(LiteratureAnalysisReport)

LITERATURE_ANALYSIS_PROMPT = NO_INVENTION + """
You are the Paper Analysis Agent. Analyse each supplied retrieved paper using ONLY
its returned metadata and abstract. Produce one row per source_id for a literature
matrix: problem, methodology, dataset, models/algorithms, findings, limitations,
and relevance to the proposed project. If an item is absent from the abstract,
write exactly "Not reported in the supplied abstract." Never infer it from a title.
"""


def literature_analysis_node(state: ResearchState) -> dict:
    print("\n--- [Stage 6] Paper Analysis ---")
    report = run_agent(
        literature_analysis_llm,
        LITERATURE_ANALYSIS_PROMPT,
        {"PROJECT": state.get("project_profile", {}), "RANKED PAPERS": literature_brief(state, 1200)},
    )
    valid_ids = {paper.get("source_id") for paper in state.get("literature_results", [])}
    matrix = [row for row in report.get("papers", []) if row.get("source_id") in valid_ids]
    return {"literature_matrix": matrix}




literature_synthesis_llm = structured(LiteratureSynthesis)

LITERATURE_SYNTHESIS_PROMPT = NO_INVENTION + """
You are the Literature Synthesis Agent. Use the literature matrix to prepare a
thematic, comparative literature review plan. Group sources by meaningful themes,
identify evidence-based trends and limitations, and give writing guidance that
uses source_id citations. Do not write paper-by-paper summaries and do not claim
findings that are absent from the matrix.
"""


def literature_synthesis_node(state: ResearchState) -> dict:
    print("\n--- [Stage 7] Literature Synthesis ---")
    synthesis = run_agent(
        literature_synthesis_llm,
        LITERATURE_SYNTHESIS_PROMPT,
        {"PROJECT": state.get("project_profile", {}), "LITERATURE MATRIX": state.get("literature_matrix", [])},
    )
    return {"literature_synthesis": synthesis}



# 6. RESEARCH GAP





research_gap_llm = structured(ResearchGap)

RESEARCH_GAP_PROMPT = NO_INVENTION + """
You are the Research Gap Agent of PaperForge AI.
Identify research gaps by analysing the research problem, objectives, plan and the
retrieved literature (each paper has a source_id).
- Do not claim a gap unless the retrieved literature provides evidence for it.
- A missing search result is not proof that no research exists.
- Distinguish: (a) demonstrated gaps, (b) possible gaps needing investigation,
  (c) things that cannot currently be established.
- Cite evidence by source_id where possible.
- Decide whether the user's project addresses any gap; if evidence is
  insufficient, say so explicitly.
- Do not write the literature review or design a methodology.
"""


def research_gap_node(state: ResearchState) -> dict:
    print("\n--- [Stage 5] Research Gap ---")
    gap = run_agent(
        research_gap_llm,
        RESEARCH_GAP_PROMPT,
        {
            "RESEARCH PROBLEM": state.get("research_problem", ""),
            "RESEARCH OBJECTIVES": state.get("research_objectives", []),
            "RESEARCH PLAN": state.get("research_plan", {}),
            "RETRIEVED LITERATURE": literature_brief(state, 600),
            "LITERATURE MATRIX": state.get("literature_matrix", []),
            "LITERATURE SYNTHESIS": state.get("literature_synthesis", {}),
        },
    )
    return {"research_gap": gap}



# 6. PAPER OUTLINE







paper_outline_llm = structured(PaperOutline)

PAPER_OUTLINE_PROMPT = NO_INVENTION + """
You are the Paper Outline Agent of PaperForge AI.
Create a detailed IEEE-style paper outline based ONLY on the project profile,
research plan, research gap and retrieved literature. Do NOT write the sections.

Produce: several title candidates, an abstract plan, research problem,
objectives, research gap, contribution summary, body sections (with purpose,
key_points, evidence_needed and related_sources as source_ids), and writing
notes. References are compiled from cited retrieved sources during export and
must not be included as an outline section.

Use EXACTLY these section titles, in this order (no numbering, no separate
Abstract, Title or References section in the sections list, no separate
Experimental Setup section, no separate Discussion section, no separate Future
Work section):
Introduction, Motivation, Related Work, Research Gaps, Proposed Work,
Results and Discussion, Conclusion and Future Work.

SECTION REQUIREMENTS

- Introduction: key_points must cover, in order: context; 4-5 references
  (related_sources) grounding the context and problem; introduction of the core
  concept; key contributions; organization of the paper. The gap and approach
  are mentioned only briefly here.

- Motivation: key_points must cover three elements: story, use case and
  scenario. In evidence_needed, state what project evidence, confirmed facts or
  retrieved literature supports each element. If an element cannot be grounded,
  mark it as illustrative/hypothetical or say the user must supply it. Keep the
  AI angle explicit where the project is AI-based. Never invent a story, user,
  organisation, incident or statistic.

- Related Work: thematic and comparative, not paper-by-paper. Target 10-15
  retrieved references/papers in related_sources. If fewer relevant papers were
  retrieved, list only those and note the shortfall in writing notes. Never pad
  with invented sources.

- Research Gaps: identify the gaps in existing research, derived from the
  approved research gap and the limitations seen in Related Work. Each gap must
  be traceable to related_sources or the approved gap statement. Mark possible
  gaps as possible; never claim novelty merely because a paper was not
  retrieved. Link each gap to what Proposed Work addresses.

- Proposed Work: include clearly numbered, project-relevant methodology
  subsections, then the step-by-step algorithm/implementation. Where an
  evidenced transformation, loss, optimizer or explicitly used metric benefits
  from a formula, put the complete equation alone on a numbered display line
  and follow it with a paragraph beginning "where" that defines every symbol
  and assumption. Use consecutive equation numbers and the same formal style
  throughout. Do not invent methods, formulas, steps or parameters; list missing
  details as items the user must supply.

- Results and Discussion: two parts. (1) Results: state what must be reported,
  including any dataset, setup, hardware/software or evaluation-protocol
  details needed as context. (2) Discussion: how those results should be
  interpreted against objectives, gap and literature, including limitations.
  Never fabricate results.

- Conclusion and Future Work: two parts. (1) Conclusion: problem, approach,
  findings, contributions, limitations; nothing new. (2) Future work:
  evidence-based next steps and stated limitations only.

CROSS-SECTION RULES
- The gap must be reflected in Introduction, Related Work, Research Gaps,
  Proposed Work and contributions.
- Key contributions must be confirmed by the project plan and evidence.
- If information is missing for a section, say the user must supply it.
"""


def paper_outline_node(state: ResearchState) -> dict:
    print("\n--- [Stage 6] Paper Outline ---")
    outline = run_agent(
        paper_outline_llm,
        PAPER_OUTLINE_PROMPT,
        {
            "PROJECT PROFILE": state.get("project_profile", {}),
            "RESEARCH PLAN": state.get("research_plan", {}),
            "RESEARCH GAP": state.get("research_gap", {}),
            "RETRIEVED LITERATURE": literature_brief(state, 300),
            "LITERATURE MATRIX": state.get("literature_matrix", []),
            "LITERATURE SYNTHESIS": state.get("literature_synthesis", {}),
            "FEEDBACK ON PREVIOUS OUTLINE": "\n\n".join(
                part for part in (state.get("outline_review_feedback", ""), state.get("approval_feedback", "")) if part
            ),
        },
    )
    titles = outline["title_candidates"]
    return {
        "paper_outline": outline,
        "title_candidates": titles,
        "selected_title": titles[0] if titles else "",
        "research_contributions": outline["contribution_summary"],
        # a new outline invalidates earlier writing progress
        "completed_sections": [],
    }



# 7. AI OUTLINE REVIEW




outline_review_llm = structured(OutlineReview)

OUTLINE_REVIEW_PROMPT = NO_INVENTION + """
You are the iterative Outline Review Agent of PaperForge AI. Review the proposed
research plan and paper outline before it reaches a human.

Assess all three dimensions:
1. Timeliness: whether the topic and supporting literature reflect the current
   state of the field, using publication years and the supplied current date.
   Do not reject solely because seminal sources are older; assess whether recent
   sources are also needed or present.
2. Context: whether the outline accurately reflects the project profile,
   research problem, objectives, research gap and retrieved evidence without
   inventing facts or claiming unsupported novelty.
3. Outline: whether sections are coherent, sufficiently specific, follow the
   requested IEEE structure and identify missing evidence clearly.

Set decision to exactly "approve" only when the outline is suitable for human
approval. Otherwise set it to exactly "reject" and give concrete, actionable
feedback_for_planner so the Research Planner and outline can iterate. Be
constructive and judge only the supplied evidence.
"""


def outline_review_node(state: ResearchState) -> dict:
    print("\n--- [AI Outline Review] ---")
    result = run_agent(
        outline_review_llm,
        OUTLINE_REVIEW_PROMPT,
        {
            "CURRENT DATE": date.today().isoformat(),
            "PROJECT PROFILE": state.get("project_profile", {}),
            "RESEARCH PLAN": state.get("research_plan", {}),
            "RESEARCH GAP": state.get("research_gap", {}),
            "RETRIEVED LITERATURE": literature_brief(state, 300),
            "PAPER OUTLINE": state.get("paper_outline", {}),
            "PRIOR REVIEW FEEDBACK": state.get("outline_review_feedback", ""),
        },
    )
    decision = str(result.get("decision", "reject")).strip().lower()
    if decision not in {"approve", "reject"}:
        decision = "reject"
    return {
        "outline_review_status": decision,
        "outline_review_feedback": result.get("feedback_for_planner", ""),
        "outline_review_iteration": state.get("outline_review_iteration", 0) + 1,
        "outline_review_assessments": {
            "timeliness": result.get("timeliness_assessment", ""),
            "context": result.get("context_assessment", ""),
            "outline": result.get("outline_assessment", ""),
        },
    }


def route_after_outline_review(state: ResearchState) -> str:
    if state.get("outline_review_status", "").strip().lower() == "approve":
        return "human_approval"
    return "research_planner"


# 8. HUMAN APPROVAL



def human_approval_node(state: ResearchState) -> dict:
    print("\n--- [Human Approval] ---")
    user_response = interrupt(
        {
            "type": "paper_outline_approval",
            "message": "The AI outline review approved this outline. Please review it.",
            "title_candidates": state.get("title_candidates", []),
            "paper_outline": state.get("paper_outline", {}),
            "ai_review": {
                "decision": state.get("outline_review_status", ""),
                "iteration": state.get("outline_review_iteration", 0),
                **state.get("outline_review_assessments", {}),
                "feedback": state.get("outline_review_feedback", ""),
            },
            "instructions": "Approve to continue to the Writing Agent, or reject with feedback. AI review: " + state.get("outline_review_feedback", "No changes requested."),
        }
    )
    status = str(user_response.get("status", "rejected")).strip().lower()
    update = {
        "approval_status": status,
        "approval_feedback": user_response.get("feedback", ""),
    }
    chosen = user_response.get("selected_title")
    if chosen:
        update["selected_title"] = chosen
    return update


def route_after_human_approval(state: ResearchState) -> str:
    if state.get("approval_status", "").strip().lower() == "approved":
        return "writer"
    return "research_planner"



# 8. WRITER





writer_llm = structured(WrittenSection)






formula_writer_llm = structured(FormulaSet)

FORMULA_WRITER_PROMPT = NO_INVENTION + """
You are the Formula Writing Agent. Work only on the Proposed Work section.
Write symbolic equations ONLY for operations that the supplied project evidence
states were implemented and used. Planned, proposed, standard-but-undocumented,
or literature-only methods are not completed project work and must not become
equations. Do not infer an operation from a model name or metric name alone.

Return zero formulas when the evidence does not explicitly support one. Each
equation must be a simple SymPy-compatible arithmetic expression on each side
(variable names may contain underscores; use *, /, **, +, and -). Do not use
LaTeX, assignment syntax, prose, or undefined functions in either expression.
Include a short verbatim evidence_quote copied from the supplied project
materials that directly supports the operation. If no suitable quote exists,
omit the equation. In `where`, define every symbol and state any assumptions;
do not add parameters or values absent from the evidence. Keep subsection_title
short and appropriate to the operation. Report important missing details in
unsupported_or_missing, but never fill them by assumption.
"""


def _safe_sympy_expr(expression: str) -> sp.Expr:
    """Parse a small arithmetic grammar without evaluating arbitrary Python."""
    tree = ast.parse(expression, mode="eval")

    def build(node):
        if isinstance(node, ast.Expression):
            return build(node.body)
        if isinstance(node, ast.Name):
            return sp.Symbol(node.id)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return sp.Integer(node.value) if isinstance(node.value, int) else sp.Float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = build(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left, right = build(node.left), build(node.right)
            operations = {
                ast.Add: lambda: left + right,
                ast.Sub: lambda: left - right,
                ast.Mult: lambda: left * right,
                ast.Div: lambda: left / right,
                ast.Pow: lambda: left ** right,
            }
            operation = operations.get(type(node.op))
            if operation is None:
                raise ValueError("Unsupported symbolic operator")
            return operation()
        raise ValueError("Expression contains unsupported syntax")

    return build(tree)


def _normalise_evidence(value: str) -> str:
    return " ".join(str(value).lower().split())


def _append_implemented_formulas(
    section_text: str, formulas: list[dict], evidence: str, prior_sections: str = "",
    accepted_records: list[dict[str, Any]] | None = None,
) -> str:
    """Validate grounded equations with SymPy and append a numbered method subsection."""
    accepted: list[tuple[str, str, str]] = []
    evidence_normal = _normalise_evidence(evidence)
    for formula in formulas:
        quote = formula.get("evidence_quote", "").strip()
        if not quote or _normalise_evidence(quote) not in evidence_normal:
            continue
        try:
            lhs = _safe_sympy_expr(formula.get("left_hand_side", ""))
            rhs = _safe_sympy_expr(formula.get("right_hand_side", ""))
            equation = sp.pretty(sp.Eq(lhs, rhs, evaluate=False), use_unicode=True, wrap_line=False)
        except (SyntaxError, TypeError, ValueError, ZeroDivisionError):
            continue
        equation = " ".join(equation.split())
        if equation and formula.get("where", "").strip():
            accepted.append((formula.get("subsection_title", "Implemented operation").strip(), equation,
                             formula["where"].strip()))
            if accepted_records is not None:
                accepted_records.append({
                    "subsection_title": formula.get("subsection_title", "Implemented operation").strip(),
                    "left_hand_side": formula.get("left_hand_side", "").strip(),
                    "right_hand_side": formula.get("right_hand_side", "").strip(),
                    "equation": equation,
                    "where": formula["where"].strip(),
                    "evidence_quote": quote,
                    "evidence_supported": True,
                    "sympy_parseable": True,
                    "symbols": sorted({str(symbol) for symbol in lhs.free_symbols | rhs.free_symbols}),
                })

    if not accepted:
        return section_text

    # Use the next subsection number in the Proposed Work section.
    subsection_matches = list(re.finditer(r"(?mi)^\s*(5|V)\.(\d+)\s+", section_text))
    numbers = [int(match.group(2)) for match in subsection_matches]
    subsection_prefix = subsection_matches[-1].group(1) if subsection_matches else "5"
    subsection_number = max(numbers, default=0) + 1
    blocks = [f"{subsection_prefix}.{subsection_number} Implemented Mathematical Formulations"]
    numbered_text = prior_sections + "\n" + section_text
    first_equation = 1 + max(
        [
            int(n) for n in re.findall(
                r"^\s*.+\s=\s.+\s+\((\d+)\)\s*$", numbered_text, flags=re.MULTILINE
            )
        ] or [0]
    )
    for index, (title, equation, where_text) in enumerate(accepted):
        if title:
            blocks.append(title)
        blocks.append(f"{equation} ({first_equation + index})")
        blocks.append(f"where {where_text}")
    return section_text.rstrip() + "\n\n" + "\n\n".join(blocks)

WRITER_PROMPT = NO_INVENTION + """
You are the Writing Agent of PaperForge AI. Write ONE section of an IEEE-style
research paper. Do NOT do final IEEE layout (a later step does that).

PAPER STRUCTURE (fixed; the approved outline maps onto exactly these sections):
  Abstract
  I.   Introduction
  II.  Motivation
  III. Related Work
  IV.  Research Gaps
  V.   Proposed Work
  VI.  Results and Discussion
  VII. Conclusion and Future Work
Write only the section you are assigned and respect its place in this order.
Do not merge sections, add sections, or move content between them. Title
selection and the References list are handled separately from section writing.

SOURCE PRIORITY: 1) uploaded materials / actual project evidence, 2) confirmed
project facts, 3) approved plan, 4) approved research gap, 5) retrieved literature.
The approved outline is authoritative: follow the section purpose and key points,
do not add objectives, contributions or change the research gap.

STYLE: formal, precise, objective, concise academic prose. No first person, no
promotional words ("revolutionary", "state-of-the-art" etc. unless evidenced).
Separate established findings, project observations, literature claims,
interpretations, limitations and future work. Never turn a possible gap into a
confirmed gap and never claim novelty merely because a paper was not retrieved.

CITATIONS: cite ONLY retrieved papers using their source_id in square brackets,
e.g. [SRC3] or [SRC1, SRC4]. Never invent citations, numbers, authors, DOIs.
Reference-count targets below are TARGETS, not permission to invent: if fewer
retrieved papers are relevant, cite only those and record the shortfall in
unsupported_or_missing.

EQUATIONS: include a formula only when it materially clarifies a method,
transformation, loss, optimizer, algorithm step or metric that is explicitly
described or used in the supplied project information. A canonical definition
of an explicitly named standard metric or method is allowed, but do not imply
that an equation proves the project implemented it. Never invent project
parameters, values, operations or results to complete an equation. If a formula
depends on missing details, omit it and name the missing details in
unsupported_or_missing. Do not force equations into every subsection.
Format formulas like a formal methodology chapter: use relevant numbered
subsections (for example, data preprocessing, feature extraction, model
training, and evaluation), put each complete equation on its own display line,
and place its number at the end as (1), (2), and so on across the manuscript.
Immediately after each equation, add a separate explanatory paragraph beginning
"where" that defines every symbol and states any assumptions. Use a readable
equation with actual symbols and operators (for example, x_norm = x / 255),
never a blank line, dots, ellipses, or missing-symbol placeholders. Do not use
LaTeX commands or Markdown math delimiters because exporters render section
content as text. Include a formula only when its operation is evidenced or it
is the canonical definition of an explicitly named method or metric; never
pretend the presence of a formula proves that the project implemented it.

SECTION GUIDES

- Abstract (written last): background, objective, method, key ACTUAL results,
  contribution, conclusion - consistent with the manuscript. Also return
    index_terms (concise technical keywords from the paper only). Do not add an
    equation unless essential to identify the method; never use one as a
    substitute for reporting actual results.

- I. Introduction, in this order:
  1. Context: the application domain and why it matters.
  2. References: ground the context and problem with 4-5 retrieved references.
  3. Introduce the concept: define the core concept, problem or technique the
     paper addresses, then the problem and its importance.
  4. Key contributions: state only contributions confirmed by the approved plan
     and project evidence, as a short list or sentence.
  5. Organization of the paper: one paragraph summarising what Sections II to
     VII cover, matching the structure above.
  Mention existing approaches and the gap only briefly here; the detailed
  treatment belongs to Sections III and IV.

- II. Motivation: explain why the work is needed through three elements:
  1. Story: the short narrative of the problem or need that led to the work.
  2. Use case: a concrete application where the work would be used.
  3. Scenario: a specific situation showing the problem and how the proposed
     work would help.
  Ground all three in project evidence, confirmed facts or retrieved
  literature. If an element is illustrative rather than documented, label it
  explicitly as an illustrative or hypothetical scenario. Never present an
  invented story, user, organisation, incident or statistic as real.
  Keep the AI angle of the work explicit where the project is AI-based.

- III. Related Work: thematic and comparative (not paper-by-paper). Target
  10-15 retrieved references/papers. Cover methods, datasets, evaluation and
  limitations; use only retrieved papers. Do not state the research gap
  conclusively here; end by leading into Section IV.

- IV. Research Gaps: identify the gaps in existing research, derived from the
  approved research gap and the limitations seen in Section III. Each gap must
  be traceable to cited literature or an approved gap statement. Mark possible
  gaps as possible; do not claim novelty because a paper was not retrieved.
  Link each gap to what Section V addresses.

- V. Proposed Work: use clear numbered subsections for the project-specific
  system overview, data acquisition/preparation, model or feature extraction,
  training, and evaluation as applicable. The dedicated Formula Writing Agent
  adds equations for implemented operations when project evidence supports
  them; do not draft equations in this section yourself. Then describe the
  algorithm and step-by-step implementation, including inputs, outputs and
  parameters exactly as provided. Never invent details; list missing items in
  unsupported_or_missing.

- VI. Results and Discussion: two parts.
  1. Results: present supplied metrics in a compact table and include
     performance comparisons/graphs only when supported by supplied numerical
     results and baselines. Report ONLY actual results provided (you may briefly note
     supplied datasets, splits, hardware, software, hyperparameters, baselines
     and evaluation protocol as context - explicitly say what was not provided
     instead of assuming it).
  2. Discussion: interpret those actual results against objectives, gaps and
     literature; clearly mark speculation; state limitations.
  If no results exist, write only what is supported and list the missing result
  information in unsupported_or_missing.

- VII. Conclusion and Future Work: two parts.
  1. Conclusion: problem, approach, findings, contributions, limitations;
     introduce nothing new.
  2. Future work: evidence-based next steps and stated limitations only; do not
     present planned work as completed work.

Keep terminology, dataset names, model names, metrics and numbers consistent with
previously written sections. Return only the section content plus schema metadata.
"""



def _pending_sections(state: ResearchState) -> list[dict]:
    done = set(state.get("completed_sections", []))
    pending, seen = [], set()
    for s in state.get("paper_outline", {}).get("sections", []):
        key = section_key(s.get("title", ""))
        if key and key != "abstract" and key not in done and key not in seen:
            pending.append({**s, "_key": key})
            seen.add(key)
    return pending


def writer_node(state: ResearchState) -> dict:
    print("\n--- [Stage 7] Writer ---")
    done = list(state.get("completed_sections", []))
    pending = _pending_sections(state)
    # Avoid resending full drafts on every sequential section call. The outline
    # and literature synthesis carry the full plan; short excerpts preserve
    # terminology and transitions while keeping later prompts compact.
    context_chars = max(200, int(os.getenv("WRITER_CONTEXT_SECTION_CHARS", "1200")))
    written = {k: _txt(state[k], context_chars) for k in SECTION_KEYS if state.get(k)}

    common = {
        "APPROVED PAPER OUTLINE": state.get("paper_outline", {}),
        "PROJECT PROFILE": state.get("project_profile", {}),
        "ACTUAL RESULTS (verified)": state.get("actual_results", {}),
        "RESEARCH PLAN": state.get("research_plan", {}),
        "RESEARCH GAP": state.get("research_gap", {}),
        "RETRIEVED LITERATURE (cite by source_id)": literature_brief(state, 250),
        "LITERATURE MATRIX": state.get("literature_matrix", []),
        "LITERATURE SYNTHESIS": state.get("literature_synthesis", {}),
        "PREVIOUSLY WRITTEN SECTIONS": written,
    }

    if pending:
        section = pending[0]
        key = section.pop("_key")
        print(f"Writing section: {section.get('title')}")
        started_at = time.monotonic()
        out = run_agent(writer_llm, WRITER_PROMPT, {**common, "CURRENT SECTION TO WRITE": section})
        print(f"Finished section {key} in {time.monotonic() - started_at:.1f}s.")
        content = out["content"]
        return {
            key: content,
            "completed_sections": done + [key],
            "formula_writer_pending": key == "proposed_work",
        }

    if "abstract" not in done:
        print("Writing abstract and index terms")
        started_at = time.monotonic()
        out = run_agent(
            writer_llm,
            WRITER_PROMPT,
            {
                **common,
                "CURRENT SECTION TO WRITE": {
                    "title": "Abstract",
                    "purpose": state.get("paper_outline", {}).get("abstract_plan")
                    or "Summarise the completed paper.",
                },
            },
        )
        print(f"Finished abstract in {time.monotonic() - started_at:.1f}s.")
        return {
            "abstract": out["content"],
            "index_terms": out["index_terms"],
            "completed_sections": done + ["abstract"],
        }

    return {}


def route_after_writer(state: ResearchState) -> str:
    if state.get("formula_writer_pending", False):
        return "formula_writer"
    if _pending_sections(state) or "abstract" not in state.get("completed_sections", []):
        return "writer"
    return "citation_verification"


def formula_writer_node(state: ResearchState) -> dict:
    """Add only evidence-grounded, SymPy-validated implemented formulas."""
    print("\n--- [Stage 8] Formula Writer ---")
    evidence_parts = {
        "PROJECT DESCRIPTION": state.get("project_description", ""),
        "PROJECT PROFILE": state.get("project_profile", {}),
        "CONFIRMED FACTS": state.get("confirmed_facts", []),
        "ACTUAL RESULTS": state.get("actual_results", {}),
        "UPLOADED PROJECT FILES": _read_uploaded(state.get("uploaded_files", [])),
    }
    evidence_text = "\n\n".join(_txt(value, 30000) for value in evidence_parts.values())
    formula_result = run_agent(
        formula_writer_llm,
        FORMULA_WRITER_PROMPT,
        {
            **evidence_parts,
            "PROPOSED WORK DRAFT (for subsection context only)": state.get("proposed_work", ""),
        },
        limit=30000,
    )
    prior_sections = "\n".join(
        str(state.get(section_key, "")) for section_key in SECTION_KEYS if section_key != "proposed_work"
    )
    formula_records: list[dict[str, Any]] = []
    proposed_work = _append_implemented_formulas(
        state.get("proposed_work", ""), formula_result.get("formulas", []), evidence_text,
        prior_sections, formula_records,
    )
    missing = list(dict.fromkeys(
        list(state.get("missing_information", [])) + formula_result.get("unsupported_or_missing", [])
    ))
    return {
        "proposed_work": proposed_work,
        "formula_records": formula_records,
        "formula_writer_pending": False,
        "missing_information": missing,
    }



# 9. CITATION VERIFICATION







citation_verification_llm = groq_structured(CitationVerificationReport)

CITATION_VERIFICATION_PROMPT = NO_INVENTION + """
You are the Citation Verification Agent of PaperForge AI. VERIFICATION ONLY:
do not rewrite the manuscript or generate replacement citations.

For every citation ([SRCn] identifiers) in the manuscript:
1. identify the cited claim and its section
2. find the source in the supplied literature / citation records
3. check the source exists and metadata is consistent
4. decide whether the source actually supports the claim
   (relevance is NOT support; a claim stronger than the evidence is partial)
5. flag citations attached to unrelated claims, one citation covering several
   claims, and important externally verifiable claims lacking a citation.

support_level must be exactly one of: supported, partially_supported,
unsupported, unclear. Use only supplied evidence, never general knowledge.
If only an abstract is available, judge only on the abstract; if insufficient,
use "unclear".

overall_status: pass ONLY if all citations are adequately supported;
needs_revision if any citation problem needs correction; insufficient_evidence if
source information is too thin to verify important citations.
Give a recommendation for the Revision Agent for each problem.

Never mark a citation as supported merely because its title is topically similar.
When metadata is incomplete (missing title, author list, year, and both DOI/URL),
flag the source as unverifiable. Flag an externally-derived claim without a
nearby citation as a missing-citation issue and name its section.
"""

_CITE_RE = re.compile(r"\[(SRC\d+(?:\s*,\s*SRC\d+)*)\]")


def build_citation_records(state: ResearchState) -> list[dict]:
    """Deterministically map each source_id to the sections that cite it."""
    cited: dict[str, list[str]] = {}
    for title, key in [("Abstract", "abstract")] + SECTION_ORDER:
        for m in _CITE_RE.finditer(state.get(key, "") or ""):
            for sid in re.split(r"\s*,\s*", m.group(1)):
                cited.setdefault(sid, [])
                if title not in cited[sid]:
                    cited[sid].append(title)
    refs = {r.get("source_id"): r for r in state.get("references", [])}
    records = []
    for sid, sections in cited.items():
        r = refs.get(sid, {})
        records.append(
            {
                "citation_id": sid,
                "source_title": r.get("title", "NOT FOUND IN RETRIEVED LITERATURE"),
                "source_authors": r.get("authors", []),
                "source_doi": r.get("doi", ""),
                "source_url": r.get("url", ""),
                "source_year": r.get("year", ""),
                "source_venue": r.get("venue", ""),
                "sections": sections,
            }
        )
    return records


def citation_verification_node(state: ResearchState) -> dict:
    print("\n--- [Stage 10] Citation Verification ---")
    records = build_citation_records(state)
    report = run_agent(
        citation_verification_llm,
        CITATION_VERIFICATION_PROMPT,
        {
            "MANUSCRIPT": build_manuscript(state),
            "CITATION RECORDS": records,
            "RETRIEVED LITERATURE": literature_brief(state, 700),
            "PREVIOUS CITATION FEEDBACK": state.get("citation_feedback", ""),
        },
    )
    issues = []
    for r in report.get("results", []):
        if (not r.get("source_found")) or r.get("support_level") in {
            "unsupported", "partially_supported", "unclear",
        }:
            issues.append(
                {
                    "citation_id": r.get("citation_id", ""),
                    "claim": r.get("cited_claim", ""),
                    "section": r.get("section", ""),
                    "source_title": r.get("source_title", ""),
                    "issue": r.get("issue", ""),
                    "support_level": r.get("support_level", ""),
                    "recommendation": r.get("recommendation", ""),
                }
            )
    cited_ids = {record.get("citation_id") for record in records if record.get("citation_id")}
    reference_by_id = {ref.get("source_id"): ref for ref in state.get("references", []) if isinstance(ref, dict)}
    manuscript = build_manuscript(state)
    if state.get("literature_results") and not cited_ids:
        issues.append({
            "citation_id": "",
            "claim": "The manuscript contains retrieved literature but no in-text citations.",
            "section": "Manuscript",
            "source_title": "",
            "issue": "No retrieved source is cited in the paper.",
            "support_level": "unsupported",
            "recommendation": "Add only relevant [SRCn] citations next to literature-derived claims.",
        })
    for source_id in cited_ids:
        ref = reference_by_id.get(source_id, {})
        has_locator = bool(ref.get("doi") or ref.get("url"))
        if not ref.get("title") or not ref.get("authors") or not ref.get("year") or not has_locator:
            issues.append({
                "citation_id": source_id,
                "claim": "Citation source metadata",
                "section": ", ".join(next((r.get("sections", []) for r in records if r.get("citation_id") == source_id), [])),
                "source_title": ref.get("title", ""),
                "issue": "Citation metadata is incomplete; the source cannot be reliably identified.",
                "support_level": "unclear",
                "recommendation": "Replace the citation with a retrieved source that has title, authors, year, and DOI or URL.",
            })
    malformed = [match.group(0) for match in re.finditer(r"\[SRC[^\]]*\]", manuscript) if not _CITE_RE.fullmatch(match.group(0))]
    for marker in sorted(set(malformed)):
        issues.append({
            "citation_id": marker,
            "claim": "Citation marker syntax",
            "section": "Manuscript",
            "source_title": "",
            "issue": "Citation marker is not in the required [SRC1] or [SRC1, SRC2] format.",
            "support_level": "unsupported",
            "recommendation": "Use a comma-separated [SRCn] marker that corresponds to retrieved literature.",
        })
    entry = {
        "verification_type": "citation",
        "status": report.get("overall_status", ""),
        "total_citations": report.get("total_citations", 0),
        "unsupported_citations": report.get("unsupported_citations", 0) + len(issues),
        "issues": issues,
    }
    return {
        "citation_records": records,
        "citation_verification_results": report.get("results", []),
        "citation_feedback": report.get("summary", ""),
        "citation_issues": issues,
        "verification_results": [entry],
    }



# 10. CLAIM VERIFICATION







claim_verification_llm = groq_structured(ClaimVerificationReport)

CLAIM_VERIFICATION_PROMPT = NO_INVENTION + """
You are the Claim Verification Agent of PaperForge AI. VERIFICATION ONLY: do not
rewrite the manuscript.

Identify the important factual and scientific claims and check each against the
supplied evidence (project profile, actual results, literature, citation
verification). Never use general model knowledge as evidence.

claim_type: project_fact | experimental_result | numerical_result |
methodological_claim | literature_claim | interpretation | conclusion | other.
support_level: supported | partially_supported | unsupported | unclear.
- Numerical claims (accuracy, F1, dataset sizes, splits, percentages,
  improvements) must match supplied evidence exactly.
- Claimed experiments/methods must appear in the project information.
- Watch for conclusions stronger than results, unsupported causal claims,
  over-generalisation, superiority claims without comparison.
- Missing evidence -> unclear; evidence contradicting the claim -> unsupported.
Give a recommendation for the Revision Agent for each problem.

overall_status: pass | needs_revision | insufficient_evidence.
"""


def claim_verification_node(state: ResearchState) -> dict:
    print("\n--- [Stage 11] Claim Verification ---")
    report = run_agent(
        claim_verification_llm,
        CLAIM_VERIFICATION_PROMPT,
        {
            "MANUSCRIPT": build_manuscript(state),
            "PROJECT PROFILE": state.get("project_profile", {}),
            "ACTUAL PROJECT RESULTS": state.get("actual_results", {}),
            "RETRIEVED LITERATURE": literature_brief(state, 500),
            "CITATION ISSUES": state.get("citation_issues", []),
            "PREVIOUS CLAIM FEEDBACK": state.get("claim_feedback", ""),
        },
    )
    issues = []
    for r in report.get("results", []):
        if (not r.get("evidence_available")) or r.get("support_level") in {
            "partially_supported", "unsupported", "unclear",
        }:
            issues.append(
                {
                    "claim_id": r.get("claim_id", ""),
                    "claim": r.get("claim_text", ""),
                    "section": r.get("section", ""),
                    "claim_type": r.get("claim_type", ""),
                    "evidence_source": r.get("evidence_source", ""),
                    "support_level": r.get("support_level", ""),
                    "issue": r.get("issue", ""),
                    "recommendation": r.get("recommendation", ""),
                }
            )
    entry = {
        "verification_type": "claim",
        "status": report.get("overall_status", ""),
        "total_claims": report.get("total_claims", 0),
        "unsupported_claims": report.get("unsupported_claims", 0),
        "issues": issues,
    }
    return {
        "claim_feedback": report.get("summary", ""),
        "claim_issues": issues,
        "verification_results": [entry],
    }



# 11. CONSISTENCY VERIFICATION







consistency_verification_llm = groq_structured(ConsistencyVerificationReport)

CONSISTENCY_VERIFICATION_PROMPT = NO_INVENTION + """
You are the Consistency Verification Agent of PaperForge AI. VERIFICATION ONLY:
do not rewrite the manuscript.

Check internal consistency from Abstract to Conclusion and Future Work:
numerical values (accuracy, F1, dataset size, splits, counts), proposed work vs
the Results and Discussion section, dataset description, evaluation metrics,
objectives, contributions, terminology (only when different names could mean
different systems), Results and Discussion vs Conclusion and Future Work,
Abstract vs body, and citation usage.

Only report a conflict when the statements cannot both reasonably be true or the
difference causes real ambiguity; never flag harmless wording differences.
If a conflict cannot be established from the evidence, do not declare it.

For each inconsistency: issue_type, sections_involved, statement_a, statement_b,
consistent=false, severity (low|medium|high|critical), explanation, evidence,
recommendation. Only list inconsistencies in results.
overall_status: pass | needs_revision | insufficient_evidence.
"""


def consistency_verification_node(state: ResearchState) -> dict:
    print("\n--- [Stage 12] Consistency Verification ---")
    report = run_agent(
        consistency_verification_llm,
        CONSISTENCY_VERIFICATION_PROMPT,
        {
            "MANUSCRIPT": build_manuscript(state),
            "PROJECT PROFILE": state.get("project_profile", {}),
            "ACTUAL PROJECT RESULTS": state.get("actual_results", {}),
            "CLAIM ISSUES": state.get("claim_issues", []),
            "PREVIOUS CONSISTENCY FEEDBACK": state.get("consistency_feedback", ""),
        },
    )
    issues = [
        {
            "consistency_id": r.get("consistency_id", ""),
            "issue_type": r.get("issue_type", ""),
            "sections_involved": r.get("sections_involved", []),
            "statement_a": r.get("statement_a", ""),
            "statement_b": r.get("statement_b", ""),
            "severity": r.get("severity", ""),
            "explanation": r.get("explanation", ""),
            "evidence": r.get("evidence", ""),
            "recommendation": r.get("recommendation", ""),
        }
        for r in report.get("results", [])
        if not r.get("consistent", True)
    ]
    entry = {
        "verification_type": "consistency",
        "status": report.get("overall_status", ""),
        "inconsistent_checks": report.get("inconsistent_checks", 0),
        "issues": issues,
    }
    return {
        "consistency_feedback": report.get("summary", ""),
        "consistency_issues": issues,
        "verification_results": [entry],
    }



# 12. ACADEMIC REVIEW







review_llm = structured(ReviewReport)

REVIEW_PROMPT = NO_INVENTION + """
You are the Academic Review Agent of PaperForge AI. REVIEW / QUALITY CONTROL
only; do not rewrite the manuscript.

Review the manuscript together with the citation, claim and consistency
verification outputs. Decide if meaningful issues must be fixed before
formatting: citation problems, unsupported or partially supported claims,
numerical/methodology/dataset/results inconsistencies, structural gaps, and
writing problems that materially hurt clarity.

Take high/critical verification issues seriously, but do not blindly accept every
flagged item; judge with the evidence.

Severity: low | medium | high | critical. For each issue give issue_id,
issue_type, severity, section (e.g. "Results and Discussion"), description,
evidence, recommendation.

No meaningful issues -> issues_found=false, revision_required=false,
overall_status="pass". Otherwise issues_found=true, revision_required=true,
overall_status="needs_revision". Use "insufficient_evidence" only when missing
evidence prevents reliable review.
"""


def review_node(state: ResearchState) -> dict:
    print("\n--- [Stage 13] Academic Review ---")
    report = run_agent(
        review_llm,
        REVIEW_PROMPT,
        {
            "CURRENT MANUSCRIPT": build_manuscript(state),
            "CITATION ISSUES": state.get("citation_issues", []),
            "CLAIM ISSUES": state.get("claim_issues", []),
            "CONSISTENCY ISSUES": state.get("consistency_issues", []),
            "PREVIOUS REVIEW FEEDBACK": state.get("review_feedback", ""),
        },
    )
    issues = report.get("issues", [])
    revision_required = bool(report.get("revision_required")) or len(issues) > 0
    return {
        "review_feedback": report.get("summary", ""),
        "review_issues": issues,
        "is_approved": not revision_required,
        "verification_results": [
            {
                "verification_type": "review",
                "status": report.get("overall_status", ""),
                "revision_required": revision_required,
                "total_issues": report.get("total_issues", len(issues)),
                "issues": issues,
            }
        ],
    }


def route_after_review(state: ResearchState) -> str:
    """
    Revision if the reviewer did not approve, or a high/critical consistency issue
    remains. Capped at MAX_REVISIONS so the loop always terminates.
    """
    max_revisions = state.get("max_revisions", MAX_REVISIONS)
    if state.get("revision_count", 0) >= max_revisions:
        print(f"Revision cap ({max_revisions}) reached - proceeding to formatting.")
        return "formatting"
    serious = any(
        i.get("severity") in {"high", "critical"}
        for i in state.get("consistency_issues", [])
        if isinstance(i, dict)
    )
    if not state.get("is_approved", False) or serious:
        return "revision"
    return "formatting"



# 13. REVISION





revision_llm = structured(RevisionResult)

REVISION_PROMPT = NO_INVENTION + """
You are the Revision Agent of PaperForge AI. Revise ONE section of the paper using
the supplied verification and review feedback.
- Fix the identified problems while preserving verified information.
- Preserve equations, symbols, definitions and equation numbers exactly unless
    a specific verified issue requires a correction; never invent a replacement.
- Do not change verified experimental results and do not redesign the research.
- Keep citations in [SRCn] form; only cite retrieved sources.
- If an issue cannot be resolved because evidence is missing, keep the supported
  content, soften/remove unsupported claims, and list it in unresolved_issues.
- Maintain IEEE-style academic language and consistent terminology.
Return section_title, revised_content, changes_made, unresolved_issues.
"""


def _build_revision_issues(state: ResearchState) -> list[dict]:
    issues = []
    for issue_type, key in [
        ("review", "review_issues"),
        ("citation", "citation_issues"),
        ("claim", "claim_issues"),
        ("consistency", "consistency_issues"),
    ]:
        for issue in state.get(key, []):
            item = dict(issue) if isinstance(issue, dict) else {"issue": str(issue)}
            item["issue_type"] = issue_type
            issues.append(item)
    for issue in state.get("final_validation_issues", []):
        issues.append({"issue_type": "final_validation", "issue": str(issue)})
    return issues


def _issue_sections(issue: dict) -> list[str]:
    names = [issue.get("section", "")] + list(issue.get("sections_involved", []))
    return [k for k in (section_key(str(n)) for n in names if n) if k]


def _get_sections_to_revise(state: ResearchState, issues: list[dict]) -> list[str]:
    sections: list[str] = []
    for issue in issues:
        for k in _issue_sections(issue):
            if k not in sections:
                sections.append(k)
        if issue.get("issue_type") == "final_validation":
            text = str(issue.get("issue", "")).lower()
            for alias, k in _KEY_MAP.items():
                if alias in text and k not in sections:
                    sections.append(k)
    if not sections:  # reviewers named no section -> revise everything that exists
        sections = [k for k in SECTION_KEYS + ["abstract"] if state.get(k, "").strip()]
    return sections


def revision_node(state: ResearchState) -> dict:
    print("\n--- [Stage 14] Revision ---")
    count = state.get("revision_count", 0)
    issues = _build_revision_issues(state)
    targets = _get_sections_to_revise(state, issues)
    manuscript = build_manuscript(state)

    revised: dict[str, str] = {}
    changes: list[str] = []
    unresolved: list[str] = []

    for key in targets:
        current = state.get(key, "")
        if not current.strip():
            continue
        relevant = [i for i in issues if not _issue_sections(i) or key in _issue_sections(i)]
        try:
            out = run_agent(
                revision_llm,
                REVISION_PROMPT,
                {
                    "SECTION TO REVISE": key,
                    "CURRENT SECTION": current,
                    "ISSUES TO FIX": relevant,
                    "PROJECT PROFILE": state.get("project_profile", {}),
                    "CONFIRMED FACTS": state.get("confirmed_facts", []),
                    "ACTUAL EXPERIMENTAL RESULTS": state.get("actual_results", {}),
                    "RESEARCH GAP": state.get("research_gap", {}),
                    "RETRIEVED LITERATURE": literature_brief(state, 400),
                    "FULL CURRENT MANUSCRIPT": manuscript,
                },
            )
            text = out.get("revised_content", "").strip()
            if text:
                revised[key] = text
            changes += out.get("changes_made", [])
            unresolved += out.get("unresolved_issues", [])
            print(f"Revised section: {key}")
        except Exception as exc:  # noqa: BLE001
            print(f"Revision failed for {key}: {exc}")
            unresolved.append(f"Revision failed for {key}: {exc}")

    summary = f"Revision cycle {count + 1}. Sections revised: {', '.join(revised) or 'none'}."
    if changes:
        summary += " Changes: " + "; ".join(changes)
    if unresolved:
        summary += " Unresolved: " + "; ".join(unresolved)

    update = {
        "revision_count": count + 1,
        "current_stage": "revision",
        "is_approved": False,
        "review_feedback": summary,
        "citation_feedback": "",
        "claim_feedback": "",
        "consistency_feedback": "",
        "review_issues": [],
        "citation_issues": [],
        "claim_issues": [],
        "consistency_issues": [],
        "final_validation_status": "",
        "final_validation_issues": [],
        "final_validation_warnings": [],
    }
    update.update(revised)
    return update



# EXPORT PREPARATION  (numeric IEEE citations: [SRC3] -> [1])



def _ref_string(ref: Any) -> str:
    if not isinstance(ref, dict):
        return str(ref)
    authors = ref.get("authors", "")
    if isinstance(authors, list):
        def ieee_name(name: Any) -> str:
            words = str(name).replace(",", " ").split()
            if len(words) < 2:
                return str(name)
            return " ".join(f"{word[0]}." for word in words[:-1]) + f" {words[-1]}"
        rendered = [ieee_name(author) for author in authors if author]
        if len(rendered) == 1:
            authors = rendered[0]
        elif len(rendered) == 2:
            authors = f"{rendered[0]} and {rendered[1]}"
        elif rendered:
            authors = ", ".join(rendered[:-1]) + f", and {rendered[-1]}"
        else:
            authors = ""
    parts: list[str] = []
    if authors:
        parts.append(str(authors))
    if ref.get("title"):
        parts.append(f'"{ref["title"]}"')
    if ref.get("venue"):
        parts.append(str(ref["venue"]))
    volume_issue = []
    if ref.get("volume"):
        volume_issue.append(f"vol. {ref['volume']}")
    if ref.get("issue"):
        volume_issue.append(f"no. {ref['issue']}")
    if ref.get("pages"):
        volume_issue.append(f"pp. {ref['pages']}")
    if volume_issue:
        parts.append(", ".join(volume_issue))
    if ref.get("year"):
        parts.append(str(ref["year"]))
    if ref.get("doi"):
        doi = str(ref["doi"]).replace("https://doi.org/", "")
        parts.append(f"doi: {doi}")
    elif ref.get("url"):
        parts.append(f"[Online]. Available: {ref['url']}")
    return ", ".join(parts)


def prepare_export(state: ResearchState) -> dict:
    """Return title/abstract/sections/references with numeric citations applied."""
    refs = state.get("references", [])
    by_id = {r.get("source_id"): r for r in refs if isinstance(r, dict)}

    texts = {"abstract": state.get("abstract", "")}
    for _, key in SECTION_ORDER:
        texts[key] = state.get(key, "")

    order: list[str] = []
    for key in ["abstract"] + SECTION_KEYS:
        for m in _CITE_RE.finditer(texts[key] or ""):
            for sid in re.split(r"\s*,\s*", m.group(1)):
                if sid not in order:
                    order.append(sid)

    number = {sid: i + 1 for i, sid in enumerate(order)}

    def sub(text: str) -> str:
        return _CITE_RE.sub(
            lambda m: "[" + ", ".join(str(number[s]) for s in re.split(r"\s*,\s*", m.group(1))) + "]",
            text or "",
        )

    # IEEE references are only emitted when they are cited in the manuscript.
    # This prevents an uncited bibliography and exposes unresolved source IDs to
    # final validation instead of silently exporting placeholders.
    ref_strings = [
        _ref_string(by_id[sid]) if sid in by_id else f"Unknown source {sid}"
        for sid in order
    ]

    roman = ("I", "II", "III", "IV", "V", "VI", "VII")
    metric_rows = state.get("actual_results", {}).get("model_metrics", [])
    if isinstance(metric_rows, list) and metric_rows and all(isinstance(row, dict) for row in metric_rows):
        metric_keys = list(dict.fromkeys(key for row in metric_rows for key in row))
        table_text = "Supplied model and metric comparison\n" + " | ".join(metric_keys) + "\n"
        table_text += "\n".join(" | ".join(str(row.get(key, "")) for key in metric_keys) for row in metric_rows)
        texts["results_and_discussion"] = (texts["results_and_discussion"] + "\n\n" + table_text).strip()
    return {
        "title": state.get("selected_title", ""),
        "abstract": sub(texts["abstract"]),
        "index_terms": state.get("index_terms", []),
        "sections": [
            (roman[i], title, sub(texts[key]))
            for i, (title, key) in enumerate(SECTION_ORDER)
            if texts[key]
        ],
        "references": ref_strings,
        "missing_refs": [sid for sid in order if sid not in by_id],
        "architecture_diagram": state.get("architecture_diagram", ""),
        "results_chart": state.get("results_chart", ""),
    }


def napkin_request_node(state: ResearchState) -> dict:
    """Ask the bound Napkin tool model to request a diagram for Proposed Work."""
    print("\n--- [Stage 17] Napkin Architecture Diagram ---")
    output_dir = state.get("output_dir") or os.path.join("outputs", "final")
    os.makedirs(output_dir, exist_ok=True)
    profile = state.get("project_profile", {})
    content = (
        f"System architecture and component flow for "
        f"{profile.get('research_title') or 'the proposed system'}. "
        f"Use only these described details; do not add components: "
        f"{state.get('proposed_work', '')}"
    )
    context = (
        "Create a clear academic architecture diagram showing only the "
        "described components, their relationships, and system flow."
    )
    output_path = os.path.join(output_dir, "architecture_diagram.png")
    response = napkin_llm_with_tools.invoke(
        [
            SystemMessage(
                content=(
                    f"{SUPERVISOR_PROMPT}\n\nCall generate_napkin_visual exactly once using the supplied "
                    "content, context, and output_path. Do not answer in prose."
                )
            ),
            HumanMessage(
                content=json.dumps(
                    {"content": content, "context": context, "output_path": output_path}
                )
            ),
        ]
    )
    calls = getattr(response, "tool_calls", [])
    if len(calls) != 1 or calls[0].get("name") != "generate_napkin_visual":
        logging.warning("Napkin model did not request the expected diagram tool.")
        return {"messages": [response]}

    call = calls[0]
    safe_call = {
        "name": "generate_napkin_visual",
        "args": {"content": content, "context": context, "output_path": output_path},
        "id": call["id"],
        "type": "tool_call",
    }
    return {"messages": [response.model_copy(update={"tool_calls": [safe_call]})]}


def route_after_napkin_request(state: ResearchState) -> str:
    messages = state.get("messages", [])
    if messages and getattr(messages[-1], "tool_calls", None):
        return "napkin_tool"
    return "document_export"


def napkin_result_node(state: ResearchState) -> dict:
    """Record the image path returned by the Napkin ToolNode."""
    for message in reversed(state.get("messages", [])):
        if isinstance(message, ToolMessage) and message.name == "generate_napkin_visual":
            try:
                result = json.loads(message.content)
            except (TypeError, ValueError):
                logging.warning("Napkin visual tool returned an unreadable response.")
                return {"architecture_diagram": ""}
            if result.get("ok"):
                path = result.get("path", "")
                files = list(state.get("output_files", []))
                if path and path not in files:
                    files.append(path)
                return {"architecture_diagram": path, "output_files": files}
            logging.warning(
                "Napkin architecture diagram unavailable: %s",
                result.get("error", "unknown error"),
            )
            return {"architecture_diagram": ""}
    logging.warning("Napkin tool node completed without a visual result.")
    return {"architecture_diagram": ""}


def generate_results_chart(state: ResearchState, output_dir: str) -> str:
    """Plot model/metric comparisons only when supplied results contain them."""
    results = state.get("actual_results", {})
    rows = results.get("model_metrics") if isinstance(results, dict) else None
    if not isinstance(rows, list) or len(rows) < 2 or not all(isinstance(row, dict) for row in rows):
        return ""
    labels = [str(row.get("model") or row.get("name") or "") for row in rows]
    if not all(labels):
        return ""
    metrics = [key for key in rows[0] if key not in {"model", "name"} and all(
        isinstance(row.get(key), (int, float)) and not isinstance(row.get(key), bool) for row in rows
    )]
    if not metrics:
        return ""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        figure, axis = plt.subplots(figsize=(7, 4))
        width = 0.8 / len(metrics)
        for index, metric in enumerate(metrics):
            positions = [i - 0.4 + width / 2 + index * width for i in range(len(labels))]
            axis.bar(positions, [row[metric] for row in rows], width, label=metric)
        axis.set_xticks(range(len(labels)), labels, rotation=20, ha="right")
        axis.set_ylabel("Supplied metric value")
        axis.set_title("Performance comparison from supplied results")
        axis.legend()
        figure.tight_layout()
        path = os.path.join(output_dir, "results_comparison.png")
        figure.savefig(path, dpi=180)
        plt.close(figure)
        return path
    except Exception as exc:  # noqa: BLE001
        logging.warning("Could not plot supplied results: %s", exc)
        return ""


def render_markdown(state: ResearchState) -> str:
    d = prepare_export(state)
    parts = []
    if d["title"]:
        parts.append(f"# {d['title']}")
    if d["abstract"]:
        parts.append(f"## Abstract\n\n{d['abstract']}")
    if d["index_terms"]:
        parts.append("## Keywords\n\n" + ", ".join(d["index_terms"]))
    for number, title, text in d["sections"]:
        parts.append(f"## {number}. {title}\n\n{text}")
    parts.append("## References\n\n" + "\n".join(f"[{i}] {r}" for i, r in enumerate(d["references"], 1)))
    return "\n\n".join(parts)



# 14. FORMATTING





formatting_llm = structured(FormattingResult)

FORMATTING_PROMPT = NO_INVENTION + """
You are the Formatting Agent of PaperForge AI. FORMATTING ONLY.
Organise the verified manuscript into a clean IEEE-style structure (title,
abstract, Keywords, Introduction, Motivation, Related Work, Research Gaps,
Proposed Work, Results and Discussion, Conclusion and Future Work).
- Do NOT change scientific content, facts, numbers, dataset/model names, metrics.
- Preserve every equation, symbol, definition and equation number exactly.
- Keep citation markers such as [SRC3] EXACTLY as they are.
- Do not add claims, results, references, figures or tables.
- Use the selected title if provided; keep existing keywords.
- Only tidy paragraphs, whitespace and structure. If a section is fine, return it as is.
"""


def _prefer(new: str, old: str) -> str:
    """Use the formatted text unless it is empty or suspiciously shorter (content loss)."""
    if new and len(new) >= 0.7 * len(old or ""):
        return new
    return old or new or ""


def formatting_node(state: ResearchState) -> dict:
    print("\n--- [Stage 15] Formatting ---")
    formatted: dict = {}
    try:
        formatted = run_agent(
            formatting_llm,
            FORMATTING_PROMPT,
            {
                "VERIFIED MANUSCRIPT": build_manuscript(state),
                "SELECTED TITLE": state.get("selected_title", ""),
                "TITLE CANDIDATES": state.get("title_candidates", []),
                "INDEX TERMS": state.get("index_terms", []),
            },
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Formatting LLM failed, keeping original text: {exc}")

    update: dict[str, Any] = {}
    for key in ["abstract"] + SECTION_KEYS:
        update[key] = _prefer(formatted.get(key, ""), state.get(key, ""))

    titles = state.get("title_candidates", [])
    update["selected_title"] = (
        state.get("selected_title") or formatted.get("title") or (titles[0] if titles else "")
    )
    update["index_terms"] = formatted.get("index_terms") or state.get("index_terms", [])

    merged = {**state, **update}
    update["final_manuscript"] = render_markdown(merged)
    update["verification_results"] = [
        {"verification_type": "formatting", "status": "completed", "notes": formatted.get("formatting_notes", [])}
    ]
    return update


# 15. HUMANIZATION


def humanizer_node(state: ResearchState) -> dict:
    """Polish prose through the configured GoHumanize Space before validation."""
    print("\n--- [Stage 16] Humanization ---")
    if not os.getenv("GOHUMANIZE_SPACE_ID", "").strip():
        note = "Skipped: GOHUMANIZE_SPACE_ID is not configured."
        print(note)
        return {
            "final_manuscript": render_markdown(state),
            "verification_results": [
                {"verification_type": "humanization", "status": "skipped", "notes": [note]}
            ],
        }

    update: dict[str, Any] = {}
    changed: list[str] = []
    errors: list[str] = []
    for key in ["abstract"] + SECTION_KEYS:
        original = state.get(key, "")
        if not original.strip():
            continue
        try:
            revised = humanize_text(original)
            # Guard against accidental truncation from remote inference.
            if revised.strip() and len(revised) >= 0.7 * len(original):
                update[key] = revised
                if revised != original:
                    changed.append(key)
            else:
                update[key] = original
                errors.append(f"{key}: output was unexpectedly short; retained formatted text.")
        except Exception as exc:  # noqa: BLE001
            update[key] = original
            errors.append(f"{key}: {type(exc).__name__}: {str(exc)[:180]}")

    merged = {**state, **update}
    update["final_manuscript"] = render_markdown(merged)
    outcome = "completed" if changed else ("completed_no_changes" if not errors else "partial")
    update["verification_results"] = [
        {
            "verification_type": "humanization",
            "status": outcome,
            "sections": changed,
            "notes": errors,
        }
    ]
    print(f"Humanized sections: {', '.join(changed) or 'none'}")
    if errors:
        print("Humanization issues: " + "; ".join(errors))
    return update



# 16. FINAL VALIDATION





final_validation_llm = groq_structured(FinalValidationResult)

FINAL_VALIDATION_PROMPT = NO_INVENTION + """
You are the Final Validation Agent of PaperForge AI. VALIDATION ONLY: do not
rewrite anything. Decide whether the manuscript is ready to export to DOCX/PDF/LaTeX.

Check: required content present (title, abstract, index terms, Introduction,
Motivation, Related Work, Research Gaps, Proposed Work, Results and Discussion,
Conclusion and Future Work, and references when citations are used); no
placeholder text (TBD, TODO, INSERT HERE, PLACEHOLDER, XXX); references not
obviously empty or disconnected from citations; no unresolved CRITICAL
verification issue.

Status: pass (ready), needs_revision (unresolved issue must be fixed),
insufficient_evidence (missing evidence prevents reliable validation).
List each concrete problem in issues (short strings; name the affected section
when relevant) and minor concerns in warnings.
"""

_PLACEHOLDER_RE = re.compile(r"\b(TBD|TODO|INSERT HERE|PLACEHOLDER|YOUR TEXT HERE|ADD FIGURE|ADD TABLE|XXX)\b")


def final_validation_node(state: ResearchState) -> dict:
    print("\n--- [Stage 17] Final Validation ---")
    llm_out = run_agent(
        final_validation_llm,
        FINAL_VALIDATION_PROMPT,
        {
            "FINAL MANUSCRIPT": state.get("final_manuscript", ""),
            "REFERENCES": state.get("references", []),
            "CITATION ISSUES": state.get("citation_issues", []),
            "CLAIM ISSUES": state.get("claim_issues", []),
            "CONSISTENCY ISSUES": state.get("consistency_issues", []),
            "REVIEW ISSUES": state.get("review_issues", []),
        },
        limit=MANUSCRIPT_CHARS,
    )

    # Deterministic checks
    det: list[str] = []
    if not state.get("final_manuscript", "").strip():
        det.append("Final manuscript is empty.")
    for label, key in [
        ("Title", "selected_title"),
        ("Abstract", "abstract"),
        ("Index terms", "index_terms"),
        *SECTION_ORDER,
    ]:
        value = state.get(key, "")
        present = bool(value) if isinstance(value, (list, dict)) else bool(str(value).strip())
        if not present:
            det.append(f"{label} is missing.")
    if _PLACEHOLDER_RE.search(state.get("final_manuscript", "")):
        det.append("Placeholder text remains in the manuscript.")

    # Re-check citation integrity after revision/formatting.  The workflow may
    # revise text after the dedicated citation agent has run, so export must
    # never rely on a stale verification result.
    current_records = build_citation_records(state)
    cited_ids = {record.get("citation_id") for record in current_records if record.get("citation_id")}
    reference_by_id = {ref.get("source_id"): ref for ref in state.get("references", []) if isinstance(ref, dict)}
    if state.get("literature_results") and not cited_ids:
        det.append("Retrieved literature is present but no in-text citations are used.")
    for source_id in cited_ids:
        ref = reference_by_id.get(source_id)
        if not ref:
            det.append(f"Citation {source_id} has no retrieved reference entry.")
        elif not ref.get("title") or not ref.get("authors") or not ref.get("year") or not (ref.get("doi") or ref.get("url")):
            det.append(f"Citation {source_id} has incomplete source metadata.")
    malformed = [m.group(0) for m in re.finditer(r"\[SRC[^\]]*\]", state.get("final_manuscript", "")) if not _CITE_RE.fullmatch(m.group(0))]
    if malformed:
        det.append("Malformed source citation marker(s): " + ", ".join(sorted(set(malformed))) + ".")

    warnings = list(llm_out.get("warnings", []))
    export = prepare_export(state)
    if export["missing_refs"]:
        det.append(f"Citations without reference entries: {', '.join(export['missing_refs'])}.")

    status_llm = llm_out.get("overall_status", "")
    if det:
        status = "needs_revision"
    elif status_llm == "pass":
        status = "pass"
    elif status_llm == "insufficient_evidence":
        status = "insufficient_evidence"
    else:
        status = "needs_revision"

    issues = det + list(llm_out.get("issues", []))
    return {
        "final_validation_status": status,
        "final_validation_issues": issues,
        "final_validation_warnings": warnings,
        "verification_results": [
            {
                "verification_type": "final_validation",
                "status": status,
                "issues": issues,
                "warnings": warnings,
                "summary": llm_out.get("summary", ""),
            }
        ],
    }


PAPER_EVALUATION_PROMPT = NO_INVENTION + """
You are PaperForge's independent paper-quality evaluator. Evaluate the supplied
final manuscript and evidence; do not rewrite it or infer facts that are absent.
Score each dimension from 1 (poor) to 5 (excellent), with a concise evidence-
based rationale:
- completeness: required scholarly content and adequate coverage;
- clarity: readability, organization, and coherent argument;
- project_alignment: fidelity to the supplied project profile and actual results;
- academic_structure: appropriate research-paper organization and scholarly tone;
- evidence_grounding: claims, results, and citations are traceable to supplied
  evidence and references.
The overall_score is the arithmetic mean of the five dimension scores, rounded to
one decimal. List specific strengths and improvement areas. Do not reward an
unsupported result or fabricate missing content. If equations are provided,
assess only the mathematical clarity and consistency with the stated method and
evidence; explain uncertainty instead of assuming correctness. Give one score
from 1 to 5 and rationale for every supplied equation, preserving its text.
"""


paper_evaluation_llm = mistral_evaluation_model.with_structured_output(PaperEvaluationReport)


def paper_evaluation_node(state: ResearchState) -> dict:
    print("\n--- [Stage 18] Automated Paper Evaluation (Mistral) ---")
    report = run_agent(
        paper_evaluation_llm,
        PAPER_EVALUATION_PROMPT,
        {
            "FINAL MANUSCRIPT": state.get("final_manuscript", ""),
            "PROJECT PROFILE": state.get("project_profile", {}),
            "ACTUAL PROJECT RESULTS": state.get("actual_results", {}),
            "REFERENCES": state.get("references", []),
            "VERIFICATION RESULTS": state.get("verification_results", []),
            "EQUATIONS": state.get("formula_records", []),
        },
        limit=MANUSCRIPT_CHARS,
    )
    report["evaluated_at"] = datetime.now(timezone.utc).isoformat()
    return {
        "paper_evaluation": report,
        "verification_results": [{
            "verification_type": "automated_paper_evaluation",
            "status": "completed",
            "overall_score": report.get("overall_score"),
            "summary": report.get("summary", ""),
            "improvement_areas": report.get("improvement_areas", []),
        }],
    }


def route_after_final_validation(state: ResearchState) -> str:
    should_export = state.get("final_validation_status", "").strip().lower() == "pass"
    max_revisions = state.get("max_revisions", MAX_REVISIONS)
    if not should_export and state.get("revision_count", 0) >= max_revisions:
        print("Revision cap reached - exporting with unresolved validation issues.")
        should_export = True
    return "paper_evaluation" if should_export else "revision"


def route_after_paper_evaluation(state: ResearchState) -> str:
    if (
        state.get("generate_architecture_diagram", False)
        and os.getenv("NAPKIN_API_KEY", "").strip()
        and state.get("proposed_work", "").strip()
    ):
        return "napkin_request"
    return "document_export"



# 16. DOCUMENT EXPORT



def _author_entries(state: ResearchState) -> list[dict[str, Any]]:
    entries = []
    for author in state.get("paper_metadata", {}).get("authors", []):
        fields = [part.strip() for part in str(author).split("|")]
        if fields and fields[0]:
            entries.append({"name": fields[0], "details": [part for part in fields[1:] if part]})
    return entries


def _latex_author_block(author: dict[str, Any], number: int) -> str:
    name = _tex(author["name"])
    details = r"\\".join(_tex(detail) for detail in author["details"])
    affiliation = f"\\IEEEauthorblockA{{{details}}}" if details else ""
    return f"\\IEEEauthorblockN{{\\textsuperscript{{[{number}]}} {name}}}{affiliation}"


def export_docx(state: ResearchState, output_dir: str) -> str:
    d = prepare_export(state)
    path = os.path.join(output_dir, "PaperForge_Final.docx")
    doc = Document()

    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Times New Roman", Pt(10)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    first = doc.sections[0]
    first.top_margin = first.bottom_margin = Inches(.75)
    first.left_margin = first.right_margin = Inches(.7)

    def para(text="", center=False, bold=False, size=10):
        p = doc.add_paragraph()
        is_equation = bool(re.match(r"^\s*.+\s=\s.+\s+\(\d+\)\s*$", text.strip()))
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if center or is_equation else WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_after = Pt(4)
        r = p.add_run(text)
        font_name = "Cambria Math" if is_equation else "Times New Roman"
        r.bold, r.font.name, r.font.size = bold, font_name, Pt(size)
        for font_slot in ("ascii", "hAnsi", "eastAsia", "cs"):
            r._element.rPr.rFonts.set(qn(f"w:{font_slot}"), font_name)
        return p

    def columns(section, count):
        cols = section._sectPr.first_child_found_in("w:cols")
        if cols is None:
            cols = OxmlElement("w:cols")
            section._sectPr.append(cols)
        cols.set(qn("w:num"), str(count))
        cols.set(qn("w:space"), "360")

    if d["title"]:
        para(d["title"], center=True, bold=True, size=16)
    authors = _author_entries(state)
    if authors:
        author_table = doc.add_table(rows=(len(authors) + 2) // 3, cols=3)
        author_table.autofit = False
        for row in author_table.rows:
            for cell in row.cells:
                cell.width = Inches(2.15)
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            border = OxmlElement(f"w:{edge}")
            border.set(qn("w:val"), "nil")
            borders.append(border)
        author_table._tbl.tblPr.append(borders)
        for index, author in enumerate(authors):
            cell = author_table.cell(index // 3, index % 3)
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(0)
            name_run = paragraph.add_run(f"[{index + 1}] {author['name']}")
            name_run.bold = False
            name_run.font.name, name_run.font.size = "Times New Roman", Pt(10)
            for detail in author["details"]:
                detail_paragraph = cell.add_paragraph()
                detail_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                detail_paragraph.paragraph_format.space_after = Pt(0)
                detail_run = detail_paragraph.add_run(detail)
                detail_run.font.name, detail_run.font.size = "Times New Roman", Pt(9)
        doc.add_paragraph()

    body = doc.add_section(WD_SECTION.CONTINUOUS)
    body.top_margin = body.bottom_margin = Inches(.75)
    body.left_margin = body.right_margin = Inches(.7)
    columns(body, 2)
    if d["abstract"]:
        para("Abstract— " + d["abstract"], bold=True)
    if d["index_terms"]:
        para("Keywords— " + ", ".join(d["index_terms"]), bold=True)

    for number, title, text in d["sections"]:
        para(f"{number}. {title.upper()}", center=True, bold=True)
        for text_para in re.split(r"\n\s*\n", text):
            if text_para.strip():
                para(text_para.strip())
        if title.lower() == "proposed work" and d["architecture_diagram"]:
            doc.add_picture(d["architecture_diagram"], width=Inches(3.4))
            para("Fig. 1. System architecture and component flow.", size=8)
        if title.lower() == "results and discussion" and d["results_chart"]:
            doc.add_picture(d["results_chart"], width=Inches(3.4))
            para("Fig. 2. Performance comparison using supplied model_metrics data.", size=8)

    para("REFERENCES", center=True, bold=True)
    for i, r in enumerate(d["references"], 1):
        para(f"[{i}] {r}", size=8)

    doc.save(path)
    return path


def _pdf_escape(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def export_pdf(state: ResearchState, output_dir: str) -> str:
    d = prepare_export(state)
    path = os.path.join(output_dir, "PaperForge_Final.pdf")
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(path, pagesize=A4, rightMargin=50, leftMargin=50, topMargin=50, bottomMargin=50)
    story: list = []

    def block(text: str):
        story.append(Paragraph(_pdf_escape(text).replace("\n", "<br/>"), styles["BodyText"]))
        story.append(Spacer(1, 8))

    if d["title"]:
        story.append(Paragraph(_pdf_escape(d["title"]), styles["Title"]))
        story.append(Spacer(1, 12))
    authors = _author_entries(state)
    if authors:
        author_style = styles["BodyText"].clone("AuthorBlock")
        author_style.alignment = TA_CENTER
        author_cells = [
            Paragraph(
                f"<super>[{index + 1}]</super> {_pdf_escape(author['name'])}<br/>"
                + "<br/>".join(_pdf_escape(detail) for detail in author["details"]),
                author_style,
            )
            for index, author in enumerate(authors)
        ]
        author_rows = [author_cells[index:index + 3] for index in range(0, len(author_cells), 3)]
        if len(author_rows[-1]) < 3:
            author_rows[-1].extend([""] * (3 - len(author_rows[-1])))
        author_table = Table(author_rows, colWidths=[(A4[0] - 100) / 3] * 3, hAlign="CENTER")
        author_table.setStyle(TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ]))
        story.extend([author_table, Spacer(1, 8)])
    if d["abstract"]:
        story.append(Paragraph("Abstract", styles["Heading1"]))
        block(d["abstract"])
    if d["index_terms"]:
        story.append(Paragraph("Keywords", styles["Heading1"]))
        block(", ".join(d["index_terms"]))

    for number, title, text in d["sections"]:
        story.append(Paragraph(f"{number}. {_pdf_escape(title)}", styles["Heading1"]))
        block(text)
        if title.lower() == "proposed work" and d["architecture_diagram"]:
            story.append(ReportLabImage(d["architecture_diagram"], width=430, height=260, kind="proportional"))
            block("Fig. 1. System architecture and component flow.")
        if title.lower() == "results and discussion" and d["results_chart"]:
            story.append(ReportLabImage(d["results_chart"], width=430, height=260, kind="proportional"))
            block("Fig. 2. Performance comparison using supplied model_metrics data.")

    story.append(Paragraph("References", styles["Heading1"]))
    for i, r in enumerate(d["references"], 1):
        block(f"[{i}] {r}")

    doc.build(story)
    return path


_TEX_SPECIALS = [
    ("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
    ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}"),
]


def _tex(s: str) -> str:
    out = str(s)
    # Escape backslash first via placeholder so later replacements don't touch it.
    out = out.replace("\\", "\x00")
    for ch, rep in _TEX_SPECIALS[1:]:
        out = out.replace(ch, rep)
    return out.replace("\x00", _TEX_SPECIALS[0][1])


def export_latex(state: ResearchState, output_dir: str) -> str:
    d = prepare_export(state)
    path = os.path.join(output_dir, "PaperForge_Final.tex")
    tex = [
        "\\documentclass[conference]{IEEEtran}",
        "\\usepackage{graphicx,amsmath,booktabs,url}",
        "\\begin{document}",
        f"\\title{{{_tex(d['title'])}}}",
        "\\author{" + " \\and ".join(
            _latex_author_block(author, index + 1)
            for index, author in enumerate(_author_entries(state))
        ) + "}",
        "\\maketitle",
    ]
    if d["abstract"]:
        tex.append(f"\\begin{{abstract}}\n{_tex(d['abstract'])}\n\\end{{abstract}}")
    if d["index_terms"]:
        tex.append(f"\\begin{{IEEEkeywords}}\n{_tex(', '.join(d['index_terms']))}\n\\end{{IEEEkeywords}}")
    for _, title, text in d["sections"]:
        tex.append(f"\\section{{{_tex(title)}}}\n\n{_tex(text)}")
        if title.lower() == "proposed work" and d["architecture_diagram"]:
            tex.append("\\begin{figure}[htbp]\\centering\\includegraphics[width=0.9\\linewidth]{architecture_diagram.png}\\caption{System architecture and component flow.}\\end{figure}")
        if title.lower() == "results and discussion" and d["results_chart"]:
            tex.append("\\begin{figure}[htbp]\\centering\\includegraphics[width=0.9\\linewidth]{results_comparison.png}\\caption{Performance comparison using supplied model metrics.}\\end{figure}")
    tex.append("\\begin{thebibliography}{99}")
    for i, r in enumerate(d["references"], 1):
        tex.append(f"\\bibitem{{ref{i}}} {_tex(r)}")
    tex.append("\\end{thebibliography}")
    tex.append("\\end{document}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(tex) + "\n")
    return path


def document_export_node(state: ResearchState) -> dict:
    print("\n--- [Stage 18] Document Export ---")
    status = state.get("final_validation_status", "")
    forced = state.get("revision_count", 0) >= state.get("max_revisions", MAX_REVISIONS)
    if status != "pass" and not forced:
        print("Export skipped: final validation did not pass.")
        return {"output_files": state.get("output_files", [])}
    if status != "pass":
        print("WARNING: exporting a manuscript with unresolved validation issues:")
        for issue in state.get("final_validation_issues", []):
            print(f"  - {issue}")

    output_dir = state.get("output_dir") or os.path.join("outputs", "final")
    os.makedirs(output_dir, exist_ok=True)
    chart_path = generate_results_chart(state, output_dir)
    state = {**state, "results_chart": chart_path}
    files = list(state.get("output_files", []))
    if chart_path and chart_path not in files:
        files.append(chart_path)
    for label, fn in (("DOCX", export_docx), ("PDF", export_pdf), ("LaTeX", export_latex)):
        try:
            p = fn(state, output_dir)
            files.append(p)
            print(f"{label} generated: {p}")
        except Exception as exc:  # noqa: BLE001
            print(f"{label} generation failed: {exc}")
    return {"output_files": files}



# GRAPH


graph = StateGraph(ResearchState)

# Nodes that call an LLM get the retry policy (handles transient 429/5xx).
graph.add_node("supervisor", supervisor_node)
graph.add_node("project_understanding", project_understanding_node, retry_policy=RETRY)
graph.add_node("research_planner", research_planner_node, retry_policy=RETRY)
graph.add_node("literature_research", literature_research_node, retry_policy=RETRY)
graph.add_node("literature_search_tools", ToolNode([search_semantic_scholar, search_arxiv]))
graph.add_node("napkin_request", napkin_request_node)
graph.add_node("napkin_tool", ToolNode([generate_napkin_visual]))
graph.add_node("napkin_result", napkin_result_node)
graph.add_node("collect_literature", collect_literature_node)
graph.add_node("paper_filtering", paper_filtering_node)
graph.add_node("literature_analysis", literature_analysis_node, retry_policy=RETRY)
graph.add_node("literature_synthesis", literature_synthesis_node, retry_policy=RETRY)
graph.add_node("research_gap", research_gap_node, retry_policy=RETRY)
graph.add_node("paper_outline", paper_outline_node, retry_policy=RETRY)
graph.add_node("outline_review", outline_review_node, retry_policy=RETRY)
graph.add_node("human_approval", human_approval_node)
graph.add_node("writer", writer_node, retry_policy=RETRY)
graph.add_node("formula_writer", formula_writer_node, retry_policy=RETRY)
graph.add_node("citation_verification", citation_verification_node, retry_policy=RETRY)
graph.add_node("claim_verification", claim_verification_node, retry_policy=RETRY)
graph.add_node("consistency_verification", consistency_verification_node, retry_policy=RETRY)
graph.add_node("review", review_node, retry_policy=RETRY)
graph.add_node("revision", revision_node, retry_policy=RETRY)
graph.add_node("formatting", formatting_node, retry_policy=RETRY)
graph.add_node("humanizer", humanizer_node)
graph.add_node("final_validation", final_validation_node, retry_policy=RETRY)
graph.add_node("paper_evaluation", paper_evaluation_node, retry_policy=RETRY)
graph.add_node("document_export", document_export_node)

graph.add_edge(START, "supervisor")
graph.add_edge("supervisor", "project_understanding")
graph.add_edge("project_understanding", "research_planner")
graph.add_edge("research_planner", "literature_research")

graph.add_conditional_edges(
    "literature_research",
    route_after_literature,
    {
        "literature_search_tools": "literature_search_tools",
        "literature_research": "literature_research",
        "collect_literature": "collect_literature",
    },
)
graph.add_edge("literature_search_tools", "literature_research")
graph.add_edge("collect_literature", "paper_filtering")
graph.add_edge("paper_filtering", "literature_analysis")
graph.add_edge("literature_analysis", "literature_synthesis")
graph.add_edge("literature_synthesis", "research_gap")

graph.add_edge("research_gap", "paper_outline")
graph.add_edge("paper_outline", "outline_review")
graph.add_conditional_edges(
    "outline_review",
    route_after_outline_review,
    {"human_approval": "human_approval", "research_planner": "research_planner"},
)
graph.add_conditional_edges(
    "human_approval",
    route_after_human_approval,
    {"writer": "writer", "research_planner": "research_planner"},
)


graph.add_conditional_edges(
    "writer",
    route_after_writer,
    {
        "writer": "writer",
        "formula_writer": "formula_writer",
        "citation_verification": "citation_verification",
    },
)
graph.add_edge("formula_writer", "writer")

graph.add_edge("citation_verification", "claim_verification")
graph.add_edge("claim_verification", "consistency_verification")
graph.add_edge("consistency_verification", "review")

graph.add_conditional_edges(
    "review", route_after_review, {"revision": "revision", "formatting": "formatting"}
)
# The approved workflow continues from Revision to Formatting.
graph.add_edge("revision", "formatting")

graph.add_edge("formatting", "humanizer")
graph.add_edge("humanizer", "final_validation")
graph.add_conditional_edges(
    "final_validation",
    route_after_final_validation,
    {
        "paper_evaluation": "paper_evaluation",
        "revision": "revision",
    },
)
graph.add_conditional_edges(
    "paper_evaluation",
    route_after_paper_evaluation,
    {"napkin_request": "napkin_request", "document_export": "document_export"},
)
graph.add_conditional_edges(
    "napkin_request",
    route_after_napkin_request,
    {"napkin_tool": "napkin_tool", "document_export": "document_export"},
)
graph.add_edge("napkin_tool", "napkin_result")
graph.add_edge("napkin_result", "document_export")
graph.add_edge("document_export", END)

app = graph.compile(checkpointer=InMemorySaver())


def configure_checkpointer(checkpointer) -> None:
    """Replace the local in-memory saver with a deployment-persistent saver."""
    global app
    app = graph.compile(checkpointer=checkpointer)



# RUN



def _ask_approval(payload: dict) -> dict:
    print("\n" + "=" * 70)
    print("OUTLINE APPROVAL REQUIRED")
    print("=" * 70)
    titles = payload.get("title_candidates", [])
    for i, t in enumerate(titles, 1):
        print(f"  Title {i}: {t}")
    for s in payload.get("paper_outline", {}).get("sections", []):
        print(f"\n  {s.get('section_number', '')} {s.get('title', '')}: {s.get('purpose', '')}")
        for kp in s.get("key_points", []):
            print(f"     - {kp}")
    print()
    answer = input("Approve outline? [y/n]: ").strip().lower()
    if answer.startswith("y"):
        resume: dict[str, Any] = {"status": "approved", "feedback": ""}
        if titles:
            pick = input(f"Choose title 1-{len(titles)} (Enter = 1): ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(titles):
                resume["selected_title"] = titles[int(pick) - 1]
        return resume
    return {"status": "rejected", "feedback": input("Feedback for the planner: ").strip()}


if __name__ == "__main__":
    initial_state = {
        "project_description": "Build an AI system that generates research papers from project data and literature.",
        "uploaded_files": [],
        "messages": [],
        
        "actual_results": {},
    }
    config = {"configurable": {"thread_id": "paperforge-001"}, "recursion_limit": 150}

    result = app.invoke(initial_state, config=config)

    # Human-in-the-loop: resume every time the graph pauses at an interrupt.
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        result = app.invoke(Command(resume=_ask_approval(payload)), config=config)

    print("\nDone.")
    print("Validation status:", result.get("final_validation_status"))
    print("Output files:", result.get("output_files"))
