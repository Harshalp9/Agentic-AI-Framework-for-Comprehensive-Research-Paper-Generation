# PaperForge AI

PaperForge AI is a Streamlit application that helps turn a research project description and supporting evidence into an IEEE-style manuscript. A LangGraph workflow plans the paper, searches Semantic Scholar, drafts its sections, checks citations and claims, reviews the manuscript, and exports documents.

## Features

- Multi-stage research and writing workflow with visible progress.
- Semantic Scholar literature search and source metadata collection.
- Human review and approval of the proposed outline before drafting.
- Citation, claim, consistency, and manuscript validation checks.
- Optional GoHumanize polishing between formatting and final validation.
- Optional project files and experimental CSV/JSON data as evidence.
- DOCX, PDF, and LaTeX exports, plus downloadable Markdown and a verification report.

Generated text should be reviewed before academic or other formal use. Provide measured results and source material yourself; verify all claims, citations, and exports.

## Requirements

- Python 3.10 or newer.
- A Mistral API key for the default model configuration.
- Optional: a Google AI API key for Gemini support, and a Semantic Scholar API key for improved search rate limits.

## Setup

From the project directory, create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the project root and add your provider keys:

```dotenv
MISTRAL_API_KEY=your_mistral_api_key

# Optional Gemini support
GOOGLE_API_KEY=your_google_api_key
PRIMARY_LLM=mistral

# Optional Semantic Scholar key (unauthenticated search is also supported)
SEMANTIC_SCHOLAR_API_KEY=your_semantic_scholar_api_key

# Optional GoHumanize Hugging Face Space (for example: username/gohumanize-demo)
GOHUMANIZE_SPACE_ID=your-username/gohumanize-demo
# Only needed if the Space is private
HF_TOKEN=your_hugging_face_token

# Optional Napkin AI architecture diagrams
NAPKIN_API_KEY=your_napkin_api_token
```

Keep `.env` private and do not commit API keys. `PRIMARY_LLM` can be set to `gemini` when `GOOGLE_API_KEY` is configured. Gemini is optional; Mistral is the default provider.
When configured, the project form lets you opt in to Napkin architecture diagrams. If enabled, the workflow calls Napkin after final validation and before document export, using only the Proposed Work section. If Napkin is unavailable or does not return a visual, document export continues without the diagram. Add verified numeric results and baselines to the supplied results JSON/CSV for comparison tables and charts; unsupported metrics are never fabricated.

To enable final-paper humanization, set `GOHUMANIZE_SPACE_ID` to the Hugging Face owner/Space name for your Gradio Space. `HF_TOKEN` is only required for a private Space. The humanizer runs on the abstract and paper sections after formatting, sends text in requests of at most 5,000 characters, and keeps citations, equations, URLs, and code blocks intact. References are not sent to the service. If the Space is not configured or a request fails, the workflow retains the formatted text and continues to final validation. The Space's free ZeroGPU quota can limit availability; without a Space ID, humanization is skipped.

## Run

Start the Streamlit interface from the project root (the root `app.py` remains a
backward-compatible launcher; the interface implementation lives in `ui/`):

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

### FastAPI service

The REST API exposes the same LangGraph workflow for other clients. Start it in
a second terminal from the project root:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the interactive API reference. The main
routes are `POST /api/v1/runs` to create a run, `GET /api/v1/runs/{run_id}` to
check progress, `POST /api/v1/runs/{run_id}/approval` to approve or reject the
outline, and `GET /api/v1/runs/{run_id}/state` to retrieve the generated state.
Completed runs can be evaluated with `POST /api/v1/runs/{run_id}/evaluation`;
the report is available from `GET /api/v1/runs/{run_id}/evaluation`.
Run creation accepts multipart form data: a `payload` JSON object with
`project_description`, optional `actual_results`, `authors`, and
`generate_architecture_diagram` fields, plus optional project evidence files.
Generated files can be retrieved from
`GET /api/v1/runs/{run_id}/files/{filename}`.

When the FastAPI health endpoint is available, Streamlit submits runs to the
API and polls it for progress, approval requests, state, and downloads. If the
API is not running when a new run is submitted, Streamlit falls back to the
local graph so the original single-process workflow remains available. Once a
run has been accepted by the API, backend errors are shown instead of silently
starting a duplicate local run.

Set `PAPERFORGE_API_URL` in the Streamlit environment to use a non-default API
address. If `PAPERFORGE_API_KEY` is set on the API, set the same value for
Streamlit so its requests include the bearer token. For local development, the
API uses the graph's in-memory checkpoint and run registry; configure an API
key before exposing it outside localhost. A production multi-worker deployment
should move run state and checkpoints to shared persistent storage and use a
durable job queue.

## Use

1. Describe the research problem, objective, method, dataset, evaluation setup, actual results, and known limitations.
2. Optionally attach project notes or evidence files (`.txt`, `.md`, `.csv`, `.json`, `.py`, or `.tex`). Experimental results can be supplied as CSV/JSON files or pasted as a JSON object.
3. Start generation and review the proposed outline, research gap, and retrieved literature.
4. Approve the outline to continue writing, or reject it with feedback to request a revised plan.
5. Review the manuscript and verification results, then download the available files.
6. In the Evaluation tab, rate paper quality and each generated equation; review the recorded end-to-end runtime.

The **Evaluation** tab records end-to-end generation time and reviewer ratings
for paper completeness, clarity, project-evidence alignment, and academic
structure. Each generated equation also carries a SymPy parse check and evidence
quote check, followed by an individual reviewer correctness rating. Evaluation
reports are written to `outputs/evaluations/` and can be downloaded from the UI.
Quality and mathematical correctness scores are human ratings; passing SymPy's
parser alone does not establish that an equation is correct for the project.

The workflow can take several minutes because it calls language-model and literature-search services. Exported manuscript files are written under `outputs/final/`; uploaded project files are stored under `uploads/` by session. These directories may contain generated or user-provided data, so decide whether they belong in version control before staging the repository.

## Configuration

The application reads environment variables from `.env`:

| Variable | Purpose | Default |
| --- | --- | --- |
| `MISTRAL_API_KEY` | Authenticates Mistral requests | Required for the default provider |
| `GOOGLE_API_KEY` | Enables Gemini support and fallback | Not set |
| `PRIMARY_LLM` | Selects the primary structured-output provider (`mistral` or `gemini`) | `mistral` |
| `SEMANTIC_SCHOLAR_API_KEY` | Authenticates Semantic Scholar search requests | Not set |
| `NAPKIN_API_KEY` | Enables Napkin AI architecture diagram generation | Not set |
| `GOHUMANIZE_SPACE_ID` | Enables GoHumanize via a Hugging Face Gradio Space | Not set |
| `HF_TOKEN` | Authenticates access to a private Hugging Face Space | Not set |
| `MAX_REVISIONS` | Maximum automated revision cycles | `2` |
| `MISTRAL_RPS` | Mistral request rate limit | `0.2` |
| `GEMINI_RPS` | Gemini request rate limit | `0.2` |
| `GEMINI_MODEL` | Gemini model name | Defined in `paper.py` |
| `PAPERFORGE_API_KEY` | Optional bearer token required by the FastAPI service when set | Not set for local development |
| `PAPERFORGE_API_URL` | FastAPI base URL used by the Streamlit interface | `http://127.0.0.1:8000` |
| `MAX_PROMPT_CHARS` | Maximum characters included per prompt section | `14000` |

The maximum revision cycles can also be adjusted in the app sidebar.

## Project Files

- `app.py` - backward-compatible Streamlit launcher.
- `ui/streamlit_app.py` - Streamlit interface and workflow controls.
- `api/main.py` - FastAPI routes and run management.
- `api/schemas.py` - validated HTTP request and response models.
- `schemas.py` - Pydantic schemas for structured LLM output.
- `paper.py` - LangGraph research, writing, verification, and export workflow.
- `tools.py` - Semantic Scholar search and Napkin diagram tools.
- `requirements.txt` - Python dependencies.
- `.streamlit/config.toml` - Streamlit theme and server configuration.
