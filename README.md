# PaperForge AI

PaperForge AI is a Streamlit application that helps turn a research project description and supporting evidence into an IEEE-style manuscript. A LangGraph workflow plans the paper, searches Semantic Scholar and arXiv, drafts its sections, checks citations and claims, reviews the manuscript, and exports documents.

## Features

- Multi-stage research and writing workflow with visible progress.
- Semantic Scholar and arXiv literature search with source metadata collection.
- Human review and approval of the proposed outline before drafting.
- Citation, claim, consistency, and manuscript validation checks.
- Optional GoHumanize polishing between formatting and final validation.
- Optional project files and experimental CSV/JSON data as evidence.
- DOCX, PDF, and LaTeX exports, plus downloadable Markdown and a verification report.

Generated text should be reviewed before academic or other formal use. Provide measured results and source material yourself; verify all claims, citations, and exports.

## Requirements

- Python 3.10 or newer.
- A Google AI Studio API key for Gemini paper planning and generation.
- A Groq API key for citation, claim, consistency, and final validation.
- A Mistral API key for automated paper evaluation.
- Optional: a Semantic Scholar API key for improved search rate limits. arXiv search uses its public API and needs no key.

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
GOOGLE_API_KEY=your_google_ai_studio_api_key
GOOGLE_MODEL=gemini-3.5-flash-lite
GROQ_API_KEY=your_groq_api_key
# Optional Groq model override; defaults to openai/gpt-oss-120b
GROQ_MODEL=openai/gpt-oss-120b
# Optional Groq API timeout in seconds; defaults to 120
GROQ_TIMEOUT_SECONDS=120
MISTRAL_API_KEY=your_mistral_api_key
# Optional Mistral model override; defaults to mistral-small-latest
MISTRAL_MODEL=mistral-small-latest

# Optional Semantic Scholar key (unauthenticated search is also supported)
SEMANTIC_SCHOLAR_API_KEY=your_semantic_scholar_api_key

# Optional GoHumanize Hugging Face Space (for example: username/gohumanize-demo)
GOHUMANIZE_SPACE_ID=your-username/gohumanize-demo
# Only needed if the Space is private
HF_TOKEN=your_hugging_face_token

# Optional Napkin AI architecture diagrams
NAPKIN_API_KEY=your_napkin_api_token
```

Keep `.env` private and do not commit API keys. Google Gemini handles planning and paper generation; Groq handles citation, claim, consistency, and final validation; Mistral evaluates the generated manuscript before export. Gemini's free tier has account-specific rate limits; check your Google AI Studio project quota before running large jobs.
When configured, the project form lets you opt in to Napkin architecture diagrams. If enabled, the workflow calls Napkin after final validation and before document export, using only the Proposed Work section. If Napkin is unavailable or does not return a visual, document export continues without the diagram. Add verified numeric results and baselines to the supplied results JSON/CSV for comparison tables and charts; unsupported metrics are never fabricated.

To enable final-paper humanization, set `GOHUMANIZE_SPACE_ID` to the Hugging Face owner/Space name for your Gradio Space. `HF_TOKEN` is only required for a private Space. The humanizer runs on the abstract and paper sections after formatting, sends text in requests of at most 5,000 characters, and keeps citations, equations, URLs, and code blocks intact. References are not sent to the service. If the Space is not configured or a request fails, the workflow retains the formatted text and continues to final validation. The Space's free ZeroGPU quota can limit availability; without a Space ID, humanization is skipped.

## Run

Start the Streamlit interface from the project root (the root `app.py` remains a
backward-compatible launcher; the interface implementation lives in `ui/`):

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

On first visit, create an account with an address ending in `@vit.edu` and a password of at least 12 characters. In production, PaperForge emails a one-time code to verify control of the mailbox; configure SMTP before deployment. Passwords and verification codes are stored as Argon2 hashes. The API issues signed bearer tokens; set `PAPERFORGE_JWT_SECRET` before exposing the service. Each run is associated with its account. Project descriptions, uploaded evidence bytes, generated manuscript text, run events, and final workflow state are stored in the configured database. Local development uses SQLite; Docker Compose uses PostgreSQL.

Authentication endpoints are `POST /api/v1/auth/signup`, `POST /api/v1/auth/verify`, `POST /api/v1/auth/resend-verification`, and `POST /api/v1/auth/login`. Authenticated project endpoints list saved work and retrieve owned uploaded files. Passwords must be at least 12 characters; a verification code expires after 10 minutes and allows five attempts before a resend is needed.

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
Completed runs are evaluated automatically; the report is available from
`GET /api/v1/runs/{run_id}/evaluation`.
Retrieved literature is stored per project and can be fetched with
`GET /api/v1/projects/{project_id}/papers`; the endpoint requires authentication
and returns papers only for projects owned by the signed-in account.
Run creation accepts multipart form data: a `payload` JSON object with
`project_description`, optional `actual_results`, `authors`, and
`generate_architecture_diagram` fields, plus optional project evidence files.
Generated files can be retrieved from
`GET /api/v1/runs/{run_id}/files/{filename}`.

Streamlit submits account-owned runs to the API and polls it for progress,
approval requests, state, and downloads. If the API is unavailable, the UI
reports an error instead of creating a local run that would not be persisted
under the signed-in account.

Set `PAPERFORGE_API_URL` in the Streamlit environment to use a non-default API
address. Run requests require the signed-in account token and enforce project
ownership. Local development stores graph checkpoints in a persistent SQLite
checkpoint database alongside the project database. In Docker Compose, the API
uses PostgreSQL checkpoints; project records,
uploads, manuscript text, run events, and pending work are also persisted.
Queued work is persisted in PostgreSQL and picked up after an API restart. A
run already executing during shutdown is marked interrupted for owner recovery.
Deploy one API replica because the API's run-state cache is process-local.
The signed-in owner can choose Resume or Stop from the Streamlit sidebar, then
delete stopped projects there. Project deletion also removes its saved papers,
uploaded evidence, and graph checkpoint.
An active run can be stopped from the sidebar; the current workflow step is
allowed to finish before the stop takes effect.

## Use

1. Describe the research problem, objective, method, dataset, evaluation setup, actual results, and known limitations.
2. Optionally attach project notes or evidence files (`.txt`, `.md`, `.csv`, `.json`, `.py`, or `.tex`). Experimental results can be supplied as CSV/JSON files or pasted as a JSON object.
3. Start generation and review the proposed outline, research gap, and retrieved literature.
4. Approve the outline to continue writing, or reject it with feedback to request a revised plan.
5. Review the manuscript and verification results, then download the available files.
6. Review the automatically generated paper evaluation and download its report from the Evaluation tab.

The **Evaluation** tab shows Mistral's 1–5 scores for completeness, clarity,
project alignment, academic structure, and evidence grounding, with rationales,
strengths, improvement areas, and equation assessments when equations are
present. Evaluation reports are written automatically to `outputs/evaluations/`
and can be downloaded from the UI.

The workflow can take several minutes because it calls language-model and literature-search services. Exported manuscript files are written under `outputs/final/`; uploaded project files are stored under `uploads/` by session. These directories may contain generated or user-provided data, so decide whether they belong in version control before staging the repository.

## Configuration

The application reads environment variables from `.env`:

| Variable | Purpose | Default |
| --- | --- | --- |
| `GOOGLE_API_KEY` | Authenticates Gemini planning and writing requests | Required |
| `GOOGLE_MODEL` | Gemini model used for planning and writing | `gemini-3.5-flash-lite` |
| `GROQ_API_KEY` | Authenticates verification requests | Required |
| `GROQ_MODEL` | Groq model used for verification | `openai/gpt-oss-120b` |
| `GROQ_TIMEOUT_SECONDS` | Maximum wait for Groq inference requests | `120` |
| `MISTRAL_API_KEY` | Authenticates automated paper evaluation requests | Required |
| `MISTRAL_MODEL` | Model used for automated paper evaluation | `mistral-small-latest` |
| `SEMANTIC_SCHOLAR_API_KEY` | Authenticates Semantic Scholar search requests | Not set |
| `NAPKIN_API_KEY` | Enables Napkin AI architecture diagram generation | Not set |
| `GOHUMANIZE_SPACE_ID` | Enables GoHumanize via a Hugging Face Gradio Space | Not set |
| `HF_TOKEN` | Authenticates access to a private Hugging Face Space | Not set |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM` | Sends production college email verification codes | Required in production |
| `DOMAIN` | Public hostname used by Caddy for HTTPS | Required by Docker Compose |
| `SENTRY_DSN` | Enables privacy-scrubbed FastAPI error reporting | Not set |
| `MAX_REVISIONS` | Maximum automated revision cycles | `2` |
| `GENERATION_RPS` | Shared writing model request rate limit | `0.5` |
| `PAPERFORGE_API_URL` | FastAPI base URL used by the Streamlit interface | `http://127.0.0.1:8000` |
| `PAPERFORGE_JWT_SECRET` | Signs account access tokens | Local development fallback; required in production |
| `PAPERFORGE_SHUTDOWN_TIMEOUT_SECONDS` | Time to drain workflows before process shutdown | `300` |
| `DATABASE_URL` | Async SQLAlchemy database URL | Local SQLite database |
| `PAPERFORGE_MCP_ENABLED` | Routes provider calls through MCP | `true` |
| `MCP_LITERATURE_URL` | Remote literature MCP endpoint | Local stdio server |
| `MCP_WRITING_URL` | Remote writing MCP endpoint | Local stdio server |
| `MCP_LITERATURE_TOKEN` | Literature MCP bearer token | Not set |
| `MCP_WRITING_TOKEN` | Writing MCP bearer token | Not set |
| `MAX_PROMPT_CHARS` | Maximum characters included per prompt section | `14000` |

The maximum revision cycles can also be adjusted in the app sidebar.

## Push changes to GitHub

From the project directory, review the changes, stage the project files, commit,
and push the current `main` branch:

```bash
git status --short --branch
git diff
git add README.md api/main.py api/schemas.py paper.py requirements.txt schemas.py tools.py ui/api_client.py ui/streamlit_app.py
git diff --cached
git commit -m "Add arXiv search and automated paper evaluation"
git push origin main
```

Review `git diff --cached` before committing. The local `.env` is ignored by Git;
keep API keys and other secrets out of commits.

## Project Files

- `app.py` - backward-compatible Streamlit launcher.
- `ui/streamlit_app.py` - Streamlit interface and workflow controls.
- `api/main.py` - FastAPI routes and run management.
- `api/schemas.py` - validated HTTP request and response models.
- `schemas.py` - Pydantic schemas for structured LLM output.
- `paper.py` - LangGraph research, writing, verification, and export workflow.
- `tools.py` - Semantic Scholar and arXiv search, plus Napkin diagram tools.
- `requirements.txt` - Python dependencies.
- `.streamlit/config.toml` - Streamlit theme and server configuration.

## MCP services

Two asynchronous MCP servers expose the existing providers: `mcp_servers.literature` offers Semantic Scholar and arXiv search, while `mcp_servers.writing` offers Napkin diagrams and GoHumanize. The LangGraph tools call MCP first and fall back to the existing provider clients if local MCP startup fails. Local MCP uses stdio. Remote services use Streamable HTTP and bearer authentication. Set `PAPERFORGE_MCP_ENABLED=false` to use direct provider clients locally.

## Deploy with Docker Compose

Create or edit `.env` in the project root, set `DOMAIN` to a DNS name pointing at the server, and add the model/provider API keys and SMTP delivery credentials. Generate long random hexadecimal values for `PAPERFORGE_JWT_SECRET`, `POSTGRES_PASSWORD`, and `MCP_SHARED_TOKEN` (for example, `openssl rand -hex 32`). Production sign-up sends a one-time email code to prove the user controls the `@vit.edu` mailbox. `requirements.txt` pins direct dependencies and Docker installs the platform-aware exact dependency snapshot in `requirements.lock`. Refresh the lock deliberately when changing dependencies.

Run the production safety checks before building an image:

```bash
python -m unittest discover -s tests -v
docker compose config --quiet
```

Then build and start the services:

```bash
docker compose up --build -d
```

The Caddy service serves the Streamlit interface on ports 80/443, obtains HTTPS certificates automatically, and applies baseline security headers. The API and Streamlit ports remain bound to localhost; PostgreSQL and MCP services are not published. Open inbound TCP 80/443 on the server and point the domain's DNS A/AAAA records at it. Keep one API replica and one Uvicorn worker because the API's run-state cache and rate-limit buckets are process-local. Authentication routes have per-client request limits; Uvicorn trusts forwarded client addresses only from the Docker bridge range and localhost.

PostgreSQL stores accounts, durable queued jobs, uploaded evidence, manuscript text, run records, and LangGraph checkpoints. Workers claim queued jobs atomically from PostgreSQL, so pending jobs survive an API restart and are picked up automatically. Each run writes exports into its own directory to prevent concurrent projects from overwriting one another. A run that was already executing at shutdown is marked interrupted; its owner can resume or stop it. Graceful shutdown waits for queued work up to `PAPERFORGE_SHUTDOWN_TIMEOUT_SECONDS`; Docker allows up to 30 minutes before force-stopping the API.

Create an application-consistent backup with `sh scripts/backup.sh`. It pauses the API and UI, then writes a PostgreSQL dump and an archive of the upload/output volumes under `backups/`. Restore during maintenance with `sh scripts/restore.sh <database.dump> <files.tar.gz>`. Keep backup copies off the VPS and periodically verify restores on a separate instance. Configure an external uptime monitor for `https://<your-domain>/api/v1/health` and forward container logs to your hosting provider or log service. Docker keeps bounded local logs. Set `SENTRY_DSN` to enable exception reporting; request bodies, cookies, and authorization headers are scrubbed before events are sent.

## Publish the image to Docker Hub

Docker Hub stores the image; it does not run the application. Install and start Docker Desktop, then sign in to Docker Hub from a terminal and build and push the project image:

```bash
docker login --username YOUR_DOCKERHUB_USERNAME
docker build --tag YOUR_DOCKERHUB_USERNAME/paperforge:1.0.0 .
docker push YOUR_DOCKERHUB_USERNAME/paperforge:1.0.0
```

Replace the username and version tag with your Docker Hub account and release version. The Docker build excludes `.env`, local uploads, generated outputs, and SQLite checkpoints. Keep `.env` on the machine running Docker Compose; never put credentials in the image. The image can then be pulled with `docker pull YOUR_DOCKERHUB_USERNAME/paperforge:1.0.0`. To run the complete production stack, configure the Compose services on a Docker host with the domain, secrets, persistent volumes, and network ports described above.
