# Insurance Implementation AI Agent

An educational portfolio project that simulates an enterprise AI assistant for **insurance software implementation teams**. It reads business documents, answers questions with citations, analyzes new requirements with a LangGraph agent, flags conflicts for a human, drafts a configuration proposal and test cases, and waits for human approval before anything is finalized.

> **Disclaimer:** This is an educational project inspired by real-world implementation workflows. It uses fictional companies and synthetic data. It does not implement or replace any insurance company's proprietary platform and never modifies a production system.

---

## Problem statement

Insurance implementation engineers spend a lot of time reading long Business Requirement Documents (BRDs) and policy specifications, checking new requirements against them, spotting contradictions (for example one document says the no-claim bonus is 15% and another says 10%), configuring rules, and writing test cases. The work is repetitive, slow, and easy to get wrong.

This project automates the document-heavy parts while keeping a human in control of every business decision.

## Features

**Implemented in this version**

- Upload PDF, DOCX and TXT documents to a project (type and size validation, duplicate detection by SHA-256 hash, failed-upload retry)
- Full RAG pipeline: extract, clean, chunk, embed (OpenAI), store (ChromaDB), search, answer
- Source metadata kept through chunking (document, page, section, chunk index, source reference)
- RAG chat with inline citations, "not enough information" behavior, and conversation history trimming
- Summary-style questions ("summarize the documents") handled by sending the whole project context
- **LangGraph agent (`InsuranceRequirementAgent`)** with 9 nodes and conditional routing:
  classify, retrieve, analyze, detect conflicts, validate, generate configuration, generate test cases, human approval, finalize
- Structured LLM outputs validated with Pydantic models
- Conflict detection that never silently resolves a material conflict; it flags it for the reviewer
- **Human-in-the-loop approval** using LangGraph `interrupt()` with a persistent SQLite checkpoint (approve, reject, request changes; request changes loops back to regenerate the proposal)
- Safe, project-scoped agent tools that return `{ok, data, error}` and never crash the agent
- Background execution with live progress (current graph node shown in the UI, polled every 2.5 seconds)
- Single-page web dashboard served by FastAPI
- Prompt-injection hardening: retrieved text is treated as untrusted data

**Not implemented yet** (see [Limitations](#limitations) and [Future enhancements](#future-enhancements))

JWT authentication and roles, PostgreSQL and Alembic, React frontend, LLM-driven tool calling, automated test suite, Docker, evaluation module, LangSmith tracing.

## Architecture

```
┌──────────────────────────┐        ┌──────────────────────────────────────────────┐
│ Browser (frontend/       │  HTTP  │ FastAPI backend (backend/app)                │
│ index.html, plain JS)    │◄──────►│                                              │
└──────────────────────────┘        │  main.py  routes + background tasks          │
                                    │     │                                        │
                                    │     ├── rag.py    extract/chunk/embed/search │
                                    │     └── agent.py  LangGraph workflow         │
                                    │            │                                 │
                                    │            ├── tools.py (project-scoped)     │
                                    │            └── llm.py   (only OpenAI caller) │
                                    └───────┬───────────────┬───────────────┬──────┘
                                            │               │               │
                                      SQLite app.db   ChromaDB vectors  SQLite checkpoints.db
                                   (projects, docs,   (data/chroma)     (paused workflow state)
                                    requirements)
```

Design choices:

- **Modular monolith.** One FastAPI app, small single-purpose modules.
- **`llm.py` is the only file that talks to OpenAI**, so another provider can replace it later.
- **Endpoints are plain `def`**, so blocking LLM calls run in FastAPI's thread pool instead of blocking the event loop.
- **Long agent runs are background tasks.** The API returns immediately and the UI polls for status instead of holding a request open.
- **`DATABASE_URL`** selects the database. SQLite is the default; PostgreSQL is a one-variable change later.

## Technology stack

| Area | Technology | Why |
|---|---|---|
| Language | Python 3.11 or 3.12 | Best ecosystem for AI tooling |
| API | FastAPI, Uvicorn, Pydantic | Fast to build, automatic validation and Swagger docs |
| LLM | OpenAI API (`gpt-4o-mini` by default) | Structured outputs, low cost; model is configurable |
| Embeddings | OpenAI `text-embedding-3-small` | Good quality, cheap |
| Vector DB | ChromaDB (persistent, cosine distance) | Zero-setup local vector store with metadata filtering |
| Agent framework | LangGraph (StateGraph, conditional edges, interrupt, SQLite checkpointer) | Branching, loops, and pause/resume with saved state |
| Relational DB | SQLAlchemy 2.0 on SQLite | No setup now; PostgreSQL later via `DATABASE_URL` |
| Documents | PyMuPDF (PDF), python-docx (DOCX), plain text | Reliable extraction with page and section info |
| Frontend | Single HTML page, vanilla JavaScript | No build step; React planned |

## Workflow Diagram

```mermaid
flowchart TD
    A["Submit Requirement"] --> B["Classify"]
    B --> C["Retrieve Documents<br/>search_policy_documents + get_existing_rules"]
    C --> D["Analyze"]
    D --> E["Detect Conflicts"]
    E --> F["Validate"]

    F -- "Rule, condition or effect missing" --> X["NEEDS_CLARIFICATION<br/>Workflow Ends"]
    F -- "Valid" --> G["Generate Configuration"]

    G --> H["Generate Test Cases"]
    H --> I{{"Human Approval<br/>INTERRUPT: State Saved to Checkpoint"}}

    I -- "Request Changes" --> G
    I -- "Approve" --> J["Finalize"]
    I -- "Reject" --> J

    J --> K["APPROVED or REJECTED"]
```

If the reviewer requests changes more than `MAX_REVISIONS` times (default 3), the workflow finalizes as `REJECTED` instead of looping forever.

### What each node does

| Node | Purpose |
|---|---|
| classify | Puts the requirement into a category (Eligibility, Premium calculation, Discounts, Renewal, Cancellation, Claims, Customer information, Payment rules, Other) and names the product type |
| retrieve | Calls the `search_policy_documents` and `get_existing_rules` tools for the current project |
| analyze | Extracts the business rule, conditions, expected behavior, inputs, outputs, dependencies, constraints and missing information |
| detect_conflicts | Compares the requirement with the documents and the documents with each other; reports conflicts and ambiguities with sources |
| validate | Plain code check: can a proposal be drafted at all (rule, condition and effect present)? Open questions are not blocking; the reviewer sees them |
| generate_config | Produces a structured proposal with the source and every assumption listed |
| generate_tests | Produces positive, negative, boundary and edge test cases; undefined behavior is marked `UNDEFINED - needs business decision` instead of invented |
| human_approval | Pauses the workflow with `interrupt()` and waits for the reviewer |
| finalize | Records APPROVED or REJECTED; the result is stored so later runs can use approved rules |

## Project structure

```
insurance-ai-agent/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py        settings loaded from .env
│   │   ├── db.py            SQLAlchemy tables: projects, documents, requirements
│   │   ├── schemas.py       Pydantic models (LLM outputs and API requests)
│   │   ├── llm.py           OpenAI wrapper: chat, structured output, embeddings
│   │   ├── rag.py           extract, chunk, embed, store, search, answer
│   │   ├── tools.py         agent tools (project-scoped, never raise)
│   │   ├── agent.py         LangGraph workflow, run and resume
│   │   └── main.py          FastAPI routes
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   └── index.html           dashboard served by FastAPI at /
├── sample_data/
│   └── documents/
│       ├── motor_brd.txt
│       └── policy_specification.txt
├── data/                    created automatically (app.db, checkpoints.db, chroma/)
├── .gitignore
└── README.md
```

## Installation

**Prerequisites:** Python 3.11 or 3.12 and an OpenAI API key with billing credit.

```bash
# 1. Go to the backend folder
cd insurance-ai-agent/backend

# 2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate            # Windows (PowerShell)
# source venv/bin/activate       # macOS / Linux

# 3. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Create your environment file
copy .env.example .env           # Windows   (macOS / Linux: cp .env.example .env)
```

### Environment setup and API key

1. Create an account at <https://platform.openai.com>, add a payment method, and add prepaid credit. (A ChatGPT subscription does not include API access.)
2. Create a key under **API keys** and copy it immediately; it is shown only once.
3. Open `backend/.env` and set `OPENAI_API_KEY=` to your key (no quotes, no spaces).
4. Never commit `.env` to GitHub.

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | (none) | Your OpenAI key, required |
| `OPENAI_MODEL` | `gpt-4o-mini` | Chat model used for all LLM calls |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Characters shared between neighboring chunks |
| `TOP_K` | `6` | Chunks retrieved per question |
| `MAX_DISTANCE` | `0.85` | Cosine distance cut-off; lower means stricter matching |
| `MAX_UPLOAD_MB` | `10` | Upload size limit |
| `MAX_REVISIONS` | `3` | Maximum "request changes" loops |
| `DATABASE_URL` | SQLite file in `data/` | Switch to PostgreSQL later |

> If you change the embedding model or chunk settings, delete the old documents and upload them again so the stored vectors match.

### Run

```bash
python -m uvicorn app.main:app --port 8000 --reload --reload-dir app
```

- App: <http://localhost:8000>
- Health check: <http://localhost:8000/api/health> (should show `"openai_key_configured": true`)
- Swagger docs: <http://localhost:8000/docs>

To stop the server press `Ctrl+C`. Your data stays in the `data/` folder.

## Demo walkthrough

1. Create a project called **Motor Insurance Implementation**.
2. On **Documents**, upload both files from `sample_data/documents/`. Wait for **PROCESSED**.
3. On **Ask documents**, ask: *What is the no-claim bonus rule?* The answer cites both files and points out the 15% vs 10% disagreement.
4. On **Requirements & agent**, submit: *Implement a 20% discount for customers who have not made any claims during the previous policy year.* Watch the current node change until the status is **WAITING_APPROVAL**.
5. Inspect the retrieved sources, conflicts, configuration proposal and test cases.
6. Click **Request changes** with a comment such as *Use the 15% from the BRD*. The agent regenerates the proposal and test cases and waits again.
7. Click **Approve**. The status becomes **APPROVED** and the proposal is stored as an existing rule for later requirements.

The sample documents contain deliberate conflicts: no-claim bonus 15% vs 10% vs the new 20%, eligible age 18-75 vs 21-70, vehicle age 10 vs 12 years, cancellation fee 10% vs none, and an undefined phrase ("recent claims").

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Server status and whether the key is configured |
| POST | `/api/projects` | Create a project |
| GET | `/api/projects` | List projects |
| GET | `/api/projects/{id}/status` | Document and requirement counts by status |
| POST | `/api/projects/{id}/documents/upload` | Upload and ingest a document (multipart) |
| GET | `/api/projects/{id}/documents` | List documents with status and chunk counts |
| DELETE | `/api/documents/{id}` | Delete a document and its vectors |
| POST | `/api/projects/{id}/chat` | Ask a question (`question`, optional `history`) |
| POST | `/api/projects/{id}/requirements` | Create a requirement |
| GET | `/api/projects/{id}/requirements` | List requirements |
| GET | `/api/requirements/{id}` | Requirement with status, current node and full result |
| POST | `/api/requirements/{id}/analyze` | Start the agent (background task) |
| POST | `/api/requirements/{id}/review` | Resume the paused workflow: `approve`, `reject` or `request_changes` |

Requirement statuses: `QUEUED`, `RUNNING`, `WAITING_APPROVAL`, `APPROVED`, `REJECTED`, `NEEDS_CLARIFICATION`, `FAILED`. Document statuses: `UPLOADED`, `PROCESSING`, `PROCESSED`, `FAILED`.

### Example usage (PowerShell)

```powershell
# Ask a question
$body = @{ question = "What is the no-claim bonus rule?"; history = @() } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/projects/1/chat -ContentType "application/json" -Body $body

# Submit and analyze a requirement
$req = Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/projects/1/requirements `
  -ContentType "application/json" -Body (@{ text = "Implement a 20% discount for customers with no claims in the previous policy year." } | ConvertTo-Json)
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/api/requirements/$($req.id)/analyze"

# Poll progress
Invoke-RestMethod http://localhost:8000/api/requirements/$($req.id)

# Approve
Invoke-RestMethod -Method Post -Uri "http://localhost:8000/api/requirements/$($req.id)/review" `
  -ContentType "application/json" -Body (@{ decision = "approve"; comment = "" } | ConvertTo-Json)
```

## Screenshots

Add your own screenshots to `docs/screenshots/` and link them here:

```markdown
![Documents page](docs/screenshots/documents.png)
![RAG chat with citations](docs/screenshots/chat.png)
![Agent waiting for approval](docs/screenshots/approval.png)
![Generated test cases](docs/screenshots/test-cases.png)
```

## Testing

Automated tests are not part of this version. Verify the application manually with this checklist:

- [ ] `/api/health` shows `openai_key_configured: true`
- [ ] Both sample documents reach **PROCESSED**; uploading the same file again returns a duplicate message
- [ ] An unsupported file type (for example `.png`) is rejected
- [ ] Chat cites both files for the no-claim bonus question and flags the disagreement
- [ ] A question outside the documents returns "the uploaded documents do not provide enough information"
- [ ] The agent reaches **WAITING_APPROVAL** and shows conflicts, proposal and test cases
- [ ] **Request changes** returns to WAITING_APPROVAL with an updated proposal
- [ ] **Reject** requires a comment and ends as REJECTED
- [ ] **Approve** ends as APPROVED
- [ ] Restart the server while a requirement is WAITING_APPROVAL, then approve it

A pytest suite with a mocked LLM is the next testing step.

## Security notes

Implemented: server-side-only API key, upload type and size checks, duplicate detection, all retrieval filtered by `project_id`, tools that expose only specific functions (no raw database access), retrieved text wrapped as untrusted data with instructions never to follow it, and a human approval step before any proposal is finalized.

**This version has no user authentication.** Run it locally only and do not expose it to the internet.

## Limitations

- No authentication, roles or project-level authorization; anyone who can reach the server can approve
- Reviewer decisions are stored on the requirement, but there is no separate audit log or approval history table
- Agent tools are called by the graph nodes in a fixed order; the LLM does not choose tools yet
- SQLite is used instead of PostgreSQL; there are no database migrations
- Retrieval uses vector search only; summary questions use the first 40 chunks of a project
- Conflict detection quality depends on the LLM and on retrieval; it can miss conflicts, so a human review is required
- The LLM can still make mistakes; the "never invent rules" behavior is enforced by prompts and human review, not guaranteed
- Plain HTML dashboard with polling instead of a React app
- No automated tests, evaluation metrics, Docker setup, token tracking or LangSmith tracing
- Synthetic sample data only

## Future enhancements

1. JWT login with roles (admin, implementation engineer, reviewer) and reviewer-only approval
2. Project-level authorization and audit logs
3. LLM-driven tool calling, then MCP-compatible tool exposure
4. PostgreSQL, Alembic migrations, PostgreSQL-backed checkpoints
5. React and TypeScript frontend
6. Pytest suite with a mocked LLM; workflow resume and failure tests
7. Evaluation module: retrieval precision and recall, answer faithfulness, conflict detection accuracy
8. Docker and Docker Compose
9. Retries with recoverable vs permanent error handling
10. Structured logging, token and cost tracking, optional LangSmith tracing

## Troubleshooting

| Problem | Fix |
|---|---|
| `Attribute "app" not found` or `No module named uvicorn` | Files were not saved (0 bytes) or the venv is not active. Save all files, activate the venv, install requirements |
| 401 Incorrect API key | The key in `backend/.env` is wrong or a stale server is running. Stop the server fully and start it again |
| 429 You have no credits | Add prepaid credit in the OpenAI billing page |
| Upload shows FAILED | The error text is shown next to the file; the most common causes are the key, credit, or a scanned PDF without text |
| Page shows old behavior after editing code | Restart the server (or run it with `--reload`) and hard-refresh with Ctrl+F5 |

## License

Educational use. Add the license of your choice before publishing.
