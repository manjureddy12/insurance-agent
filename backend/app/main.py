"""FastAPI app. Endpoints are plain `def` so blocking LLM calls run in a thread pool."""
import json
import logging

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session

from . import agent, config, rag, tools
from .db import Document, Project, Requirement, get_db, init_db, utcnow
from .schemas import ChatIn, ProjectIn, RequirementIn, ReviewIn

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
if not config.OPENAI_API_KEY:
    logging.warning("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")

init_db()
app = FastAPI(title="Insurance Implementation AI Agent")


def _project(db: Session, project_id: int) -> Project:
    p = db.get(Project, project_id)
    if not p:
        raise HTTPException(404, "Project not found")
    return p


def _req_dict(r: Requirement) -> dict:
    return {"id": r.id, "project_id": r.project_id, "text": r.text, "status": r.status,
            "current_node": r.current_node, "review_comment": r.review_comment, "error": r.error,
            "result": json.loads(r.result_json) if r.result_json else None,
            "created_at": r.created_at.isoformat(), "updated_at": r.updated_at.isoformat()}


@app.get("/api/health")
def health():
    return {"status": "ok", "openai_key_configured": bool(config.OPENAI_API_KEY), "model": config.OPENAI_MODEL}


# ---------- projects ----------
@app.post("/api/projects")
def create_project(body: ProjectIn, db: Session = Depends(get_db)):
    if not body.name.strip():
        raise HTTPException(422, "Project name is required")
    p = Project(name=body.name.strip(), description=body.description)
    db.add(p)
    db.commit()
    return {"id": p.id, "name": p.name, "description": p.description}


@app.get("/api/projects")
def list_projects(db: Session = Depends(get_db)):
    return [{"id": p.id, "name": p.name, "description": p.description} for p in db.query(Project).order_by(Project.id)]


@app.get("/api/projects/{project_id}/status")
def project_status(project_id: int, db: Session = Depends(get_db)):
    _project(db, project_id)
    return tools.get_implementation_status(project_id)["data"]


# ---------- documents ----------
@app.post("/api/projects/{project_id}/documents/upload")
def upload_document(project_id: int, file: UploadFile = File(...), db: Session = Depends(get_db)):
    _project(db, project_id)
    name = file.filename or "unnamed"
    if "." not in name or "." + name.rsplit(".", 1)[-1].lower() not in rag.SUPPORTED:
        raise HTTPException(415, "Unsupported file type. Use PDF, DOCX or TXT.")
    data = file.file.read(config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if not data:
        raise HTTPException(422, "The file is empty.")
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File is larger than {config.MAX_UPLOAD_MB} MB.")
    try:
        doc = rag.ingest_document(db, project_id, name, data)
    except FileExistsError as e:
        raise HTTPException(409, str(e))
    return {"id": doc.id, "filename": doc.filename, "status": doc.status, "chunk_count": doc.chunk_count, "error": doc.error}


@app.get("/api/projects/{project_id}/documents")
def list_documents(project_id: int, db: Session = Depends(get_db)):
    _project(db, project_id)
    docs = db.query(Document).filter_by(project_id=project_id).order_by(Document.id)
    return [{"id": d.id, "filename": d.filename, "status": d.status, "chunk_count": d.chunk_count, "error": d.error} for d in docs]


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    doc = db.get(Document, document_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    rag.delete_document_vectors(doc.id)
    db.delete(doc)
    db.commit()
    return {"deleted": document_id}


# ---------- chat ----------
@app.post("/api/projects/{project_id}/chat")
def chat(project_id: int, body: ChatIn, db: Session = Depends(get_db)):
    _project(db, project_id)
    if not body.question.strip():
        raise HTTPException(422, "Question is required")
    try:
        return rag.answer_question(project_id, body.question, [t.model_dump() for t in body.history])
    except Exception as e:  # noqa: BLE001
        logging.exception("chat failed")
        raise HTTPException(502, f"AI request failed: {e}")


# ---------- requirements + agent ----------
@app.post("/api/projects/{project_id}/requirements")
def create_requirement(project_id: int, body: RequirementIn, db: Session = Depends(get_db)):
    _project(db, project_id)
    if len(body.text.strip()) < 10:
        raise HTTPException(422, "Requirement text is too short")
    r = Requirement(project_id=project_id, text=body.text.strip())
    db.add(r)
    db.commit()
    return _req_dict(r)


@app.get("/api/projects/{project_id}/requirements")
def list_requirements(project_id: int, db: Session = Depends(get_db)):
    _project(db, project_id)
    rows = db.query(Requirement).filter_by(project_id=project_id).order_by(Requirement.id.desc())
    return [{"id": r.id, "text": r.text, "status": r.status, "current_node": r.current_node} for r in rows]


@app.get("/api/requirements/{req_id}")
def get_requirement(req_id: int, db: Session = Depends(get_db)):
    r = db.get(Requirement, req_id)
    if not r:
        raise HTTPException(404, "Requirement not found")
    return _req_dict(r)


@app.post("/api/requirements/{req_id}/analyze")
def analyze_requirement(req_id: int, bg: BackgroundTasks, db: Session = Depends(get_db)):
    r = db.get(Requirement, req_id)
    if not r:
        raise HTTPException(404, "Requirement not found")
    if r.status not in ("QUEUED", "FAILED", "NEEDS_CLARIFICATION"):
        raise HTTPException(409, f"Cannot analyze a requirement in status {r.status}")
    r.status, r.run_count, r.error, r.result_json = "RUNNING", r.run_count + 1, "", ""
    r.updated_at = utcnow()
    db.commit()
    bg.add_task(agent.run_agent, r.id)  # poll GET /api/requirements/{id} for progress
    return _req_dict(r)


@app.post("/api/requirements/{req_id}/review")
def review_requirement(req_id: int, body: ReviewIn, bg: BackgroundTasks, db: Session = Depends(get_db)):
    r = db.get(Requirement, req_id)
    if not r:
        raise HTTPException(404, "Requirement not found")
    if r.status != "WAITING_APPROVAL":
        raise HTTPException(409, f"Requirement is not waiting for approval (status {r.status})")
    if body.decision != "approve" and not body.comment.strip():
        raise HTTPException(422, "A comment is required when rejecting or requesting changes")
    r.status, r.review_comment, r.updated_at = "RUNNING", body.comment, utcnow()  # blocks duplicate reviews
    db.commit()
    bg.add_task(agent.resume_agent, r.id, body.decision, body.comment)
    return _req_dict(r)


# Frontend (must be mounted last)
app.mount("/", StaticFiles(directory=config.ROOT_DIR / "frontend", html=True), name="frontend")