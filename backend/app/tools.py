"""Agent tools: small, project-scoped functions that never raise; they return {ok, data, error}.
The LLM never gets raw database access, only these functions."""
import functools
import json
import logging
from collections import Counter

from . import rag
from .db import Document, Requirement, SessionLocal

log = logging.getLogger("tools")


def _safe(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return {"ok": True, "data": fn(*args, **kwargs), "error": None}
        except Exception as e:  # noqa: BLE001
            log.exception("Tool %s failed", fn.__name__)
            return {"ok": False, "data": None, "error": str(e)}
    return wrapper


@_safe
def search_policy_documents(project_id: int, query: str) -> list[dict]:
    """Search uploaded documents of one project."""
    return rag.search(project_id, query)


@_safe
def get_existing_rules(project_id: int) -> list[dict]:
    """Previously APPROVED configuration proposals of this project."""
    with SessionLocal() as db:
        reqs = db.query(Requirement).filter_by(project_id=project_id, status="APPROVED").all()
        rules = []
        for r in reqs:
            cfg = json.loads(r.result_json or "{}").get("configuration_proposal")
            if cfg:
                rules.append({"requirement_id": r.id, "config": cfg})
        return rules


@_safe
def get_requirement_details(requirement_id: int) -> dict:
    with SessionLocal() as db:
        r = db.get(Requirement, requirement_id)
        if not r:
            raise ValueError("Requirement not found")
        return {"id": r.id, "project_id": r.project_id, "text": r.text, "status": r.status}


@_safe
def get_implementation_status(project_id: int) -> dict:
    with SessionLocal() as db:
        docs = Counter(d.status for d in db.query(Document).filter_by(project_id=project_id))
        reqs = Counter(r.status for r in db.query(Requirement).filter_by(project_id=project_id))
        return {"documents": dict(docs), "requirements": dict(reqs)}