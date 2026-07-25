"""Section 3.1 — the FastAPI surface.

Three endpoint groups: a synchronous query endpoint, a WebSocket endpoint for
streamed interaction, and the governance endpoints that expose the audit record
and the transparency disclosure for a served request.
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from .config import OperaRagConfig
from .pipeline import OperaRag

app = FastAPI(title="OPERA-RAG reference implementation", version="1.0")
_engine: Optional[OperaRag] = None


def init_engine(cfg: OperaRagConfig) -> OperaRag:
    global _engine
    _engine = OperaRag(cfg)
    return _engine


def _engine_or_503() -> OperaRag:
    if _engine is None:
        raise HTTPException(status_code=503, detail="engine not initialised")
    return _engine


class QueryRequest(BaseModel):
    query: str
    user_id: str = "anonymous"


@app.post("/query")
def query(req: QueryRequest):
    eng = _engine_or_503()
    result = eng.answer(req.query, user_id=req.user_id)
    return {
        "answer": result["answer"],
        "transparency": result["transparency"],
        "audit_event_id": result["audit_event"].event_id if result["audit_event"] else None,
    }


@app.websocket("/ws")
async def ws(websocket: WebSocket):
    await websocket.accept()
    eng = _engine_or_503()
    try:
        while True:
            msg = await websocket.receive_json()
            result = eng.answer(msg.get("query", ""), user_id=msg.get("user_id", "anonymous"))
            await websocket.send_json(
                {
                    "type": "answer",
                    "answer": result["answer"],
                    "transparency": result["transparency"],
                }
            )
    except WebSocketDisconnect:
        return


@app.get("/governance/audit/{event_id}")
def get_audit_event(event_id: str):
    """Return the stored audit record for one request."""
    import json

    eng = _engine_or_503()
    if eng.audit is None:
        raise HTTPException(status_code=404, detail="auditing disabled")
    with eng.audit.path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("event_id") == event_id:
                return d
    raise HTTPException(status_code=404, detail="event not found")


@app.get("/governance/verify")
def verify_chain():
    """Recompute the audit log's hash chain and report any violation."""
    eng = _engine_or_503()
    if eng.audit is None:
        raise HTTPException(status_code=404, detail="auditing disabled")
    return eng.audit.verify_chain()
