"""FastAPI entry point (a Vercel Python function; also runs locally with uvicorn).

POST /api/analyze  streams NDJSON events, one JSON object per line:
    {"type":"step", "id", "status": active|done|failed, "detail"}
    {"type":"plan", "plan"}
    {"type":"agent", "id", "data", "sources"}
    {"type":"verification", ...}
    {"type":"report", "report"}
    {"type":"done", "usage", "errors", "seconds"}
    {"type":"error", "error"}
GET  /api/health

Security choices (vs. the original app):
  * Bring-your-own key: the browser sends its OpenAI key in the X-OpenAI-Key header on
    each request. It is never logged, stored, put in graph state or sent back. A server
    key is used only if ALLOW_SERVER_KEY=true is set, so a public URL cannot spend
    the owner's money by default.
  * Input is length-limited and control characters are stripped; the model choice
    comes from an allow-list.
  * Best-effort per-IP rate limit, a hard recursion limit on the graph, and capped
    web-search calls per agent.
  * No CORS middleware: the API is same-origin only. Errors returned to the client
    are generic, without stack traces.
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mas.graph import GRAPH, safe_error  # noqa: E402
from mas.llm import LLM  # noqa: E402

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("new_financial_mas")

MODELS = ["gpt-5-mini", "gpt-5", "gpt-4.1-mini", "gpt-4.1"]
RATE_LIMIT, RATE_WINDOW = 10, 600  # analyses per IP per 10 minutes
_hits: dict[str, deque] = defaultdict(deque)

app = FastAPI(title="New Financial MAS", docs_url=None, redoc_url=None, openapi_url=None)


class AnalyzeRequest(BaseModel):
    query: str = Field(min_length=2, max_length=400)
    model: Literal["gpt-5-mini", "gpt-5", "gpt-4.1-mini", "gpt-4.1"] = "gpt-5-mini"
    search_context_size: Literal["low", "medium", "high"] = "medium"

    @field_validator("query")
    @classmethod
    def strip_controls(cls, v: str) -> str:
        v = re.sub(r"[\x00-\x1f\x7f]", " ", v).strip()
        if len(v) < 2:
            raise ValueError("query is empty")
        return v


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def check_rate(ip: str) -> None:
    now, q = time.time(), _hits[ip]
    while q and now - q[0] > RATE_WINDOW:
        q.popleft()
    if len(q) >= RATE_LIMIT:
        raise HTTPException(429, "Too many analyses from this address. Try again in a few minutes.")
    q.append(now)


def resolve_key(header_key: str | None) -> str:
    key = (header_key or "").strip()
    if key:
        if not re.fullmatch(r"sk-[A-Za-z0-9_\-]{20,300}", key):
            raise HTTPException(400, "That does not look like an OpenAI API key.")
        return key
    if os.getenv("ALLOW_SERVER_KEY", "").lower() == "true" and os.getenv("OPENAI_API_KEY"):
        return os.environ["OPENAI_API_KEY"]
    raise HTTPException(401, "Add your OpenAI API key in Settings.")


@app.get("/api/health")
def health():
    return {"ok": True, "models": MODELS, "server_key": os.getenv("ALLOW_SERVER_KEY", "").lower() == "true"}


@app.post("/api/analyze")
def analyze(body: AnalyzeRequest, request: Request, x_openai_key: str | None = Header(default=None)):
    key = resolve_key(x_openai_key)
    check_rate(client_ip(request))
    llm = LLM(api_key=key, model=body.model, search_context_size=body.search_context_size)
    log.info("analyze model=%s len=%d", body.model, len(body.query))  # never log the key or the query text

    def events():
        t0, final = time.time(), {}
        line = lambda o: json.dumps(o, default=str) + "\n"  # noqa: E731
        try:
            stream = GRAPH.stream(
                {"query": body.query},
                config={"configurable": {"llm": llm}, "recursion_limit": 12},
                stream_mode=["custom", "updates"],
            )
            for mode, chunk in stream:
                if mode == "custom":
                    yield line(chunk)
                    continue
                for node, upd in chunk.items():
                    upd = upd or {}
                    for k in ("usage", "errors"):
                        if k in upd:
                            final.setdefault(k, {} if k == "usage" else [])
                            final[k] = {**final[k], **upd[k]} if k == "usage" else final[k] + upd[k]
                    if node == "planner":
                        yield line({"type": "plan", "plan": upd["plan"]})
                    elif "results" in upd:
                        yield line({"type": "agent", "id": node, "data": upd["results"][node], "sources": upd["sources"][node]})
                    elif node == "verifier":
                        yield line({"type": "verification", **upd["verification"]})
                    elif node == "writer":
                        yield line({"type": "report", "report": upd["report"]})
            yield line({"type": "done", "usage": final.get("usage", {}), "errors": final.get("errors", []), "seconds": round(time.time() - t0, 1)})
        except Exception as e:
            log.warning("analysis failed: %s", type(e).__name__)
            yield line({"type": "error", "error": safe_error(e)})

    return StreamingResponse(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


# Local development: serve the static UI from the same origin.
if not os.getenv("VERCEL") and (ROOT / "public").is_dir():
    from fastapi.staticfiles import StaticFiles

    app.mount("/", StaticFiles(directory=ROOT / "public", html=True), name="ui")
