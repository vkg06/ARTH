"""FastAPI app. Serves the JSON API and, in production, the built React UI."""
import logging
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import config, pipeline
from .llm import LLMError
from .retriever import Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("finbase")


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=2000)


class ChatRequest(BaseModel):
    question: str = Field(max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=20)

    @field_validator("question")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("Question must not be empty")
        return value.strip()


@asynccontextmanager
async def lifespan(app):
    app.state.retriever = Retriever()  # built once at startup, not per question
    log.info("Ready: %d chunks, %s search", len(app.state.retriever.chunks), app.state.retriever.mode)
    yield


app = FastAPI(title="FinBase Customer Support Assistant", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=config.ALLOWED_ORIGINS,
                   allow_methods=["GET", "POST"], allow_headers=["Content-Type"])

recent = defaultdict(deque)


def rate_limit(request: Request):
    """Protects the free LLM quota of a public demo."""
    forwarded = request.headers.get("x-forwarded-for", "")
    client = forwarded.split(",")[-1].strip() or (request.client.host if request.client else "?")
    now, window = time.time(), recent[client]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= config.RATE_LIMIT_PER_MINUTE:
        raise HTTPException(429, "Too many questions. Please wait a minute.")
    window.append(now)


@app.get("/api/health")
def health(request: Request):
    r = request.app.state.retriever
    return {"status": "ok", "chunks": len(r.chunks), "search": r.mode,
            "llm_configured": bool(config.GEMINI_API_KEY), "model": config.LLM_MODEL}


@app.post("/api/chat")
def chat(body: ChatRequest, request: Request):
    rate_limit(request)
    started = time.time()
    try:
        result = pipeline.ask(request.app.state.retriever, body.question,
                              [t.model_dump() for t in body.history])
    except LLMError as error:
        log.error("%s", error)
        raise HTTPException(503, "The assistant is temporarily unavailable. Please try again.") from error
    log.info("question=%r grounded=%s sources=%d ms=%d", body.question, result["grounded"],
             len(result["sources"]), (time.time() - started) * 1000)
    return result


if config.STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=config.STATIC_DIR, html=True), name="ui")
