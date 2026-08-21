"""The deepsearch web app.

Asking a question does two things at once: it records a RUNNING turn and
returns its ``run_id`` immediately, and it starts the agent run in the
background. That split is the whole point -- S17Code's run endpoint blocks
until the run terminates (30+ seconds for a real research question), so if
this endpoint waited for it, the browser would have nothing to show until
the answer was already finished. Instead the browser gets a ``run_id`` in
milliseconds and subscribes to progress while the work happens.

The progress stream is proxied rather than read directly by the browser.
S17Code mounts no CORS middleware, so a cross-origin ``EventSource`` would
be blocked from reading the response even though the endpoint itself needs
no auth. Proxying server-to-server sidesteps that with no changes to
S17Code, and gives us somewhere to strip page bodies out of each frame on
the way past.
"""
from __future__ import annotations

import asyncio
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from deepsearch import s17
from deepsearch.store import Source, Store

S17_BASE_URL = os.environ.get("S17_BASE_URL", "http://127.0.0.1:8113")
S17_CONTROL_TOKEN = os.environ.get("S17_CONTROL_TOKEN")
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = os.environ.get("DEEPSEARCH_DB", str(_PROJECT_ROOT / "data" / "conversations.sqlite"))

# Opt-in only -- see s17.DEFAULT_BUDGET_USD for why attaching a budget
# breaks runs against a stock GLC gateway.
_raw_budget = os.environ.get("DEEPSEARCH_BUDGET_USD", "").strip()
BUDGET_USD: float | None = float(_raw_budget) if _raw_budget else s17.DEFAULT_BUDGET_USD

_STATIC_DIR = _PROJECT_ROOT / "web" / "static"

# How long to keep retrying the upstream event stream while the background
# task is still registering the run. The POST that registers it is fired
# concurrently, so a browser that subscribes the instant it gets a run_id
# genuinely can arrive first.
_STREAM_RETRY_ATTEMPTS = 60
_STREAM_RETRY_DELAY_SECONDS = 0.25

store = Store(DB_PATH)
# Tasks are parked here only to keep a strong reference; without one, the
# event loop may garbage-collect an in-flight task mid-run.
_running: set[asyncio.Task] = set()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    yield
    for task in list(_running):
        task.cancel()


app = FastAPI(title="deepsearch", lifespan=lifespan)


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=4_000)


def _new_run_id() -> str:
    # S17Code validates run_id against ^[a-zA-Z0-9_-]+$ (max 128).
    return f"ds-{uuid.uuid4().hex}"


def _turn_json(turn) -> dict:
    return {
        "id": turn.id, "seq": turn.seq, "question": turn.question, "answer": turn.answer,
        "run_id": turn.run_id, "status": turn.status, "error": turn.error,
        "created_at": turn.created_at,
        "sources": [{"url": s.url, "title": s.title, "snippet": s.snippet} for s in turn.sources],
    }


async def _run_turn(turn_id: str, thread_id: str, run_id: str, prompt: str) -> None:
    """Drive one agent run to completion and record whatever happened.

    Every failure path ends in ``fail_turn`` rather than an exception
    escaping into the void: a turn left RUNNING forever, or shown as a blank
    answer, would be indistinguishable from a question the agent genuinely
    could not answer.
    """
    try:
        async with httpx.AsyncClient() as client:
            outcome = await s17.start_run(
                client, base_url=S17_BASE_URL, control_token=S17_CONTROL_TOKEN,
                run_id=run_id, prompt=prompt, thread_id=thread_id, budget=BUDGET_USD,
            )
        if outcome.status == "completed" and outcome.answer.strip():
            store.complete_turn(turn_id, answer=outcome.answer,
                                sources=[Source(url=s.url, title=s.title, snippet=s.snippet)
                                         for s in outcome.sources])
        else:
            store.fail_turn(
                turn_id,
                f"the run ended with status {outcome.status!r} and no answer"
                if outcome.status != "completed" else "the run completed but returned an empty answer",
            )
    except s17.S17NotConfiguredError as error:
        store.fail_turn(turn_id, str(error))
    except httpx.HTTPStatusError as error:
        store.fail_turn(turn_id, f"S17Code refused the run: HTTP {error.response.status_code}")
    except httpx.HTTPError as error:
        store.fail_turn(turn_id, f"could not reach S17Code at {S17_BASE_URL}: {type(error).__name__}")
    except Exception as error:  # noqa: BLE001 -- background task of last resort;
        # anything unhandled here would otherwise vanish silently and leave
        # the turn RUNNING forever, which is the one outcome a person cannot
        # act on. Recorded on the turn so it surfaces in the UI.
        store.fail_turn(turn_id, f"unexpected {type(error).__name__}: {error}")


def _start(turn_id: str, thread_id: str, run_id: str, prompt: str) -> None:
    task = asyncio.create_task(_run_turn(turn_id, thread_id, run_id, prompt))
    _running.add(task)
    task.add_done_callback(_running.discard)


def _ask(thread_id: str, question: str) -> dict:
    prior = store.get_turns(thread_id)
    prompt = s17.build_prompt(question, prior)
    run_id = _new_run_id()
    turn_id, seq = store.add_turn(thread_id, question, run_id)
    _start(turn_id, thread_id, run_id, prompt)
    return {"thread_id": thread_id, "turn_id": turn_id, "seq": seq, "run_id": run_id}


# ------------------------------------------------------------------- threads

@app.post("/threads")
async def create_thread(body: AskBody):
    """Start a new conversation with its first question."""
    thread_id = store.create_thread(body.question)
    return _ask(thread_id, body.question)


@app.post("/threads/{thread_id}/turns")
async def add_turn(thread_id: str, body: AskBody):
    """Ask a follow-up. Earlier turns in this thread become context for it."""
    if store.get_thread(thread_id) is None:
        raise HTTPException(404, "no such thread")
    return _ask(thread_id, body.question)


@app.get("/threads")
async def list_threads():
    return {"threads": [
        {"id": t.id, "title": t.title, "created_at": t.created_at,
         "updated_at": t.updated_at, "turn_count": t.turn_count}
        for t in store.list_threads()
    ]}


@app.get("/threads/{thread_id}")
async def get_thread(thread_id: str):
    thread = store.get_thread(thread_id)
    if thread is None:
        raise HTTPException(404, "no such thread")
    return {
        "id": thread.id, "title": thread.title,
        "created_at": thread.created_at, "updated_at": thread.updated_at,
        "turns": [_turn_json(t) for t in store.get_turns(thread_id)],
    }


# --------------------------------------------------------------- live progress

@app.get("/live/{run_id}")
async def live(run_id: str, after: int = 0):
    url = f"{S17_BASE_URL.rstrip('/')}/v1/runs/{run_id}/events"

    async def proxy():
        async with httpx.AsyncClient(timeout=None) as client:
            for _ in range(_STREAM_RETRY_ATTEMPTS):
                try:
                    async with client.stream("GET", url, params={"after": after}) as upstream:
                        if upstream.status_code == 404:
                            # The run is not registered yet; the POST that
                            # registers it is still in flight.
                            await asyncio.sleep(_STREAM_RETRY_DELAY_SECONDS)
                            continue
                        upstream.raise_for_status()
                        frame: list[str] = []
                        async for line in upstream.aiter_lines():
                            if line:
                                frame.append(line)
                                continue
                            if frame:
                                yield (s17.slim_sse_frame("\n".join(frame)) + "\n\n").encode()
                                frame = []
                        if frame:
                            yield (s17.slim_sse_frame("\n".join(frame)) + "\n\n").encode()
                        return
                except httpx.HTTPError:
                    await asyncio.sleep(_STREAM_RETRY_DELAY_SECONDS)
            yield b'data: {"type": "STREAM_UNAVAILABLE"}\n\n'

    return StreamingResponse(proxy(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/runs/{run_id}")
async def run_journal(run_id: str):
    """A finished run's full journal, for the inspector.

    The live event stream only exists while a run is in flight, so a turn
    reopened from history has nothing left to replay. Its journal, though,
    is durable -- every node, every state, and every planner decision --
    which is what makes a past run inspectable at all.
    """
    url = f"{S17_BASE_URL.rstrip('/')}/v1/agent/runs/{run_id}"
    try:
        async with httpx.AsyncClient(timeout=20.0) as client:
            response = await client.get(url)
    except httpx.HTTPError as error:
        raise HTTPException(502, f"could not reach S17Code: {type(error).__name__}") from error
    if response.status_code == 404:
        raise HTTPException(404, "S17Code has no record of that run")
    if response.status_code >= 400:
        raise HTTPException(502, f"S17Code returned HTTP {response.status_code}")
    return s17.slim_journal(response.json())


@app.get("/health")
async def health():
    """Enough to tell whether the pieces this app depends on are actually up
    -- reported per dependency, because "it doesn't work" is not actionable
    and each of these fails in its own way."""
    checks: dict[str, str] = {"control_token": "set" if S17_CONTROL_TOKEN else "MISSING"}
    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            response = await client.get(f"{S17_BASE_URL.rstrip('/')}/v1/catalog")
            checks["s17code"] = "up" if response.status_code < 500 else f"http {response.status_code}"
        except httpx.HTTPError:
            checks["s17code"] = f"unreachable at {S17_BASE_URL}"
        try:
            await client.get("http://localhost:11434/api/tags")
            checks["ollama"] = "up"
        except httpx.HTTPError:
            # S17Code embeds every run's prompt into memory with no fallback,
            # so a missing Ollama fails every run -- worth naming explicitly.
            checks["ollama"] = "unreachable (every agent run will fail)"
    return {"ok": all(v in {"up", "set"} for v in checks.values()), "checks": checks}


@app.get("/", include_in_schema=False)
async def index():
    """Serve the page with caching switched off.

    Declared before the static mount so it wins the route match. The
    explicit no-store matters because this app and an earlier, unrelated one
    both ran on localhost:8000 during development, and ``StaticFiles`` sends
    an ETag but no ``Cache-Control`` -- so a browser happily kept showing the
    *other* app's cached page against this server. A single-user local tool
    gains nothing from caching its own shell, and loses a genuinely
    confusing hour to it.
    """
    return FileResponse(
        _STATIC_DIR / "index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate", "Pragma": "no-cache"},
    )


if _STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="static")
