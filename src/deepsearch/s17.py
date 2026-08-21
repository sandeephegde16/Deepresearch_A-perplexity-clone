"""The S17Code client: how a question becomes an agent run, and how that
run's sources are recovered afterwards.

Three things in here exist because of specific, verified facts about the
runtime, and each would silently misbehave if written the obvious way:

**Sources are not returned, so they are reconstructed.** The runtime's
terminal ``answer_with_evidence`` worker computes the list of external
source URLs it fed the model, uses it to build the prompt, and then returns
only ``{answer, provider, model, evidence_count}`` -- a bare count, which
nothing in the runtime reads. So the URLs have to be read back out of the
graph's own node results instead (``extract_sources`` below). They are
present in the run response itself, so this costs no extra request.

**These are sources consulted, not per-claim citations.** The answer worker
mixes every node's evidence into one prompt and returns prose; there is no
mapping from a sentence to the URL that supports it, and the system prompt
merely *asks* the model to cite. Calling these "citations" would claim
something the architecture cannot back, so the UI says "Sources".

**The prompt is capped well below what the API accepts.** ``RunBody.prompt``
allows 40,000 characters, but the planner copies the goal into capability
arguments with much smaller limits (``web_search.query`` 2,000,
``researcher.query`` 4,000). Overflowing those raises a validation error
that the planner retries against, burning model calls. So conversation
history is budgeted against ``PROMPT_MAX_CHARS`` here, not against the
API's own ceiling.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

from deepsearch.store import Source, Turn

# Well below RunBody's own 40,000 -- see the module docstring.
PROMPT_MAX_CHARS = 8_000
# The most recent turns are the ones a follow-up actually depends on, so they
# keep more of their answer than older ones do.
_RECENT_TURNS_VERBATIM = 2
_RECENT_ANSWER_CHARS = 1_200
_OLDER_ANSWER_CHARS = 400

# Budget is OFF by default, and that is a deliberate, tested choice rather
# than an oversight.
#
# Sending a `budget` switches the run onto S17Code's tiered model ladder.
# `config/tiers.yaml` puts the planner on the `frontier` rung, which it
# defines as provider `github` / `openai/gpt-4.1` -- and a stock GLC gateway
# serves `gemini_1, nvidia, groq, openrouter, ollama`. So a budgeted run
# dies on its very first planner call with
# `unknown provider 'github'`, before any research happens. Verified
# against the live stack: the identical question succeeds unbudgeted and
# fails instantly when a budget is attached.
#
# Set DEEPSEARCH_BUDGET_USD to opt in once your gateway actually serves
# every provider tiers.yaml names. If you do, 0.5 is a sane figure: the
# shipped default of 0.05 is too tight, since one frontier answer call
# carrying up to 28,000 chars of evidence can approach that alone.
DEFAULT_BUDGET_USD: float | None = None

TENANT_ID = "deepsearch"
AGENT_ID = "research-ui"
DEFAULT_USER_ID = "local"

_RUN_TIMEOUT_SECONDS = 600.0

_RESEARCH_INSTRUCTION = (
    "Research this using web search, read the most relevant pages, and answer it directly. "
    "Cite the source URLs you relied on."
)
_HISTORY_HEADER = (
    "--- Earlier in this conversation (background only; answer the question at the top) ---"
)


class S17NotConfiguredError(RuntimeError):
    """No control token, so no run can be started.

    S17Code's own auth fails closed (an unauthenticated call gets 401/503).
    Failing here instead gives a clearer message about which side is
    misconfigured, and avoids a pointless round trip.
    """


def _truncate(text: str, limit: int) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1].rstrip() + "…"


def build_prompt(question: str, prior_turns: list[Turn] | None = None, *,
                 max_chars: int = PROMPT_MAX_CHARS) -> str:
    """Compose the goal for one turn.

    The live question goes **first**, before any history, for two reasons:
    it is what the run must actually answer, and anything that gets dropped
    downstream is dropped from the end. History follows, most-recent turns
    carrying more of their answer than older ones, and turns are added
    newest-first until the character budget runs out -- so when a
    conversation outgrows the budget it loses its *oldest* context, not its
    most relevant.
    """
    question = (question or "").strip()
    head = f"{question}\n\n{_RESEARCH_INSTRUCTION}"
    if not prior_turns:
        return head

    answered = [t for t in prior_turns if t.answer]
    if not answered:
        return head

    # Newest first, so the budget is spent on the most relevant context.
    blocks: list[str] = []
    used = len(head) + len(_HISTORY_HEADER) + 4
    for index, turn in enumerate(reversed(answered)):
        answer_limit = _RECENT_ANSWER_CHARS if index < _RECENT_TURNS_VERBATIM else _OLDER_ANSWER_CHARS
        block = (
            f"Q: {_truncate(turn.question, 500)}\n"
            f"A: {_truncate(turn.answer or '', answer_limit)}"
        )
        if used + len(block) + 2 > max_chars:
            break
        blocks.append(block)
        used += len(block) + 2

    if not blocks:
        return head
    blocks.reverse()  # back to chronological order, which reads correctly
    return f"{head}\n\n{_HISTORY_HEADER}\n" + "\n\n".join(blocks)


def _is_web_url(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(("http://", "https://"))


def sources_from_result(result: dict[str, Any]) -> list[Source]:
    """Pull every external source out of one node's result.

    Covers all three shapes the runtime's own source-collecting logic looks
    at: ``hits`` (``web_search``, ``researcher``, ``memory_recall`` -- these
    carry title and snippet), a top-level ``url`` (``fetch_url``, which
    reports the *final* URL after redirects), and ``pages`` (the bodies
    ``researcher`` fetched -- URL only; their text is deliberately never
    read here, since a single page can be 12,000 characters and none of it
    belongs in the database or the browser).

    A ``researcher`` node reports the same URL in both ``hits`` and
    ``pages``, so richer entries win: a later URL-only mention never
    overwrites a title/snippet already collected for that URL.
    """
    collected: dict[str, Source] = {}

    def offer(url: Any, title: Any = None, snippet: Any = None) -> None:
        if not _is_web_url(url):
            return
        existing = collected.get(url)
        new_title = title if isinstance(title, str) and title.strip() else None
        new_snippet = snippet if isinstance(snippet, str) and snippet.strip() else None
        if existing is None:
            collected[url] = Source(url=url, title=new_title, snippet=new_snippet)
            return
        collected[url] = Source(
            url=url,
            title=existing.title or new_title,
            snippet=existing.snippet or new_snippet,
        )

    hits = result.get("hits")
    if isinstance(hits, list):
        for hit in hits:
            if isinstance(hit, dict):
                offer(hit.get("url"), hit.get("title"), hit.get("snippet"))

    offer(result.get("url"))

    pages = result.get("pages")
    if isinstance(pages, list):
        for page in pages:
            # A page entry is either {"url", "text"} or {"error"} -- an
            # unreadable page simply contributes nothing.
            if isinstance(page, dict):
                offer(page.get("url"))

    return list(collected.values())


def extract_sources(graph_nodes: dict[str, Any] | None) -> list[Source]:
    """Every source the run consulted, across all succeeded nodes.

    Only succeeded nodes count: a failed ``fetch_url`` should not be
    presented as something the answer drew on. Node iteration is sorted for
    a stable order across identical runs.
    """
    if not isinstance(graph_nodes, dict):
        return []

    collected: dict[str, Source] = {}
    for _node_id, node in sorted(graph_nodes.items()):
        if not isinstance(node, dict) or node.get("state") != "succeeded":
            continue
        result = node.get("result")
        if not isinstance(result, dict):
            continue
        for source in sources_from_result(result):
            existing = collected.get(source.url)
            if existing is None:
                collected[source.url] = source
            else:
                collected[source.url] = Source(
                    url=source.url,
                    title=existing.title or source.title,
                    snippet=existing.snippet or source.snippet,
                )
    return list(collected.values())


# ----------------------------------------------------------------- live frames

_HEAVY_KEYS = ("text", "pages")

# What a step was doing, in the person's terms. Derived from the *shape* of
# the node's result rather than from its name, because node names are
# invented by the planner per run ("research_rag", "final_answer", ...) and
# the graph it chooses varies from question to question -- so any mapping
# keyed on names would mislabel steps the moment the planner phrased one
# differently.
STEP_SEARCHING = "searching"
STEP_READING = "reading"
STEP_ANSWERING = "answering"
STEP_RECALLING = "recalling"
STEP_OTHER = "other"


def classify_result(value: dict[str, Any]) -> str:
    if not isinstance(value, dict):
        return STEP_OTHER
    if isinstance(value.get("answer"), str):
        return STEP_ANSWERING
    if isinstance(value.get("hits"), list):
        # memory_recall also returns `hits`, but its hits carry `kind`/`id`
        # rather than a web `url`, which is what tells the two apart.
        hits = value["hits"]
        if hits and all(isinstance(h, dict) and not _is_web_url(h.get("url")) for h in hits):
            return STEP_RECALLING
        return STEP_SEARCHING
    if _is_web_url(value.get("url")) and "status" in value:
        return STEP_READING
    return STEP_OTHER


def slim_result(value: dict[str, Any]) -> dict[str, Any]:
    """One node's result, with page bodies removed and its meaning added.

    A ``researcher`` result holds every page it fetched -- up to 12,000
    characters each -- and none of that belongs in a browser. Everything
    else is kept deliberately, including ``metered_calls`` and
    ``budget_decisions``: those are how many model calls a step made, on
    which model, at what cost, and they are exactly the sort of thing the
    run inspector exists to show.
    """
    if not isinstance(value, dict):
        return {}

    slim = {k: v for k, v in value.items() if k not in _HEAVY_KEYS}
    # A researcher's `text` is its own synthesis -- much smaller than the
    # page bodies and worth keeping a preview of rather than dropping.
    if isinstance(value.get("text"), str) and value["text"].strip():
        slim["text_preview"] = _truncate(value["text"], 400)
    if isinstance(value.get("pages"), list):
        slim["page_count"] = len(value["pages"])

    slim["sources"] = [
        {"url": s.url, "title": s.title, "snippet": _truncate(s.snippet or "", 200) or None}
        for s in sources_from_result(value)
    ]
    slim["step_kind"] = classify_result(value)
    return slim


def slim_agui_event(payload: dict[str, Any]) -> dict[str, Any]:
    """Rewrite one live progress frame for the browser.

    Frames without a result payload -- ``RUN_STARTED``, ``RUN_FINISHED``, and
    the ``STATE_DELTA`` frames that carry the planner's own stated reason for
    re-planning -- pass through untouched, because the inspector wants those
    verbatim.
    """
    delta = payload.get("delta")
    if not isinstance(delta, dict):
        return payload
    value = delta.get("value")
    if not isinstance(value, dict):
        return payload
    return {**payload, "delta": {**delta, "value": slim_result(value)}}


def slim_journal(journal: dict[str, Any]) -> dict[str, Any]:
    """A finished run's journal, slimmed the same way the live frames are.

    This is what lets the inspector work on a turn reopened from history:
    the live event stream is gone by then, but the run's own journal still
    holds every node, every state, and every event -- including the
    planner's reasons.
    """
    nodes_in = journal.get("nodes")
    nodes: dict[str, Any] = {}
    if isinstance(nodes_in, dict):
        for node_id, node in nodes_in.items():
            if not isinstance(node, dict):
                continue
            result = node.get("result")
            nodes[node_id] = {
                "id": node_id,
                "skill": node.get("skill"),
                "state": node.get("state"),
                "result": slim_result(result) if isinstance(result, dict) else None,
            }

    events_in = journal.get("events")
    events: list[dict[str, Any]] = []
    if isinstance(events_in, list):
        for event in events_in:
            if not isinstance(event, dict):
                continue
            payload = event.get("payload")
            slim_payload: dict[str, Any] = {}
            if isinstance(payload, dict):
                # The planner's reason for each re-plan is the single most
                # revealing field in the whole journal: it is the agent
                # saying, in its own words, why it added the next step.
                for key in ("reason", "skill", "agent", "error", "trigger"):
                    if key in payload:
                        slim_payload[key] = payload[key]
            events.append({
                "sequence": event.get("sequence"),
                "kind": event.get("kind"),
                "node_id": event.get("node_id"),
                "payload": slim_payload,
            })

    return {
        "run_id": journal.get("run_id"),
        "finished": bool(journal.get("finished")),
        "nodes": nodes,
        "events": events,
    }


def slim_sse_frame(frame: str) -> str:
    """Rewrite one complete SSE frame, leaving anything that is not a JSON
    ``data:`` payload (comments, keepalives, ``id:`` lines) untouched."""
    out_lines: list[str] = []
    for line in frame.split("\n"):
        if not line.startswith("data:"):
            out_lines.append(line)
            continue
        raw = line[len("data:"):].strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            out_lines.append(line)
            continue
        if not isinstance(payload, dict):
            out_lines.append(line)
            continue
        out_lines.append("data: " + json.dumps(slim_agui_event(payload)))
    return "\n".join(out_lines)


# ------------------------------------------------------------------- the run

@dataclass(frozen=True, slots=True)
class RunOutcome:
    status: str
    answer: str
    sources: list[Source]
    provider: str | None = None
    model: str | None = None


async def start_run(client: httpx.AsyncClient, *, base_url: str, control_token: str | None,
                    run_id: str, prompt: str, thread_id: str,
                    user_id: str = DEFAULT_USER_ID,
                    budget: float | None = DEFAULT_BUDGET_USD) -> RunOutcome:
    """Start one agent run and wait for it to finish.

    S17Code's ``POST /v1/agent/runs`` blocks until the run terminates, which
    is why the caller runs this as a background task and the browser watches
    progress over the event stream instead.

    ``project_id`` is scoped to the thread on purpose. The runtime persists
    every run's prompt and answer to memory automatically, and memory
    scoping is containment-based, so a later turn in the same thread can
    recall earlier ones while nothing leaks between threads. That is a
    backstop, not the main mechanism -- whether the planner elects to recall
    is up to the model, so the real context lives in the prompt.
    """
    if not control_token:
        raise S17NotConfiguredError(
            "S17_CONTROL_TOKEN is not set, so no agent run can be started. "
            "Export it from S17Code's .env before starting deepsearch."
        )

    payload: dict[str, Any] = {
        "run_id": run_id,
        "prompt": prompt,
        "tenant_id": TENANT_ID,
        "project_id": f"thread-{thread_id}",
        "user_id": user_id,
        "agent_id": AGENT_ID,
    }
    # Omitted entirely rather than sent as null: `budget` is validated
    # `gt=0`, so an explicit None would be rejected, and its presence is
    # what activates tiered routing (see DEFAULT_BUDGET_USD).
    if budget is not None:
        payload["budget"] = budget
        payload["principal"] = f"{TENANT_ID}/{thread_id}"

    response = await client.post(
        f"{base_url.rstrip('/')}/v1/agent/runs",
        json=payload,
        headers={"Authorization": f"Bearer {control_token}"},
        timeout=_RUN_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    body = response.json()

    return RunOutcome(
        status=str(body.get("status") or "unknown"),
        answer=str(body.get("answer") or ""),
        sources=extract_sources((body.get("graph") or {}).get("nodes")),
        provider=body.get("provider"),
        model=body.get("model"),
    )
