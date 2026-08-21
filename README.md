# deepsearch

Ask a question. Watch an agent search the web, read pages, and write an
answer — step by step, live — then read the answer with the sources it
consulted.

Built on the S17Code agent runtime: deepsearch itself does no searching and
calls no model. It turns a question into an agent run, streams that run's
progress to the browser, and reconstructs the sources afterwards.

## Why the live panel matters

A real research question takes about 30 seconds. Measured on a live run:

| | |
|---|---|
| `run_id` returned to the browser | **12 ms** |
| sources found and shown | **19.5 s** |
| answer finished | **31.4 s** |

The sources appear **~12 seconds before the answer exists**. That is the
point of the design: asking blocks for half a minute, so the run is started
in the background and its `run_id` handed back immediately, letting the page
subscribe to progress instead of staring at a spinner.

## Running it

Four processes, in this order. All are required.

```bash
# 1. Ollama — S17Code embeds every run's prompt into memory with no fallback,
#    so a missing Ollama fails every run before it starts.
ollama serve
ollama pull nomic-embed-text

# 2. GLC gateway (provides the model)
cd ../glc_v5-main && uv run uvicorn glc.main:app --port 8111

# 3. S17Code agent runtime
cd ../S17Code-main && uv run uvicorn s17code.main:app --port 8113

# 4. deepsearch
cd ../deepsearch
export S17_CONTROL_TOKEN=$(grep '^S17_CONTROL_TOKEN=' ../S17Code-main/.env | cut -d= -f2)
export S17_BASE_URL=http://127.0.0.1:8113
uv run uvicorn deepsearch.app:app --port 8000
```

Then open <http://127.0.0.1:8000>. `GET /health` reports each dependency
separately, because "it doesn't work" isn't actionable and each of these
fails in its own way.

### Configuration

| variable | default | notes |
|---|---|---|
| `S17_BASE_URL` | `http://127.0.0.1:8113` | where S17Code is listening |
| `S17_CONTROL_TOKEN` | — | **required**; S17Code's control plane fails closed without it |
| `DEEPSEARCH_DB` | `./data/conversations.sqlite` | conversation history |
| `DEEPSEARCH_BUDGET_USD` | unset (off) | see below before turning this on |

## Three things worth knowing

**Sources are what the run consulted, not per-claim citations.** The runtime's
answer step mixes every source into one prompt and returns prose; there is no
mapping from a sentence back to the page that supports it, and the prompt
merely *asks* the model to cite. So the UI says "Sources consulted" and does
not imply more than the architecture can back.

Recovering them at all takes a little work: the answer step computes the
source list it fed the model, uses it, and then returns only
`evidence_count` — a bare number that nothing in the runtime reads. So
deepsearch reads the URLs back out of the run graph's node results instead
(`s17.extract_sources`).

**Budget is off by default, deliberately.** Attaching a `budget` switches the
run onto S17Code's tiered model ladder, and `config/tiers.yaml` puts the
planner on a `frontier` rung it defines as provider `github`. A stock GLC
serves `gemini_1, nvidia, groq, openrouter, ollama` — no `github` — so a
budgeted run dies on its first planner call with `unknown provider 'github'`,
before any research happens. Verified both ways against the live stack. Turn
`DEEPSEARCH_BUDGET_USD` on only once your gateway serves every provider
`tiers.yaml` names; `0.5` is a sane value if so (the shipped default of
`0.05` is too tight — one frontier answer call can approach it alone).

**Prompts are capped at 8,000 characters, not the 40,000 the API accepts.**
The planner copies the goal into capability arguments with much smaller
limits (`web_search.query` 2,000, `researcher.query` 4,000); overflowing
those raises a validation error the planner burns model calls retrying. So
conversation history is budgeted against that lower ceiling, and when a long
thread hits it, the *oldest* context is dropped rather than the newest.

## How a turn works

```
browser ──> deepsearch (:8000) ──> S17Code (:8113) ──> GLC (:8111) ──> model
              │       ▲                    │                Ollama (embeddings)
              │       └── SSE proxy ── GET /v1/runs/{run_id}/events
              └── SQLite: threads, turns, sources
```

1. A question is recorded as a `running` turn with a client-supplied
   `run_id`, returned immediately.
2. The agent run starts in the background.
3. The browser subscribes to `/live/{run_id}`, which proxies S17Code's own
   event stream. Proxied rather than read directly because S17Code mounts no
   CORS middleware — and proxying gives somewhere to strip page bodies out of
   each frame (a single fetched page is 12,000 characters, and the browser
   only needs the URLs).
4. On completion the answer and sources are written to the turn; on any
   failure the turn is marked `failed` with the reason. A turn is never left
   `running`, and a failure is never shown as an empty answer — "this broke"
   and "this found nothing" have to be tellable apart.

Progress steps are labelled from the *shape* of each result, not from node
names: the planner invents node names per run and picks a different graph for
different questions, so any label keyed on names would eventually lie.

## Tests

```bash
uv run pytest -q     # no network; the agent is mocked
uv run ruff check .
```

The streaming proxy is verified end-to-end against a live run rather than in
unit tests — rebuilding an SSE byte stream is only meaningfully tested
against a real upstream.
