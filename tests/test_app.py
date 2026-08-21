"""Endpoint behaviour and background-run bookkeeping.

Deliberately split in two. The endpoint tests assert the *immediate*
contract -- a turn exists and a run_id comes back straight away, which is
what makes live progress possible -- with the background task stubbed out.
The ``_run_turn`` tests then drive that background logic directly, so
neither set depends on task-completion timing.

The streaming proxy is not unit-tested here: rebuilding an SSE byte stream
is only meaningfully verified against a real upstream, which the end-to-end
check does. Frame rewriting itself is covered in test_s17.py.
"""
from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from deepsearch import app as app_module
from deepsearch import s17
from deepsearch.store import STATUS_COMPLETED, STATUS_FAILED, STATUS_RUNNING, Source, Store


@pytest.fixture
def store(tmp_path, monkeypatch):
    fresh = Store(tmp_path / "test.sqlite")
    monkeypatch.setattr(app_module, "store", fresh)
    return fresh


@pytest.fixture
def started(monkeypatch):
    """Capture what would have been sent to the agent, without sending it."""
    calls: list[dict] = []
    monkeypatch.setattr(app_module, "_start", lambda turn_id, thread_id, run_id, prompt: calls.append(
        {"turn_id": turn_id, "thread_id": thread_id, "run_id": run_id, "prompt": prompt}))
    return calls


@pytest.fixture
def client(store, started):
    return TestClient(app_module.app)


# ----------------------------------------------------------------- endpoints

def test_asking_a_question_returns_a_run_id_immediately(client, store, started):
    response = client.post("/threads", json={"question": "What is RAG?"})
    assert response.status_code == 200
    body = response.json()

    assert body["run_id"].startswith("ds-")
    assert body["seq"] == 1
    # the turn is already recorded as running, so the UI has something to
    # attach live progress to before any answer exists
    turn = store.get_turn(body["turn_id"])
    assert turn.status == STATUS_RUNNING
    assert turn.answer is None
    assert len(started) == 1


def test_run_id_satisfies_s17s_own_character_rules(client):
    import re
    run_id = client.post("/threads", json={"question": "q"}).json()["run_id"]
    assert re.fullmatch(r"[a-zA-Z0-9_-]+", run_id)
    assert len(run_id) <= 128


def test_a_new_thread_is_listed_in_history(client):
    client.post("/threads", json={"question": "What is RAG?"})
    threads = client.get("/threads").json()["threads"]
    assert len(threads) == 1
    assert threads[0]["title"] == "What is RAG?"


def test_a_follow_up_carries_earlier_turns_as_context(client, store, started):
    """The point of threads: turn 2's prompt must contain turn 1's Q and A,
    or a pronoun in the follow-up cannot resolve."""
    first = client.post("/threads", json={"question": "What is RAG?"}).json()
    store.complete_turn(first["turn_id"], answer="Retrieval-augmented generation.", sources=[])

    second = client.post(f"/threads/{first['thread_id']}/turns",
                         json={"question": "What are its limits?"})
    assert second.status_code == 200
    assert second.json()["seq"] == 2

    prompt = started[-1]["prompt"]
    assert prompt.startswith("What are its limits?")
    assert "What is RAG?" in prompt
    assert "Retrieval-augmented generation." in prompt


def test_the_first_question_carries_no_history(client, started):
    client.post("/threads", json={"question": "What is RAG?"})
    assert "Earlier in this conversation" not in started[-1]["prompt"]


def test_a_follow_up_to_an_unknown_thread_is_a_404(client):
    assert client.post("/threads/nope/turns", json={"question": "q"}).status_code == 404


def test_fetching_an_unknown_thread_is_a_404(client):
    assert client.get("/threads/nope").status_code == 404


def test_a_thread_renders_its_turns_and_sources(client, store):
    created = client.post("/threads", json={"question": "What is RAG?"}).json()
    store.complete_turn(created["turn_id"], answer="An answer.",
                        sources=[Source(url="https://a.example", title="A", snippet="s")])

    body = client.get(f"/threads/{created['thread_id']}").json()
    assert body["title"] == "What is RAG?"
    assert len(body["turns"]) == 1
    turn = body["turns"][0]
    assert turn["answer"] == "An answer."
    assert turn["status"] == STATUS_COMPLETED
    assert turn["sources"] == [{"url": "https://a.example", "title": "A", "snippet": "s"}]


def test_an_empty_question_is_rejected(client):
    assert client.post("/threads", json={"question": ""}).status_code == 422


# ------------------------------------------------------- background run logic

def _drive(store, monkeypatch, fake_start_run):
    """Run one turn's background task to completion against a fake agent."""
    monkeypatch.setattr(s17, "start_run", fake_start_run)
    thread_id = store.create_thread("q")
    turn_id, _ = store.add_turn(thread_id, "q", run_id="ds-1")
    asyncio.run(app_module._run_turn(turn_id, thread_id, "ds-1", "prompt"))
    return store.get_turn(turn_id)


def test_a_completed_run_records_its_answer_and_sources(store, monkeypatch):
    async def fake(_client, **_kwargs):
        return s17.RunOutcome(status="completed", answer="Because X.",
                              sources=[Source(url="https://a.example", title="A", snippet="s")])

    turn = _drive(store, monkeypatch, fake)
    assert turn.status == STATUS_COMPLETED
    assert turn.answer == "Because X."
    assert [s.url for s in turn.sources] == ["https://a.example"]


def test_a_failed_run_is_recorded_as_failed_not_as_an_empty_answer(store, monkeypatch):
    async def fake(_client, **_kwargs):
        return s17.RunOutcome(status="failed", answer="", sources=[])

    turn = _drive(store, monkeypatch, fake)
    assert turn.status == STATUS_FAILED
    assert "failed" in turn.error
    assert turn.answer is None


def test_a_completed_run_with_a_blank_answer_is_still_a_failure(store, monkeypatch):
    """'completed' with nothing to show is not something a person can use."""
    async def fake(_client, **_kwargs):
        return s17.RunOutcome(status="completed", answer="   ", sources=[])

    turn = _drive(store, monkeypatch, fake)
    assert turn.status == STATUS_FAILED
    assert "empty answer" in turn.error


def test_an_unreachable_s17code_is_reported_on_the_turn(store, monkeypatch):
    async def fake(_client, **_kwargs):
        raise httpx.ConnectError("nope")

    turn = _drive(store, monkeypatch, fake)
    assert turn.status == STATUS_FAILED
    assert "could not reach S17Code" in turn.error


def test_a_refused_run_reports_its_status_code(store, monkeypatch):
    async def fake(_client, **_kwargs):
        raise httpx.HTTPStatusError("bad", request=httpx.Request("POST", "http://x"),
                                    response=httpx.Response(409))

    turn = _drive(store, monkeypatch, fake)
    assert turn.status == STATUS_FAILED
    assert "409" in turn.error


def test_a_missing_control_token_is_reported_clearly(store, monkeypatch):
    async def fake(_client, **_kwargs):
        raise s17.S17NotConfiguredError("S17_CONTROL_TOKEN is not set, so no agent run can be started.")

    turn = _drive(store, monkeypatch, fake)
    assert turn.status == STATUS_FAILED
    assert "S17_CONTROL_TOKEN" in turn.error


def test_an_unexpected_error_still_lands_on_the_turn(store, monkeypatch):
    """A turn must never be left RUNNING forever -- that is the one state a
    person cannot act on."""
    async def fake(_client, **_kwargs):
        raise ValueError("something odd")

    turn = _drive(store, monkeypatch, fake)
    assert turn.status == STATUS_FAILED
    assert "ValueError" in turn.error
