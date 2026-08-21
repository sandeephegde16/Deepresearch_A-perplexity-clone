"""Prompt composition and source reconstruction.

The node-result fixtures here are not invented: they mirror the shapes
observed from a real run against the live runtime (a ``researcher`` node
carrying ``hits`` + ``pages``, and an ``answer_with_evidence`` node carrying
only ``answer``/``evidence_count`` and no sources at all).
"""
from __future__ import annotations

import json

from deepsearch.s17 import (
    PROMPT_MAX_CHARS,
    STEP_ANSWERING,
    STEP_OTHER,
    STEP_READING,
    STEP_RECALLING,
    STEP_SEARCHING,
    build_prompt,
    classify_result,
    extract_sources,
    slim_agui_event,
    slim_journal,
    slim_result,
    slim_sse_frame,
    sources_from_result,
)
from deepsearch.store import Turn


def _turn(seq: int, question: str, answer: str | None) -> Turn:
    return Turn(id=f"t{seq}", thread_id="th1", seq=seq, question=question, answer=answer,
                run_id=f"r{seq}", status="completed", error=None, created_at="2026-01-01T00:00:00+00:00")


# ------------------------------------------------------------- build_prompt

def test_question_comes_first_so_clipping_cannot_lose_it():
    prompt = build_prompt("What is RAG?")
    assert prompt.startswith("What is RAG?")


def test_no_history_yields_just_question_and_instruction():
    prompt = build_prompt("What is RAG?")
    assert "Earlier in this conversation" not in prompt
    assert "web search" in prompt


def test_history_is_included_and_reads_chronologically():
    prior = [_turn(1, "What is RAG?", "RAG combines retrieval with generation."),
             _turn(2, "Who invented it?", "Lewis et al. at Meta AI, 2020.")]
    prompt = build_prompt("What are its limits?", prior)

    assert prompt.startswith("What are its limits?")
    assert "Earlier in this conversation" in prompt
    # chronological: turn 1 before turn 2
    assert prompt.index("What is RAG?") < prompt.index("Who invented it?")


def test_unanswered_turns_are_not_offered_as_context():
    """A turn still running, or one that failed, has no answer to give -- it
    must not appear as an empty 'A:' block."""
    prior = [_turn(1, "still going", None)]
    prompt = build_prompt("follow-up", prior)
    assert "Earlier in this conversation" not in prompt


def test_prompt_stays_within_the_cap_and_drops_oldest_first():
    """The cap is what protects downstream capability-argument limits, so it
    has to actually hold -- and when it bites, the *oldest* context is what
    goes, never the newest."""
    prior = [_turn(i, f"question number {i} " + "q" * 400, f"answer number {i} " + "a" * 2_000)
             for i in range(1, 31)]
    prompt = build_prompt("what about performance?", prior)

    assert len(prompt) <= PROMPT_MAX_CHARS
    assert prompt.startswith("what about performance?")
    assert "question number 30" in prompt   # newest kept
    assert "question number 1 " not in prompt  # oldest dropped


def test_a_single_huge_history_turn_cannot_push_past_the_cap():
    prior = [_turn(1, "q" * 5_000, "a" * 50_000)]
    prompt = build_prompt("short question", prior)
    assert len(prompt) <= PROMPT_MAX_CHARS


# ---------------------------------------------------------- sources_from_result

def test_web_search_hits_give_url_title_and_snippet():
    result = {"query": "rag", "hits": [
        {"title": "RAG - Wikipedia", "url": "https://en.wikipedia.org/wiki/RAG", "snippet": "a technique"},
    ]}
    sources = sources_from_result(result)
    assert len(sources) == 1
    assert sources[0].url == "https://en.wikipedia.org/wiki/RAG"
    assert sources[0].title == "RAG - Wikipedia"
    assert sources[0].snippet == "a technique"


def test_fetch_url_result_contributes_its_final_url():
    result = {"url": "https://aws.amazon.com/what-is/rag/", "status": 200, "text": "x" * 5_000}
    sources = sources_from_result(result)
    assert [s.url for s in sources] == ["https://aws.amazon.com/what-is/rag/"]


def test_researcher_pages_contribute_urls_but_never_their_text():
    """A page body is 12,000 chars; none of it belongs in the database."""
    result = {
        "hits": [{"title": "IBM on RAG", "url": "https://ibm.com/rag", "snippet": "overview"}],
        "pages": [{"url": "https://ibm.com/rag", "text": "y" * 12_000},
                  {"url": "https://other.example/rag", "text": "z" * 12_000}],
    }
    sources = sources_from_result(result)
    by_url = {s.url: s for s in sources}

    assert set(by_url) == {"https://ibm.com/rag", "https://other.example/rag"}
    # the richer hit record wins for the url they share
    assert by_url["https://ibm.com/rag"].title == "IBM on RAG"
    # and no page text leaked into any field
    for source in sources:
        assert "y" * 100 not in (source.snippet or "")
        assert "z" * 100 not in (source.snippet or "")


def test_a_page_that_failed_to_fetch_contributes_nothing():
    result = {"pages": [{"error": "timeout"}, {"url": "https://ok.example", "text": "hi"}]}
    assert [s.url for s in sources_from_result(result)] == ["https://ok.example"]


def test_non_http_values_are_ignored():
    result = {"url": "file:///etc/passwd",
              "hits": [{"url": "graph://run/node", "title": "internal"},
                       {"url": "https://real.example", "title": "real"}]}
    assert [s.url for s in sources_from_result(result)] == ["https://real.example"]


def test_degraded_search_with_errors_and_no_hits_yields_nothing():
    """The live search backend can return errors with an empty hit list --
    that must be an empty source list, not a crash."""
    result = {"query": "rag", "hits": [], "errors": ["backend unavailable"], "backend": None}
    assert sources_from_result(result) == []


# -------------------------------------------------------------- extract_sources

def test_extract_sources_skips_nodes_that_did_not_succeed():
    nodes = {
        "ok": {"skill": "web_search", "state": "succeeded",
               "result": {"hits": [{"url": "https://kept.example", "title": "kept"}]}},
        "bad": {"skill": "fetch_url", "state": "failed",
                "result": {"url": "https://dropped.example"}},
    }
    assert [s.url for s in extract_sources(nodes)] == ["https://kept.example"]


def test_extract_sources_merges_across_nodes_keeping_the_richest_record():
    nodes = {
        "a_search": {"skill": "web_search", "state": "succeeded",
                     "result": {"hits": [{"url": "https://x.example", "title": "X", "snippet": "s"}]}},
        "b_fetch": {"skill": "fetch_url", "state": "succeeded",
                    "result": {"url": "https://x.example", "status": 200, "text": "body"}},
    }
    sources = extract_sources(nodes)
    assert len(sources) == 1
    assert sources[0].title == "X" and sources[0].snippet == "s"


def test_the_answer_node_alone_yields_no_sources():
    """Verified against the real runtime: the terminal node returns only an
    answer and a bare evidence count -- which is exactly why sources have to
    be reconstructed from the other nodes."""
    nodes = {"final_answer": {"skill": "answer_with_evidence", "state": "succeeded",
                              "result": {"answer": "...", "evidence_count": 4,
                                         "provider": "gemini_1", "model": "x"}}}
    assert extract_sources(nodes) == []


def test_extract_sources_tolerates_missing_or_malformed_graph():
    assert extract_sources(None) == []
    assert extract_sources({}) == []
    assert extract_sources({"n": {"state": "succeeded", "result": None}}) == []
    assert extract_sources({"n": "not a dict"}) == []


# ------------------------------------------------------------------ live frames

def test_slim_agui_event_drops_page_bodies_and_attaches_sources():
    payload = {"type": "STEP_FINISHED", "seq": 7, "stepName": "research",
               "delta": {"op": "add", "path": "/results/research", "value": {
                   "hits": [{"url": "https://a.example", "title": "A", "snippet": "s"}],
                   "pages": [{"url": "https://a.example", "text": "p" * 12_000}],
                   "text": "synthesis " * 200,
               }}}
    slim = slim_agui_event(payload)
    value = slim["delta"]["value"]

    assert "pages" not in value and "text" not in value
    assert value["page_count"] == 1
    assert len(value["text_preview"]) < 500
    assert [s["url"] for s in value["sources"]] == ["https://a.example"]
    assert len(json.dumps(slim)) < 2_000  # was >12,000 before slimming


def test_step_kind_is_derived_from_result_shape_not_node_name():
    """Node names are planner-invented per run, so classification keys on
    what the result actually contains."""
    assert classify_result({"hits": [{"url": "https://a.example"}]}) == STEP_SEARCHING
    assert classify_result({"url": "https://a.example", "status": 200}) == STEP_READING
    assert classify_result({"answer": "text", "evidence_count": 2}) == STEP_ANSWERING
    assert classify_result({"hits": [{"id": "m1", "kind": "fact", "text": "x"}]}) == STEP_RECALLING
    assert classify_result({"whatever": 1}) == STEP_OTHER
    assert classify_result({}) == STEP_OTHER


def test_a_researcher_result_classifies_as_searching_not_recalling():
    """researcher returns web hits *and* pages; memory_recall returns hits
    with no urls. Only the urls distinguish them."""
    result = {"hits": [{"url": "https://a.example", "title": "A"}],
              "pages": [{"url": "https://a.example", "text": "x" * 100}]}
    assert classify_result(result) == STEP_SEARCHING


def test_slimmed_frames_carry_a_step_kind():
    payload = {"type": "STEP_FINISHED", "delta": {"op": "add", "path": "/results/n", "value": {
        "hits": [{"url": "https://a.example", "title": "A"}]}}}
    assert slim_agui_event(payload)["delta"]["value"]["step_kind"] == STEP_SEARCHING


def test_cost_telemetry_survives_slimming_because_the_inspector_shows_it():
    """metered_calls/budget_decisions are what make model calls and their
    cost visible -- dropping them would gut the inspector."""
    slim = slim_result({"hits": [], "metered_calls": [{"model": "gemini", "tokens": 812}],
                        "budget_decisions": [{"tier": "standard"}]})
    assert slim["metered_calls"] == [{"model": "gemini", "tokens": 812}]
    assert slim["budget_decisions"] == [{"tier": "standard"}]


def test_planner_reason_frames_pass_through_untouched():
    """A STATE_DELTA carries the planner's stated reason and no result; the
    inspector needs it verbatim."""
    payload = {"type": "STATE_DELTA", "seq": 2,
               "delta": {"op": "graph_patched", "reason": "model proposed the next useful frontier",
                         "trigger": 1}}
    assert slim_agui_event(payload) == payload


# ---------------------------------------------------------------- slim_journal

def test_slim_journal_keeps_nodes_states_and_planner_reasons():
    journal = {
        "run_id": "ds-1", "finished": True,
        "nodes": {
            "research": {"skill": "researcher", "state": "succeeded",
                         "result": {"hits": [{"url": "https://a.example", "title": "A"}],
                                    "pages": [{"url": "https://a.example", "text": "p" * 12_000}]}},
            "final": {"skill": "answer_with_evidence", "state": "succeeded",
                      "result": {"answer": "text", "evidence_count": 2}},
        },
        "events": [
            {"sequence": 1, "kind": "run_started", "node_id": None, "payload": {}},
            {"sequence": 2, "kind": "graph_patched", "node_id": None,
             "payload": {"reason": "model proposed the next useful frontier", "trigger": 1}},
            {"sequence": 3, "kind": "task_succeeded", "node_id": "research",
             "payload": {"skill": "researcher", "hits": ["lots", "of", "noise"]}},
        ],
    }
    slim = slim_journal(journal)

    assert slim["run_id"] == "ds-1" and slim["finished"] is True
    assert slim["nodes"]["research"]["skill"] == "researcher"
    assert slim["nodes"]["research"]["state"] == "succeeded"
    assert slim["nodes"]["research"]["result"]["step_kind"] == STEP_SEARCHING
    # page bodies gone, sources kept
    assert "pages" not in slim["nodes"]["research"]["result"]
    assert slim["nodes"]["research"]["result"]["page_count"] == 1
    # the planner's own words survive
    assert slim["events"][1]["payload"]["reason"] == "model proposed the next useful frontier"
    # unrecognised bulk in an event payload is dropped
    assert "hits" not in slim["events"][2]["payload"]
    assert slim["events"][2]["payload"]["skill"] == "researcher"


def test_slim_journal_tolerates_a_malformed_journal():
    assert slim_journal({})["nodes"] == {}
    assert slim_journal({"nodes": "nope", "events": "nope"})["events"] == []
    assert slim_journal({"nodes": {"a": "not a dict"}})["nodes"] == {}


def test_slim_journal_handles_a_node_with_no_result_yet():
    slim = slim_journal({"nodes": {"pending": {"skill": "web_search", "state": "pending"}}})
    assert slim["nodes"]["pending"]["result"] is None
    assert slim["nodes"]["pending"]["state"] == "pending"


def test_slim_sse_frame_leaves_keepalives_and_ids_alone():
    assert slim_sse_frame(": keepalive") == ": keepalive"
    frame = 'id: 3\ndata: {"type": "RUN_STARTED", "seq": 1}'
    out = slim_sse_frame(frame)
    assert out.startswith("id: 3\n")
    assert json.loads(out.split("data: ", 1)[1])["type"] == "RUN_STARTED"


def test_slim_sse_frame_passes_through_non_json_data_untouched():
    assert slim_sse_frame("data: not json at all") == "data: not json at all"
