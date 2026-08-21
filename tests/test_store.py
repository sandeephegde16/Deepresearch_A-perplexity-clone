from __future__ import annotations

import pytest

from deepsearch.store import (
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_RUNNING,
    Source,
    Store,
)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "conversations.sqlite")


def test_a_new_thread_is_titled_by_its_first_question(store):
    thread_id = store.create_thread("What is retrieval-augmented generation?")
    thread = store.get_thread(thread_id)
    assert thread is not None
    assert thread.title == "What is retrieval-augmented generation?"
    assert thread.turn_count == 0


def test_a_long_question_title_is_shortened_not_stored_whole(store):
    thread_id = store.create_thread("why " * 200)
    title = store.get_thread(thread_id).title
    assert len(title) <= 120
    assert title.endswith("…")


def test_whitespace_in_a_title_is_collapsed(store):
    thread_id = store.create_thread("what   is\n\n  RAG ?")
    assert store.get_thread(thread_id).title == "what is RAG ?"


def test_get_thread_returns_none_for_an_unknown_id(store):
    assert store.get_thread("nope") is None


# --------------------------------------------------------------------- turns

def test_a_turn_starts_running_with_no_answer(store):
    thread_id = store.create_thread("q1")
    turn_id, seq = store.add_turn(thread_id, "q1", run_id="run-1")

    turn = store.get_turn(turn_id)
    assert seq == 1
    assert turn.status == STATUS_RUNNING
    assert turn.answer is None
    assert turn.run_id == "run-1"


def test_turn_sequence_increments_within_a_thread(store):
    thread_id = store.create_thread("q1")
    _, first = store.add_turn(thread_id, "q1", run_id="r1")
    _, second = store.add_turn(thread_id, "q2", run_id="r2")
    _, third = store.add_turn(thread_id, "q3", run_id="r3")
    assert [first, second, third] == [1, 2, 3]


def test_sequences_are_independent_per_thread(store):
    a = store.create_thread("a")
    b = store.create_thread("b")
    store.add_turn(a, "a1", run_id="r1")
    _, b_seq = store.add_turn(b, "b1", run_id="r2")
    assert b_seq == 1


def test_completing_a_turn_stores_answer_and_sources(store):
    thread_id = store.create_thread("q1")
    turn_id, _ = store.add_turn(thread_id, "q1", run_id="r1")
    store.complete_turn(turn_id, answer="Because of X.", sources=[
        Source(url="https://a.example", title="A", snippet="sa"),
        Source(url="https://b.example", title=None, snippet=None),
    ])

    turn = store.get_turn(turn_id)
    assert turn.status == STATUS_COMPLETED
    assert turn.answer == "Because of X."
    assert [s.url for s in turn.sources] == ["https://a.example", "https://b.example"]
    assert turn.sources[0].title == "A"
    assert turn.sources[1].title is None


def test_a_failed_turn_records_why_and_is_not_left_running(store):
    """A broken run must be distinguishable from one that found nothing."""
    thread_id = store.create_thread("q1")
    turn_id, _ = store.add_turn(thread_id, "q1", run_id="r1")
    store.fail_turn(turn_id, "gateway unreachable")

    turn = store.get_turn(turn_id)
    assert turn.status == STATUS_FAILED
    assert turn.error == "gateway unreachable"
    assert turn.answer is None


def test_turns_come_back_in_conversation_order(store):
    thread_id = store.create_thread("q1")
    for index in range(1, 4):
        turn_id, _ = store.add_turn(thread_id, f"q{index}", run_id=f"r{index}")
        store.complete_turn(turn_id, answer=f"a{index}", sources=[])

    turns = store.get_turns(thread_id)
    assert [t.question for t in turns] == ["q1", "q2", "q3"]
    assert [t.seq for t in turns] == [1, 2, 3]


def test_sources_are_attributed_to_the_right_turn(store):
    thread_id = store.create_thread("q1")
    first, _ = store.add_turn(thread_id, "q1", run_id="r1")
    second, _ = store.add_turn(thread_id, "q2", run_id="r2")
    store.complete_turn(first, answer="a1", sources=[Source(url="https://one.example")])
    store.complete_turn(second, answer="a2", sources=[Source(url="https://two.example")])

    turns = {t.seq: t for t in store.get_turns(thread_id)}
    assert [s.url for s in turns[1].sources] == ["https://one.example"]
    assert [s.url for s in turns[2].sources] == ["https://two.example"]


def test_get_turn_returns_none_for_an_unknown_id(store):
    assert store.get_turn("nope") is None


# ------------------------------------------------------------------- history

def test_threads_are_listed_by_most_recent_activity(store):
    older = store.create_thread("older thread")
    newer = store.create_thread("newer thread")
    # asking a follow-up in the older thread should lift it back to the top
    store.add_turn(older, "a follow-up", run_id="r9")

    listed = [t.id for t in store.list_threads()]
    assert listed[0] == older
    assert newer in listed


def test_thread_list_reports_how_many_turns_each_has(store):
    thread_id = store.create_thread("q1")
    store.add_turn(thread_id, "q1", run_id="r1")
    store.add_turn(thread_id, "q2", run_id="r2")
    assert store.list_threads()[0].turn_count == 2


def test_history_survives_reopening_the_database(tmp_path):
    """The whole point of persistence -- a restart must not lose threads."""
    path = tmp_path / "conversations.sqlite"
    first = Store(path)
    thread_id = first.create_thread("remembered question")
    turn_id, _ = first.add_turn(thread_id, "remembered question", run_id="r1")
    first.complete_turn(turn_id, answer="remembered answer",
                        sources=[Source(url="https://kept.example", title="kept")])

    reopened = Store(path)
    threads = reopened.list_threads()
    assert [t.title for t in threads] == ["remembered question"]
    turns = reopened.get_turns(thread_id)
    assert turns[0].answer == "remembered answer"
    assert turns[0].sources[0].url == "https://kept.example"


def test_empty_database_lists_nothing(store):
    assert store.list_threads() == []
