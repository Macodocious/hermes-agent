"""A close that leaves no active task holds its completion line to turn end.

A close that promotes a successor records its completion line immediately. A
close with no successor is the turn's final completion: its line is held, the
mid-turn drain skips it, and the turn finalizer releases it so the finish
still ships.
"""

from agent import task_manager
from tests.todo.map_helpers import MAP_ROW, one_row_spec
from tools.todo_tool import NOTICE_COMPLETED, TodoStore


def _store(*contents):
    store = TodoStore()
    store.write([
        {
            "id": str(index),
            "content": text,
            "status": "pending",
            "spec": one_row_spec(f"{text}.md"),
        }
        for index, text in enumerate(contents, start=1)
    ])
    store.drain_notices()
    return store


def _agent(store, callback):
    agent = type("_Agent", (), {})()
    agent._todo_store = store
    agent.todo_notice_callback = callback
    return agent


class TestFinalClose:
    def test_a_close_with_a_successor_records_its_line(self):
        store = _store("one", "two")
        assert store.transition("begin", "1")["ok"]
        store.drain_notices()
        store.mark_work(rows=[MAP_ROW])
        notice = next(
            n for n in store.pending_notices() if n["kind"] == NOTICE_COMPLETED
        )
        assert notice["held"] is False

    def test_a_close_with_no_successor_records_an_unheld_line(self):
        store = _store("one")
        assert store.transition("begin", "1")["ok"]
        store.drain_notices()
        store.mark_work(rows=[MAP_ROW])
        notice = next(
            n for n in store.pending_notices() if n["kind"] == NOTICE_COMPLETED
        )
        assert notice["held"] is False

    def test_a_cancellation_is_recorded(self):
        store = _store("one")
        assert store.transition("begin", "1")["ok"]
        assert store.transition("cancel", "1", "not needed")["ok"]
        notice = next(
            n for n in store.pending_notices() if n["kind"] == "cancelled"
        )
        assert notice["held"] is False


class TestDrain:
    def test_both_closes_ship_in_their_own_calls(self):
        store = _store("one", "two")
        assert store.transition("begin", "1")["ok"]
        store.mark_work(rows=[MAP_ROW])
        store.drain_notices()
        assert store.transition("begin", "2")["ok"]
        store.drain_notices()
        store.mark_work(rows=[MAP_ROW])
        sent = []

        task_manager._emit_pending_notices(_agent(store, sent.append))

        assert sent == ["✅ Task completed: two"]
        assert store.pending_notices() == []


class TestRelease:
    def test_release_ships_the_final_close(self):
        store = _store("one")
        assert store.transition("begin", "1")["ok"]
        store.drain_notices()
        store.mark_work(rows=[MAP_ROW])
        sent = []

        task_manager.release_held_notices(_agent(store, sent.append))

        assert sent == ["✅ Task completed: one"]
        assert store.pending_notices() == []
