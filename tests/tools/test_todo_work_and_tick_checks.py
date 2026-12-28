"""Tests for the close checks: work under the row, credited map rows.

A ``complete`` is the only signal the store has that a task is finished, so a
close the lifecycle did not see happen is refused:

- every row of the task's Implementation Map must be credited — the credit
  comes from the approval that picks the row, and the last credit closes the
  task by itself;
- the row must still carry a work mark, set by the executor when a call other
  than ``todo`` runs while the row is current.
"""

import json

from tests.todo.map_helpers import MAP_ROW, one_row_spec
from tools.todo_tool import TodoStore, todo_tool


def _store_with(*contents: str) -> TodoStore:
    store = TodoStore()
    store.write(
        [
            {
                "id": str(index),
                "content": text,
                "status": "pending",
                "spec": one_row_spec(f"{text}.md"),
            }
            for index, text in enumerate(contents, start=1)
        ]
    )
    return store


def _credited_store(*contents: str, worked: str = "") -> TodoStore:
    """A store whose head row has its one map row credited, at a chosen work mark."""
    items = [
        {
            "id": str(index),
            "content": text,
            "status": "in_progress" if index == 1 else "pending",
            "spec": one_row_spec(f"{text}-credited.md"),
        }
        for index, text in enumerate(contents, start=1)
    ]
    payload = {
        "items": items,
        "rows_done": {"1": [MAP_ROW]},
        "worked_id": worked,
        "last_close_request": "",
        "start_line_sent_id": "1",
        "work_count": 1,
        "lifecycle_line": "",
    }
    return TodoStore.from_json(json.dumps(payload))


def _close(store: TodoStore, item_id: str, request_id: str = "turn:api:1") -> dict:
    return store.transition("complete", item_id, "", request_id=request_id)


class TestWorkUnderTheRow:
    def test_close_without_work_is_refused(self):
        store = _credited_store("one", worked="")
        result = _close(store, "1")
        assert result["ok"] is False
        assert "no work under it" in result["error"]
        assert store.read()[0]["status"] == "in_progress"

    def test_close_after_work_passes(self):
        store = _credited_store("one", worked="1")
        assert _close(store, "1")["ok"] is True
        assert store.read()[0]["status"] == "completed"

    def test_work_before_begin_is_not_credited(self):
        store = _store_with("one")
        store.mark_work()  # no row is current, so nothing is recorded
        assert store.transition("begin", "1")["ok"]
        assert _close(store, "1")["ok"] is False

    def test_promoted_row_needs_its_own_credit(self):
        store = _store_with("one", "two")
        assert store.transition("begin", "1")["ok"]
        store.mark_work(rows=[MAP_ROW])
        # Task 2 is current now and its map row is not credited yet.
        result = _close(store, "2", request_id="turn:api:2")
        assert result["ok"] is False
        assert "uncredited" in result["error"]
        store.mark_work(rows=[MAP_ROW], task_id="2")
        statuses = {item["id"]: item["status"] for item in store.read()}
        assert statuses == {"1": "completed", "2": "completed"}


class TestToolEntry:
    def test_tool_entry_closes_a_credited_worked_row(self):
        store = _credited_store("one", worked="1")
        payload = json.loads(
            todo_tool(action="complete", item_id="1", store=store, request_id="m1")
        )
        assert payload["summary"]["completed"] == 1

    def test_tool_entry_refuses_an_uncredited_row(self):
        store = _store_with("one")
        assert store.transition("begin", "1")["ok"]
        refused = todo_tool(action="complete", item_id="1", store=store, request_id="m1")
        assert "uncredited" in refused
