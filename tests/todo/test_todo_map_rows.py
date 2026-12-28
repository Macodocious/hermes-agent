import json
import os

from tools.todo_tool import TodoStore, implementation_map_rows

MAP_SPEC = """# First task

## Implementation Map

| Unit | Location | Detail | Requirements | Design decision |
| --- | --- | --- | --- | --- |
| check one | `/tmp/a.py` | detail a | 1 | 1 |
| check two | `/tmp/b.py` | detail b | 2 | 1 |
"""

NO_MAP_SPEC = """# Task without a map

## Scope

Nothing here.
"""


def _store(tmp_path, rows):
    items = []
    for index, (title, spec_text) in enumerate(rows, start=1):
        spec = tmp_path / f"spec{index}.md"
        spec.write_text(spec_text or "")
        item = {"id": str(index), "content": title, "status": "pending"}
        if spec_text is not None:
            item["spec"] = str(spec)
        items.append(item)
    return TodoStore.from_json(json.dumps({"items": items}))


def test_reader_returns_unit_rows(tmp_path):
    spec = tmp_path / "spec.md"
    spec.write_text(MAP_SPEC)
    assert implementation_map_rows(str(spec)) == ["check one", "check two"]
    assert implementation_map_rows("") is None


def _store_with_spec(tmp_path):
    return _store(tmp_path, [("first", MAP_SPEC), ("second", MAP_SPEC)])


def test_no_credit_without_picked_rows(tmp_path):
    store = _store_with_spec(tmp_path)
    store.transition("begin", "1", "")
    store.mark_work()
    result = store.transition("complete", "1", "")
    assert result["ok"] is False
    assert "check one" in result["error"]


def test_refusal_names_missing_rows(tmp_path):
    store = _store_with_spec(tmp_path)
    store.transition("begin", "1", "")
    store.mark_work(rows=["check one"])
    result = store.transition("complete", "1", "")
    assert result["ok"] is False
    assert "check two" in result["error"]
    assert "check one" not in result["error"]


def test_last_row_credits_and_promotes(tmp_path):
    store = _store_with_spec(tmp_path)
    store.transition("begin", "1", "")
    store.mark_work(rows=["check one"])
    assert next(i for i in store._items if i["id"] == "1")["status"] == "in_progress"
    store.mark_work(rows=["check two"])
    statuses = {i["id"]: i["status"] for i in store._items}
    assert statuses == {"1": "completed", "2": "in_progress"}


def test_row_of_another_map_is_not_credited(tmp_path):
    store = _store_with_spec(tmp_path)
    store.transition("begin", "1", "")
    store.mark_work(rows=["something else"])
    assert store._rows_done == {}
    assert store.transition("complete", "1", "")["ok"] is False


def test_task_without_readable_map_refuses_close(tmp_path):
    store = _store(tmp_path, [("first", NO_MAP_SPEC)])
    store.transition("begin", "1", "")
    store.mark_work()
    result = store.transition("complete", "1", "")
    assert result["ok"] is False
    assert "no readable rows" in result["error"]


def test_no_spec_closes_on_the_worked_mark(tmp_path):
    """A task with no specification document skips the Implementation Map check."""
    store = TodoStore.from_json(
        json.dumps({"items": [{"id": "1", "content": "task", "status": "pending"}]})
    )
    store.transition("begin", "1", "")
    store.mark_work()
    result = store.transition("complete", "1", "")
    assert result["ok"] is True
    assert result["item"]["status"] == "completed"


def test_a_pick_for_a_stale_task_id_credits_nothing(tmp_path):
    """A pick carries the task it was built for; another current task gets nothing."""
    store = _store_with_spec(tmp_path)
    store.transition("begin", "1", "")
    store.mark_work(rows=["check one"], task_id="2")
    assert store._rows_done == {}
    assert store.transition("complete", "1", "")["ok"] is False
    store.mark_work(rows=["check one"], task_id="1")
    assert store._rows_done.get("1") == ["check one"]


def test_ledger_survives_round_trip(tmp_path):
    store = _store_with_spec(tmp_path)
    store.transition("begin", "1", "")
    store.mark_work(rows=["check one"])
    restored = TodoStore.from_json(store.to_json())
    assert restored._rows_done.get("1") == ["check one"]
