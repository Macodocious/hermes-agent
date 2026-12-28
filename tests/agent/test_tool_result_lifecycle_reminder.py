"""The tool-result lifecycle line: the Implementation Map count, on change only.

The turn-end audit speaks only after the turn. This speaks at the call that
did the work, which is where the transition belongs. It refuses nothing and
changes no row — the model still owns the transition.
"""

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.task_manager import (
    LIFECYCLE_TOOL_REMINDER,
    PACING_CONTENT_MAX_CHARS,
    tool_result_reminder,
)
from tools.todo_tool import TodoStore


def _agent(store: TodoStore) -> SimpleNamespace:
    return SimpleNamespace(_todo_store=store, _lifecycle_reminder_issued=False)


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr("agent.task_manager._lifecycle_config", lambda: {"enabled": True})


def _map_doc(tmp_path: Path, name: str, locations) -> str:
    rows = "\n".join(
        f"| Unit | `{location}` | detail | 1 | 1 |" for location in locations
    )
    document = (
        f"# {name}\n\n## Implementation Map\n\n"
        "| Unit | Location | Detail | Requirements | Design decision |\n"
        "| ---- | -------- | ------ | ------------ | --------------- |\n"
        f"{rows}\n\n## Functional Requirements\n\n1. one\n"
    )
    path = tmp_path / f"{name}.md"
    path.write_text(document, encoding="utf-8")
    return str(path)


def _mapped_store(tmp_path: Path) -> TodoStore:
    one = tmp_path / "one.py"
    two = tmp_path / "two.py"
    one.write_text("a", encoding="utf-8")
    two.write_text("b", encoding="utf-8")
    store = TodoStore()
    store.write(
        [
            {
                "id": "1",
                "content": "Build the thing",
                "status": "pending",
                "spec": _map_doc(tmp_path, "one", [one]),
            },
            {
                "id": "2",
                "content": "Second",
                "status": "pending",
                "spec": _map_doc(tmp_path, "two", [two]),
            },
        ]
    )
    return store


def _store_with(status: str) -> TodoStore:
    from tests.todo.map_helpers import MAP_ROW, one_row_spec

    store = TodoStore()
    store.write(
        [
            {
                "id": "1",
                "content": "Build the thing",
                "status": "pending",
                "spec": one_row_spec("lifecycle-one.md"),
            }
        ]
    )
    if status != "pending":
        store.transition("begin", "1")
    if status == "completed":
        store.mark_work(rows=[MAP_ROW])
    return store


def test_reminder_fires_once_when_a_startable_task_is_not_current() -> None:
    agent = _agent(_store_with("pending"))

    assert tool_result_reminder(agent, "read_file") == LIFECYCLE_TOOL_REMINDER
    assert tool_result_reminder(agent, "read_file") == ""


def test_no_reminder_once_every_row_is_closed() -> None:
    from tests.todo.map_helpers import MAP_ROW, one_row_spec

    store = TodoStore()
    store.write(
        [
            {
                "id": str(index),
                "content": f"Closed {index}",
                "status": "pending",
                "spec": one_row_spec(f"closed-{index}.md"),
            }
            for index in range(1, 6)
        ]
        + [{"id": "6", "content": "Dropped", "status": "pending"}]
    )
    for item_id in ("1", "2", "3", "4", "5"):
        store.transition("begin", item_id)
        store.mark_work(rows=[MAP_ROW])
    store.transition("cancel", "6", reason="not needed")

    agent = _agent(store)
    assert tool_result_reminder(agent, "read_file") == ""
    assert tool_result_reminder(agent, "read_file") == ""


def test_reminder_still_fires_for_a_paused_row() -> None:
    store = _store_with("in_progress")
    store.mark_work()
    store.transition("pause", "1")

    agent = _agent(store)
    assert tool_result_reminder(agent, "read_file") == LIFECYCLE_TOOL_REMINDER
    assert tool_result_reminder(agent, "read_file") == ""


def test_map_line_reports_progress_and_ships_only_on_change(tmp_path: Path) -> None:
    store = _mapped_store(tmp_path)
    agent = _agent(store)
    store.transition("begin", "1")

    first = tool_result_reminder(agent, "read_file")
    assert first == (
        '[Task lifecycle] Task 1/2 "Build the thing" — 0 of 1 '
        "Implementation Map rows credited."
    )
    assert tool_result_reminder(agent, "read_file") == ""

    store.mark_work(rows=["Unit"])  # credits the row; the task closes and 2 is promoted
    done = tool_result_reminder(agent, "read_file")
    assert "Task 2/2" in done
    assert "0 of 1 Implementation Map rows credited." in done
    assert tool_result_reminder(agent, "read_file") == ""


def test_a_call_naming_another_tasks_location_names_no_other_task(
    tmp_path: Path,
) -> None:
    store = _mapped_store(tmp_path)
    agent = _agent(store)
    store.transition("begin", "1")
    (tmp_path / "two.py").write_text("changed", encoding="utf-8")
    store.mark_work()

    line = tool_result_reminder(agent, "read_file")

    assert line == (
        '[Task lifecycle] Task 1/2 "Build the thing" — 0 of 1 '
        "Implementation Map rows credited."
    )
    assert "task 2/2" not in line


def test_no_map_line_when_the_document_carries_no_map() -> None:
    store = TodoStore()
    store.write([{"id": "1", "content": "Build the thing", "status": "pending"}])
    store.transition("begin", "1")

    assert tool_result_reminder(_agent(store), "read_file") == ""


def test_map_line_resets_for_a_task_promoted_in_the_same_turn(tmp_path: Path) -> None:
    store = _mapped_store(tmp_path)
    agent = _agent(store)
    store.transition("begin", "1")
    assert "Task 1/2" in tool_result_reminder(agent, "read_file")

    store.mark_work(rows=["Unit"])  # closes task 1 and promotes task 2

    line = tool_result_reminder(agent, "read_file")
    assert "Task 2/2" in line
    assert "0 of 1" in line


def test_map_line_caps_long_content(tmp_path: Path) -> None:
    target = tmp_path / "x.py"
    target.write_text("a", encoding="utf-8")
    store = TodoStore()
    store.write(
        [
            {
                "id": "1",
                "content": "x" * 500,
                "status": "pending",
                "spec": _map_doc(tmp_path, "x", [target]),
            }
        ]
    )
    store.transition("begin", "1")

    line = tool_result_reminder(_agent(store), "read_file")
    assert '"' + "x" * PACING_CONTENT_MAX_CHARS + '…"' in line


def test_count_survives_json_round_trip() -> None:
    store = _store_with("in_progress")
    store.mark_work()
    store.mark_work()
    restored = TodoStore.from_json(store.to_json())

    assert restored.work_count() == 2


def test_no_reminder_for_the_lifecycle_tool_itself() -> None:
    agent = _agent(_store_with("completed"))

    assert tool_result_reminder(agent, "todo") == ""


def test_no_reminder_without_a_task_list() -> None:
    agent = _agent(TodoStore())

    assert tool_result_reminder(agent, "read_file") == ""


def test_no_reminder_when_the_lifecycle_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr("agent.task_manager._lifecycle_config", lambda: {"enabled": False})

    assert tool_result_reminder(_agent(_store_with("completed")), "read_file") == ""
    assert tool_result_reminder(_agent(_store_with("in_progress")), "read_file") == ""
