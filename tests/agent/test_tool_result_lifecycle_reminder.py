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
    store = TodoStore()
    store.write([{"id": "1", "content": "Build the thing", "status": "pending"}])
    if status != "pending":
        store.transition("begin", "1")
    if status == "completed":
        store.mark_work()
        store.transition("complete", "1")
    return store


def test_reminder_fires_once_when_a_startable_task_is_not_current() -> None:
    agent = _agent(_store_with("pending"))

    assert tool_result_reminder(agent, "read_file") == LIFECYCLE_TOOL_REMINDER
    assert tool_result_reminder(agent, "read_file") == ""


def test_no_reminder_once_every_row_is_closed() -> None:
    store = TodoStore()
    store.write(
        [
            {"id": str(index), "content": f"Closed {index}", "status": "pending"}
            for index in range(1, 6)
        ]
        + [{"id": "6", "content": "Dropped", "status": "pending"}]
    )
    for item_id in ("1", "2", "3", "4", "5"):
        store.transition("begin", item_id)
        store.mark_work()
        store.transition("complete", item_id)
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
        "Implementation Map locations changed."
    )
    assert tool_result_reminder(agent, "read_file") == ""

    (tmp_path / "one.py").write_text("changed", encoding="utf-8")
    store.mark_work()
    done = tool_result_reminder(agent, "read_file")
    assert "all 1 Implementation Map locations changed" in done
    assert "Close it with todo action=complete." in done
    assert tool_result_reminder(agent, "read_file") == ""


def test_crossing_line_names_owner_and_current(tmp_path: Path) -> None:
    store = _mapped_store(tmp_path)
    agent = _agent(store)
    store.transition("begin", "1")
    (tmp_path / "two.py").write_text("changed", encoding="utf-8")
    store.mark_work(str(tmp_path / "two.py"))

    line = tool_result_reminder(agent, "read_file")

    assert "task 2/2" in line
    assert "Task 1/2 is current" in line
    assert "todo action=complete" in line
    assert "todo action=begin" in line
    # Named once: the next call carries the map line, not the crossing again.
    assert "That change is in a location" not in tool_result_reminder(agent, "read_file")


def test_a_second_crossing_location_is_named(tmp_path: Path) -> None:
    one, two, three = tmp_path / "one.py", tmp_path / "two.py", tmp_path / "three.py"
    for path in (one, two, three):
        path.write_text("a", encoding="utf-8")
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
            {
                "id": "3",
                "content": "Third",
                "status": "pending",
                "spec": _map_doc(tmp_path, "three", [three]),
            },
        ]
    )
    agent = _agent(store)
    store.transition("begin", "1")
    two.write_text("changed", encoding="utf-8")
    store.mark_work(str(two))
    assert "task 2/3" in tool_result_reminder(agent, "read_file")
    three.write_text("changed", encoding="utf-8")
    store.mark_work(str(three))
    assert "task 3/3" in tool_result_reminder(agent, "read_file")


def test_no_map_line_when_the_document_carries_no_map() -> None:
    store = _store_with("in_progress")

    assert tool_result_reminder(_agent(store), "read_file") == ""


def test_map_line_resets_for_a_task_promoted_in_the_same_turn(tmp_path: Path) -> None:
    store = _mapped_store(tmp_path)
    agent = _agent(store)
    store.transition("begin", "1")
    assert "Task 1/2" in tool_result_reminder(agent, "read_file")

    (tmp_path / "one.py").write_text("changed", encoding="utf-8")
    store.mark_work()
    store.transition("complete", "1")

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
