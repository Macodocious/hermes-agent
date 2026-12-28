"""The turn-end audit no longer pulls a row back: a credit closes it."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import task_manager
from tools.todo_tool import TodoStore


@pytest.fixture(autouse=True)
def _lifecycle_on(monkeypatch, tmp_path):
    monkeypatch.setattr(task_manager, "_lifecycle_config", lambda: {"enabled": True})
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: tmp_path)


def _map_doc(tmp_path: Path, name: str, location: Path) -> str:
    document = (
        f"# {name}\n\n## Implementation Map\n\n"
        "| Unit | Location | Detail | Requirements | Design decision |\n"
        "| ---- | -------- | ------ | ------------ | --------------- |\n"
        f"| Unit | `{location}` | detail | 1 | 1 |\n\n"
        "## Functional Requirements\n\n1. one\n"
    )
    path = tmp_path / f"{name}.md"
    path.write_text(document, encoding="utf-8")
    return str(path)


def _store(tmp_path: Path) -> TodoStore:
    one = tmp_path / "one.py"
    one.write_text("a", encoding="utf-8")
    store = TodoStore()
    store.write(
        [
            {
                "id": "1",
                "content": "First",
                "status": "pending",
                "spec": _map_doc(tmp_path, "one", one),
            }
        ]
    )
    return store


def _agent(store: TodoStore) -> SimpleNamespace:
    return SimpleNamespace(
        _todo_store=store,
        session_id="test-session",
        _task_lifecycle_action_issued=False,
        _task_lifecycle_nudge="",
        _lifecycle_reminder_issued=False,
    )


def test_an_open_mapped_row_gets_no_turn_end_nudge(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.transition("begin", "1")
    store.mark_work()
    agent = _agent(store)

    assert (
        task_manager.audit_turn_end(
            agent, final_response="Done.", interrupted=False, tool_call_count=3
        )
        is None
    )


def test_an_open_row_without_a_map_gets_no_turn_end_nudge(tmp_path: Path) -> None:
    store = TodoStore()
    store.write([{"id": "1", "content": "First", "status": "pending"}])
    store.transition("begin", "1")
    store.mark_work()
    agent = _agent(store)

    assert (
        task_manager.audit_turn_end(
            agent, final_response="Done.", interrupted=False, tool_call_count=3
        )
        is None
    )
