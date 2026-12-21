"""The turn-end audit pulls back a row whose work is done but left open."""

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
    two = tmp_path / "two.py"
    one.write_text("a", encoding="utf-8")
    two.write_text("b", encoding="utf-8")
    store = TodoStore()
    store.write(
        [
            {
                "id": "1",
                "content": "First",
                "status": "pending",
                "spec": _map_doc(tmp_path, "one", one),
            },
            {
                "id": "2",
                "content": "Second",
                "status": "pending",
                "spec": _map_doc(tmp_path, "two", two),
            },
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


def test_a_satisfied_row_is_pulled_back_once(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.transition("begin", "1")
    (tmp_path / "one.py").write_text("changed", encoding="utf-8")
    store.mark_work()
    agent = _agent(store)

    nudge = task_manager.audit_turn_end(
        agent, final_response="Done.", interrupted=False, tool_call_count=3
    )
    assert nudge is not None
    assert "all 1 Implementation Map locations changed" in nudge
    assert "todo action=complete" in nudge
    assert (
        task_manager.audit_turn_end(
            agent, final_response="Done.", interrupted=False, tool_call_count=3
        )
        is None
    )


def test_a_crossed_row_is_pulled_back_with_both_calls(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.transition("begin", "1")
    (tmp_path / "two.py").write_text("changed", encoding="utf-8")
    store.mark_work(str(tmp_path / "two.py"))
    agent = _agent(store)

    nudge = task_manager.audit_turn_end(
        agent, final_response="Done.", interrupted=False, tool_call_count=3
    )
    assert nudge is not None
    assert "task 2/2" in nudge
    assert "todo action=complete" in nudge and "todo action=begin" in nudge


def test_a_row_without_a_map_is_never_pulled_back(tmp_path: Path) -> None:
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


def test_a_row_not_yet_satisfied_is_never_pulled_back(tmp_path: Path) -> None:
    store = _store(tmp_path)
    store.transition("begin", "1")
    agent = _agent(store)

    assert (
        task_manager.audit_turn_end(
            agent, final_response="Working.", interrupted=False, tool_call_count=3
        )
        is None
    )
