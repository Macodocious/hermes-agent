"""Work credit follows the Implementation Map's locations, not the call count."""

from pathlib import Path
from types import SimpleNamespace

from agent.tool_executor import _mark_work_under_current_task, _named_path_stamp
from tools.todo_tool import TodoStore


def _spec(tmp_path: Path, name: str, location: Path) -> str:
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
    one.write_text("a")
    two.write_text("b")
    store = TodoStore()
    store.write(
        [
            {
                "id": "1",
                "content": "one",
                "status": "pending",
                "spec": _spec(tmp_path, "one", one),
            },
            {
                "id": "2",
                "content": "two",
                "status": "pending",
                "spec": _spec(tmp_path, "two", two),
            },
        ]
    )
    return store


def test_a_change_to_a_mapped_file_credits_and_an_unrelated_call_does_not(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path)
    assert store.transition("begin", "1")["ok"] is True
    store.mark_work()
    assert store.transition("complete", "1")["ok"] is False
    (tmp_path / "one.py").write_text("changed")
    store.mark_work()
    assert store.transition("complete", "1")["ok"] is True


def test_a_change_owned_by_another_task_is_a_crossing(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.transition("begin", "1")["ok"] is True
    (tmp_path / "two.py").write_text("changed")
    store.mark_work(str(tmp_path / "two.py"))
    assert store.transition("complete", "1")["ok"] is False
    assert store._crossing["owner_id"] == "2"


def test_a_store_without_specs_keeps_the_any_call_credit(tmp_path: Path) -> None:
    store = TodoStore()
    store.write([{"id": "1", "content": "one", "status": "pending"}])
    store.transition("begin", "1")
    store.mark_work()
    assert store.transition("complete", "1")["ok"] is True


def test_a_read_of_an_unmapped_path_credits_nothing(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.transition("begin", "1")["ok"] is True
    other = tmp_path / "unrelated.txt"
    other.write_text("hello", encoding="utf-8")
    args = {"path": str(other)}
    agent = SimpleNamespace(_todo_store=store, _lifecycle_reminder_issued=False)
    _mark_work_under_current_task(agent, "read_file", args, _named_path_stamp(args))
    assert store.transition("complete", "1")["ok"] is False


def test_a_change_to_an_unmapped_path_credits_the_row(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.transition("begin", "1")["ok"] is True
    other = tmp_path / "unrelated.txt"
    other.write_text("hello", encoding="utf-8")
    args = {"path": str(other)}
    agent = SimpleNamespace(_todo_store=store, _lifecycle_reminder_issued=False)
    before = _named_path_stamp(args)
    other.write_text("changed", encoding="utf-8")
    _mark_work_under_current_task(agent, "patch", args, before)
    assert store.transition("complete", "1")["ok"] is True


def test_a_null_byte_path_is_an_absent_stamp(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.transition("begin", "1")["ok"] is True
    assert TodoStore.file_stamp("a\x00b") is None
    args = {"path": "a\x00b"}
    before = _named_path_stamp(args)
    assert before is None
    agent = SimpleNamespace(_todo_store=store, _lifecycle_reminder_issued=False)
    _mark_work_under_current_task(agent, "read_file", args, before)
    assert store.transition("complete", "1")["ok"] is False


def test_a_raising_pre_call_stamp_fails_open(monkeypatch) -> None:
    def raise_stamp(path: str):
        raise RuntimeError("boom")

    monkeypatch.setattr(TodoStore, "file_stamp", staticmethod(raise_stamp))
    assert _named_path_stamp({"path": "/tmp/x"}) is None


def test_a_raising_stamp_does_not_escape_marking(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.transition("begin", "1")["ok"] is True

    def raise_stamp(path: str):
        raise RuntimeError("boom")

    store.file_stamp = raise_stamp
    agent = SimpleNamespace(_todo_store=store, _lifecycle_reminder_issued=False)
    _mark_work_under_current_task(agent, "read_file", {"path": "/tmp/x"}, [1, 2])
    assert store.transition("complete", "1")["ok"] is False
