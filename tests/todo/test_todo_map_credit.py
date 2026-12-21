"""Work credit follows the Implementation Map's locations, not the call count."""

from pathlib import Path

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
