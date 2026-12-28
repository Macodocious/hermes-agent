"""Work credit follows the Implementation Map's rows the user picked on approval."""

from pathlib import Path

from tools.todo_tool import TodoStore


def _spec(tmp_path: Path, name: str) -> str:
    document = (
        f"# {name}\n\n## Implementation Map\n\n"
        "| Unit | Location | Detail | Requirements | Design decision |\n"
        "| ---- | -------- | ------ | ------------ | --------------- |\n"
        f"| {name} check | `/tmp/{name}.py` | detail | 1 | 1 |\n"
        f"| {name} tests | `/tmp/{name}_test.py` | detail | 2 | 1 |\n\n"
        "## Functional Requirements\n\n1. one\n"
    )
    path = tmp_path / f"{name}.md"
    path.write_text(document, encoding="utf-8")
    return str(path)


def _store(tmp_path: Path) -> TodoStore:
    store = TodoStore()
    store.write(
        [
            {
                "id": "1",
                "content": "one",
                "status": "pending",
                "spec": _spec(tmp_path, "one"),
            },
            {
                "id": "2",
                "content": "two",
                "status": "pending",
                "spec": _spec(tmp_path, "two"),
            },
        ]
    )
    return store


def test_a_picked_row_credits_and_an_unrelated_call_does_not(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.transition("begin", "1")["ok"] is True
    store.mark_work()
    assert store.transition("complete", "1")["ok"] is False
    store.mark_work(rows=["one check"])
    assert store.transition("complete", "1")["ok"] is False
    store.mark_work(rows=["one tests"])
    statuses = {item["id"]: item["status"] for item in store.read()}
    assert statuses == {"1": "completed", "2": "in_progress"}


def test_a_row_of_another_task_is_not_credited(tmp_path: Path) -> None:
    store = _store(tmp_path)
    assert store.transition("begin", "1")["ok"] is True
    store.mark_work(rows=["two check"])
    assert store.transition("complete", "1")["ok"] is False
    assert store._rows_done == {}


def test_a_store_without_specs_closes_on_the_worked_mark(tmp_path: Path) -> None:
    store = TodoStore()
    store.write([{"id": "1", "content": "one", "status": "pending"}])
    assert store.transition("begin", "1")["ok"] is True
    store.mark_work()
    result = store.transition("complete", "1")
    assert result["ok"] is True
    assert result["item"]["status"] == "completed"


def test_a_pick_for_another_task_id_credits_nothing(tmp_path: Path) -> None:
    """The task id a pick was built for is the one it credits."""
    store = _store(tmp_path)
    assert store.transition("begin", "1")["ok"] is True
    store.mark_work(rows=["one check"], task_id="2")
    assert store._rows_done == {}
    store.mark_work(rows=["one check"], task_id="1")
    assert store._rows_done.get("1") == ["one check"]
