"""The todo result carries the task's specification document when its tenure opens."""

import json
from pathlib import Path

from tools.todo_tool import TodoStore, todo_tool


def _store(tmp_path: Path) -> TodoStore:
    one = tmp_path / "one.md"
    one.write_text("# one\n", encoding="utf-8")
    two = tmp_path / "two.md"
    two.write_text("# two\n\nfull text\n", encoding="utf-8")
    store = TodoStore()
    store.write(
        [
            {"id": "1", "content": "one", "status": "pending", "spec": str(one)},
            {"id": "2", "content": "two", "status": "pending", "spec": str(two)},
        ]
    )
    return store


def test_begin_carries_the_specification_document(tmp_path: Path) -> None:
    store = _store(tmp_path)
    payload = json.loads(todo_tool(action="begin", item_id="1", store=store))
    assert payload["specification"] == "# one\n"


def test_complete_promotion_carries_the_next_document(tmp_path: Path) -> None:
    store = _store(tmp_path)
    todo_tool(action="begin", item_id="1", store=store)
    store.mark_work()
    payload = json.loads(todo_tool(action="complete", item_id="1", store=store))
    assert payload["specification"] == "# two\n\nfull text\n"


def test_resume_reads_the_document_again(tmp_path: Path) -> None:
    store = _store(tmp_path)
    todo_tool(action="begin", item_id="1", store=store)
    todo_tool(action="pause", item_id="1", store=store)
    assert "specification" not in json.loads(todo_tool(item_id="1", store=store))
    Path(store.read()[0]["spec"]).write_text("# one changed\n", encoding="utf-8")
    payload = json.loads(todo_tool(action="resume", item_id="1", store=store))
    assert payload["specification"] == "# one changed\n"


def test_missing_document_is_named(tmp_path: Path) -> None:
    store = TodoStore()
    store.write([{"id": "1", "content": "one", "status": "pending"}])
    payload = json.loads(todo_tool(action="begin", item_id="1", store=store))
    assert "Specification document missing" in payload["specification"]


def test_a_repeated_begin_carries_no_document(tmp_path: Path) -> None:
    store = _store(tmp_path)
    todo_tool(action="begin", item_id="1", store=store)
    payload = json.loads(todo_tool(action="begin", item_id="1", store=store))
    assert "specification" not in payload
