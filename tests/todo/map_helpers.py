"""A specification document whose Implementation Map has one row, for tests.

Under the row rule a task closes only when every row of its map is credited,
so a test that needs a task to close gives its store a readable one-row map
and closes the row through the credit itself.
"""

import tempfile
from pathlib import Path

MAP_ROW = "row a"

_DIR = Path(tempfile.mkdtemp(prefix="todo-one-row-map-"))


def one_row_spec(name: str = "spec.md") -> str:
    """Path of a specification document whose map has a single row."""
    document = (
        "# Spec\n\n"
        "## Implementation Map\n\n"
        "| Unit | Location | Detail | Requirements | Design decision |\n"
        "| - | - | - | - | - |\n"
        f"| {MAP_ROW} | `{_DIR / (name + '.py')}` | work | 1 | 1 |\n"
    )
    path = _DIR / name
    path.write_text(document, encoding="utf-8")
    return str(path)


def close_by_credit(store, task_id: str = "") -> None:
    """Credit the one map row so the last credit closes the current task."""
    store.mark_work(rows=[MAP_ROW], task_id=task_id)
