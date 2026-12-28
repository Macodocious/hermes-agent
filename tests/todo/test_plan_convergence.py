"""Convergence proof: every task in a multi-item plan reaches a terminal state.

With the agent owning completion, a three-item plan converges by beginning
and completing each item in turn — the agent begins each item, so every start
is a real transition. No judge, no verdict, no second key.

The test drives the real store; it calls no LLM.
"""

from agent import task_manager
from tests.todo.map_helpers import close_by_credit, one_row_spec
from tools.todo_tool import TodoStore

PLAN_REF = "/plans/three-item-plan/plan.md"
PLAN_ITEMS = (
    ("1", "First item"),
    ("2", "Second item"),
    ("3", "Third item"),
)
TERMINAL_STATUSES = frozenset({"completed", "cancelled"})


def _seed_plan(store: TodoStore) -> None:
    store.write(
        [
            {
                "id": item_id,
                "content": content,
                "status": "pending",
                "plan": PLAN_REF,
                "spec": one_row_spec(f"item-{item_id}.md"),
            }
            for item_id, content in PLAN_ITEMS
        ]
    )


def _statuses(store: TodoStore) -> dict:
    return {item["id"]: item["status"] for item in store.read()}


def test_three_item_plan_reaches_all_terminal() -> None:
    """A three-item plan converges: all three items complete.

    The agent begins each item and completes it, so the chain walks the whole
    plan on real transitions.
    """
    store = TodoStore()
    _seed_plan(store)

    for item_id, _content in PLAN_ITEMS:
        assert store.transition("begin", item_id)["ok"] is True
        close_by_credit(store)

    statuses = _statuses(store)
    assert all(status in TERMINAL_STATUSES for status in statuses.values()), statuses
    assert statuses == {"1": "completed", "2": "completed", "3": "completed"}


def test_complete_promotes_the_next_sibling() -> None:
    """A completion makes the next item current in the same transition."""
    store = TodoStore()
    _seed_plan(store)
    store.transition("begin", "1")
    close_by_credit(store)
    assert _statuses(store)["2"] == "in_progress"


def test_plan_is_complete_reports_when_all_terminal() -> None:
    store = TodoStore()
    _seed_plan(store)
    assert task_manager.plan_is_complete(store, PLAN_REF) is False
    for item_id, _content in PLAN_ITEMS:
        store.transition("begin", item_id)
        close_by_credit(store)
    assert task_manager.plan_is_complete(store, PLAN_REF) is True
