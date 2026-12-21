"""One external task counter: the plan's position, never the store id.

The reported defect: the lifecycle lines numbered a task "2 of 11" from the
plan while the tracker numbered the same row "task 4" from its store id, two
meta rows having been added to the list ahead of the plan. Two counters, one
task. Every surface below therefore renders the plan-scoped label and nothing
else: the block, the refusal text, the tool result, and the pacing line.
"""

import json

from agent.task_manager import TASK_MAP_TOOL_REMINDER, tool_result_reminder
from tools.todo_tool import TodoStore, todo_tool

PLAN = "plan.md"

# The reported list: two agent-authored rows ahead of the plan's eleven, so the
# plan's task 2 carries store id 4.
INCIDENT = [
    {"id": "1", "content": "research", "status": "completed"},
    {"id": "2", "content": "write the plan", "status": "completed"},
] + [
    {"id": str(index + 3), "content": f"plan task {index}", "status": "pending", "plan": PLAN}
    for index in range(1, 12)
]


def _incident_store() -> TodoStore:
    store = TodoStore()
    store.write([dict(item) for item in INCIDENT])
    return store


class _Agent:
    def __init__(self, store):
        self._todo_store = store
        self._lifecycle_reminder_issued = False


def test_block_numbers_the_plan_not_the_tracker():
    store = _incident_store()

    block = store.format_for_turn() or ""

    # Plan task 1 is store row 3. The card names it 1/11 and never 3.
    assert "- [1/11] plan task 1 (pending)" in block
    assert "[3]" not in block
    # One card only: no other plan row and no completed row renders.
    assert "plan task 2" not in block
    assert "research" not in block


def test_a_row_outside_the_plan_carries_no_label():
    store = _incident_store()
    store.write([{"id": "1", "content": "research", "status": "in_progress"}], merge=True)

    block = store.format_for_turn() or ""

    # The current row is outside the plan, so it carries no position, and the
    # plan's rows stay out of the card.
    assert "- research (in_progress)" in block
    assert "plan task 1" not in block


def test_a_list_with_no_plan_numbers_its_own_rows():
    store = TodoStore()
    store.write([
        {"id": "1", "content": "alpha", "status": "pending"},
        {"id": "2", "content": "beta", "status": "pending"},
    ])

    block = store.format_for_turn() or ""

    assert "- [1/2] alpha (pending)" in block
    assert "beta" not in block


def test_a_lifecycle_action_takes_the_label_from_the_block():
    store = _incident_store()

    # Plan task 1 is store row 3; the block called it 1/11.
    assert store.transition("begin", "1/11")["ok"] is True
    assert store.read()[2]["status"] == "in_progress"


def test_a_merge_write_can_rename_by_label():
    store = _incident_store()

    store.write([{"label": "2/11", "content": "renamed"}], merge=True)

    assert store.read()[3]["content"] == "renamed"


def test_a_refusal_names_rows_by_label():
    store = _incident_store()
    store.transition("begin", "1/11")

    refusal = store.transition("begin", "2/11")["error"]

    assert "1/11" in refusal
    assert "task 3" not in refusal
    assert "task 4" not in refusal


def test_the_tool_result_counts_the_plan():
    store = _incident_store()

    payload = json.loads(todo_tool(store=store))

    assert payload["summary"]["total"] == 11
    assert payload["summary"]["rows"] == 13
    # The payload carries one card, not the list.
    assert payload["task"]["task"] == "1/11"
    assert payload["task"]["content"] == "plan task 1"


def test_the_pacing_line_names_the_plan_position(tmp_path):
    store = _incident_store()
    target = tmp_path / "plan_task_1.py"
    target.write_text("a", encoding="utf-8")
    spec = tmp_path / "spec.md"
    spec.write_text(
        "# one\n\n## Implementation Map\n\n"
        "| Unit | Location | Detail | Requirements | Design decision |\n"
        "| ---- | -------- | ------ | ------------ | --------------- |\n"
        f"| Unit | `{target}` | detail | 1 | 1 |\n",
        encoding="utf-8",
    )
    store.write(
        [
            {
                "id": "3",
                "content": "plan task 1",
                "status": "pending",
                "plan": PLAN,
                "spec": str(spec),
            }
        ],
        merge=True,
    )
    store.transition("begin", "1/11")

    line = tool_result_reminder(_Agent(store), "read_file")

    assert line == TASK_MAP_TOOL_REMINDER.format(
        label="1/11", content="plan task 1", changed=0, total=1
    )
