"""Tests for the todo tool module."""

import json

from tools.todo_tool import TodoStore, todo_tool


class TestWriteAndRead:
    def test_write_replaces_list(self):
        store = TodoStore()
        items = [
            {"id": "1", "content": "First task", "status": "pending"},
            {"id": "2", "content": "Second task", "status": "in_progress"},
        ]
        result = store.write(items)
        assert len(result) == 2
        assert result[0]["id"] == "1"
        assert result[1]["status"] == "in_progress"

    def test_read_returns_copy(self):
        store = TodoStore()
        store.write([{"id": "1", "content": "Task", "status": "pending"}])
        items = store.read()
        items[0]["content"] = "MUTATED"
        assert store.read()[0]["content"] == "Task"

    def test_write_deduplicates_duplicate_ids(self):
        store = TodoStore()
        result = store.write([
            {"id": "1", "content": "First version", "status": "pending"},
            {"id": "2", "content": "Other task", "status": "pending"},
            {"id": "1", "content": "Latest version", "status": "in_progress"},
        ])
        # Duplicate ids keep the last occurrence; replace-mode renumbers to
        # sequential ids in list order.
        assert result == [
            {"id": "1", "content": "Other task", "status": "pending"},
            {"id": "2", "content": "Latest version", "status": "in_progress"},
        ]

    def test_write_keeps_every_id_less_row(self):
        store = TodoStore()
        result = store.write([
            {"content": f"task {n}", "status": "pending"} for n in range(1, 13)
        ])
        # Id-less rows are new rows, not duplicates of one another: a
        # twelve-row write stores twelve rows.
        assert [item["content"] for item in result] == [
            f"task {n}" for n in range(1, 13)
        ]
        assert [item["id"] for item in result] == [str(n) for n in range(1, 13)]


class TestHasItems:
    def test_empty_store(self):
        store = TodoStore()
        assert store.has_items() is False

    def test_non_empty_store(self):
        store = TodoStore()
        store.write([{"id": "1", "content": "x", "status": "pending"}])
        assert store.has_items() is True


class TestFormatForInjection:
    def test_empty_returns_none(self):
        store = TodoStore()
        assert store.format_for_injection() is None

    def test_non_empty_has_markers(self):
        store = TodoStore()
        store.write([
            {"id": "1", "content": "Do thing", "status": "completed"},
            {"id": "2", "content": "Next", "status": "pending"},
            {"id": "3", "content": "Working", "status": "in_progress"},
        ])
        text = store.format_for_injection()
        # The card is the model's only view: one task, no other titles.
        assert "Working" in text
        assert "(in_progress)" in text
        assert "context compression" in text.lower()
        # Completed and pending rows are other tasks' content.
        assert "Do thing" not in text
        assert "Next" not in text
        assert "Completed — do not redo" not in text


class TestMergeMode:
    def test_update_existing_by_id(self):
        store = TodoStore()
        store.write([
            {"id": "1", "content": "Original", "status": "pending"},
        ])
        store.write(
            [{"id": "1", "status": "completed"}],
            merge=True,
        )
        items = store.read()
        assert len(items) == 1
        assert items[0]["status"] == "completed"
        assert items[0]["content"] == "Original"

    def test_merge_appends_new(self):
        store = TodoStore()
        store.write([{"id": "1", "content": "First", "status": "pending"}])
        store.write(
            [{"id": "2", "content": "Second", "status": "pending"}],
            merge=True,
        )
        items = store.read()
        assert len(items) == 2

    def test_merge_carries_the_plan_and_spec_references(self):
        """A merge update carries the plan and spec references.

        The plan's first task adopts the row the store seeded from the user's
        opening message by gaining these references, so a merge that dropped
        them would leave the adopted row unbound from its plan.
        """
        store = TodoStore()
        store.write([{"id": "1", "content": "Ship the thing", "status": "pending"}])
        store.write(
            [{"id": "1", "plan": "/plans/p/plan.md", "spec": "/plans/p/alpha.md"}],
            merge=True,
        )
        items = store.read()
        assert len(items) == 1
        assert items[0]["plan"] == "/plans/p/plan.md"
        assert items[0]["spec"] == "/plans/p/alpha.md"
        # The fields the merge already carried are untouched.
        assert items[0]["content"] == "Ship the thing"

    def test_merge_leaves_an_absent_reference_alone(self):
        """A merge update that names no reference does not clear one."""
        store = TodoStore()
        store.write([
            {"id": "1", "content": "Ship the thing", "status": "pending", "plan": "/plans/p/plan.md"},
        ])
        store.write([{"id": "1", "status": "completed"}], merge=True)
        assert store.read()[0]["plan"] == "/plans/p/plan.md"


class TestTodoToolFunction:
    def test_read_mode(self):
        store = TodoStore()
        store.write([{"id": "1", "content": "Task", "status": "pending"}])
        result = json.loads(todo_tool(store=store))
        assert result["summary"]["total"] == 1
        assert result["summary"]["pending"] == 1

    def test_write_mode(self):
        store = TodoStore()
        result = json.loads(todo_tool(
            todos=[{"id": "1", "content": "New", "status": "pending"}],
            store=store,
        ))
        assert result["summary"]["pending"] == 1

    def test_no_store_returns_error(self):
        result = json.loads(todo_tool())
        assert "error" in result


class TestTodoStoreBounds:
    """Bounds on persisted todo state (GHSA-5g4g-6jrg-mw3g hardening).

    The todo list is re-injected into context after every compression event,
    so an unbounded item — whether authored by the model or replayed from
    caller-supplied history on the API server's _hydrate_todo_store path —
    would defeat the compression it rides through. These pin the caps.
    Not a security boundary (the API surface is authenticated and the caller
    supplies their own history); this is footgun containment / parity.
    """

    def test_oversized_content_is_truncated(self):
        from tools.todo_tool import MAX_TODO_CONTENT_CHARS
        store = TodoStore()
        store.write([{"id": "1", "content": "A" * 50001, "status": "pending"}])
        item = store.read()[0]
        assert len(item["content"]) <= MAX_TODO_CONTENT_CHARS
        assert item["content"].endswith("… [truncated]")

    def test_injection_block_is_bounded(self):
        from tools.todo_tool import MAX_TODO_CONTENT_CHARS
        store = TodoStore()
        store.write([{"id": "1", "content": "A" * 50001, "status": "pending"}])
        inj = store.format_for_injection()
        # Before the fix this was ~50085 chars; now it tracks the cap.
        assert len(inj) < MAX_TODO_CONTENT_CHARS + 200

    def test_merge_update_content_is_capped(self):
        """The merge path updates content directly, bypassing _validate —
        verify it is capped too."""
        from tools.todo_tool import MAX_TODO_CONTENT_CHARS
        store = TodoStore()
        store.write([{"id": "1", "content": "short", "status": "pending"}])
        store.write([{"id": "1", "content": "B" * 50001}], merge=True)
        assert len(store.read()[0]["content"]) <= MAX_TODO_CONTENT_CHARS

    def test_item_count_is_bounded(self):
        from tools.todo_tool import MAX_TODO_ITEMS
        store = TodoStore()
        store.write([
            {"id": str(i), "content": f"task {i}", "status": "pending"}
            for i in range(5000)
        ])
        assert len(store.read()) == MAX_TODO_ITEMS

    def test_normal_list_is_unchanged(self):
        """No regression: ordinary plans pass through untouched (no marker,
        same content, same order)."""
        store = TodoStore()
        store.write([
            {"id": "1", "content": "write the report", "status": "in_progress"},
            {"id": "2", "content": "review PR", "status": "pending"},
        ])
        items = store.read()
        assert [i["content"] for i in items] == ["write the report", "review PR"]
        assert "[truncated]" not in items[0]["content"]


class TestSpecRefValidation:
    """The item carries an explicit spec ref for the renamed spec artifact."""

    def test_spec_ref_survives_validation(self):
        store = TodoStore()
        store.write([
            {"id": "1", "content": "Build", "status": "pending",
             "spec": "/p/plans/auth-oauth.md"},
        ])
        assert store.read()[0]["spec"] == "/p/plans/auth-oauth.md"

    def test_spec_ref_absent_when_unset(self):
        """No invented spec ref — an item without one carries no key."""
        store = TodoStore()
        store.write([{"id": "1", "content": "Build", "status": "pending"}])
        assert "spec" not in store.read()[0]

    def test_blank_spec_ref_is_not_carried(self):
        store = TodoStore()
        store.write([
            {"id": "1", "content": "Build", "status": "pending", "spec": "   "},
        ])
        assert "spec" not in store.read()[0]

    def test_non_string_spec_ref_is_rejected(self):
        """Only a string spec ref is a reference; a non-string is ignored."""
        store = TodoStore()
        store.write([
            {"id": "1", "content": "Build", "status": "pending", "spec": 123},
        ])
        assert "spec" not in store.read()[0]


class TestSeededRowKeepsItsIdentity:
    """The first write after the seed renames the seeded row, not a copy.

    The per-turn block asks the model to rename the seeded row on its first
    write. A rename changes the words, so matching the row by content put one
    request in the list twice (session 20261129_171432_fe68ffc0).
    """

    @staticmethod
    def _seeded(text="Why is the build failing?"):
        store = TodoStore()
        store.seed_from_user_message(text)
        return store

    def test_reworded_merge_write_renames_the_seed(self):
        store = self._seeded()
        payload = json.loads(todo_tool(
            todos=[{"content": "Explain the build failure", "status": "pending"}],
            merge=True,
            store=store,
        ))
        assert [row["content"] for row in store.read()] == ["Explain the build failure"]
        assert payload["summary"]["rows"] == 1

    def test_replace_write_keeps_one_row(self):
        store = self._seeded()
        todo_tool(
            todos=[{"content": "Explain the build failure", "status": "pending"}],
            store=store,
        )
        assert [row["content"] for row in store.read()] == ["Explain the build failure"]

    def test_several_rows_adopt_the_first(self):
        store = self._seeded()
        todo_tool(
            todos=[
                {"content": "Explain the build failure", "status": "pending"},
                {"content": "Then fix it", "status": "pending"},
            ],
            merge=True,
            store=store,
        )
        assert [row["content"] for row in store.read()] == [
            "Explain the build failure",
            "Then fix it",
        ]

    def test_a_later_write_adds_a_new_row(self):
        store = self._seeded()
        todo_tool(
            todos=[{"content": "Explain the build failure", "status": "pending"}],
            merge=True,
            store=store,
        )
        todo_tool(
            todos=[{"content": "Then fix it", "status": "pending"}],
            merge=True,
            store=store,
        )
        assert [row["content"] for row in store.read()] == [
            "Explain the build failure",
            "Then fix it",
        ]

    def test_a_write_that_lands_nothing_keeps_the_seed(self):
        store = self._seeded()
        todo_tool(todos=[], merge=True, store=store)
        assert len(store.read()) == 1
        assert "Rename the seeded task" in (store.format_for_turn() or "")


class TestUnmatchedTaskNumberIsRefused:
    """A write naming a task number no row holds is refused whole."""

    @staticmethod
    def _store():
        store = TodoStore()
        store.write([
            {"id": "1", "content": "First", "status": "in_progress"},
            {"id": "2", "content": "Second", "status": "pending"},
        ])
        return store

    def test_a_missing_task_number_refuses_the_write(self):
        store = self._store()
        result = todo_tool(
            todos=[{"label": "1/9", "content": "renamed"}],
            merge=True,
            store=store,
        )
        assert "no task with id or label 1/9" in result
        assert [row["content"] for row in store.read()] == ["First", "Second"]

    def test_a_matching_task_number_still_writes(self):
        store = self._store()
        todo_tool(todos=[{"label": "1/2", "content": "renamed"}], merge=True, store=store)
        assert store.read()[0]["content"] == "renamed"

    def test_one_bad_number_blocks_the_good_rows(self):
        store = self._store()
        result = todo_tool(
            todos=[
                {"label": "2/2", "content": "Second renamed"},
                {"label": "2/9", "content": "nowhere"},
            ],
            merge=True,
            store=store,
        )
        assert "no task with id or label 2/9" in result
        assert [row["content"] for row in store.read()] == ["First", "Second"]

    def test_a_row_without_a_label_is_still_new(self):
        store = self._store()
        todo_tool(todos=[{"content": "Third", "status": "pending"}], merge=True, store=store)
        assert [row["content"] for row in store.read()] == ["First", "Second", "Third"]
