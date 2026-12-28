"""Tests for hermes_cli/tasks.py — persistent task state (P1/P5).

Mirrors the hermes_cli/goals.py test fixture pattern: isolated HERMES_HOME
so SessionDB.state_meta writes never touch the real database.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so SessionDB.state_meta writes don't clobber the real one."""
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    # hermes_state.DEFAULT_DB_PATH is frozen at module import time, and other
    # test modules (e.g. test_turn_context.py) import hermes_state at module
    # level — so by the time this fixture runs, the constant may already point
    # at the real state.db. Pin it explicitly so SessionDB() resolves to the
    # isolated home regardless of import order.
    import hermes_state

    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", home / "state.db")

    # Bust the tasks-module's DB cache for each test so it re-resolves HERMES_HOME.
    from hermes_cli import tasks

    tasks._DB_CACHE.clear()
    yield home
    tasks._DB_CACHE.clear()


class _StubAgent:
    """Minimal stand-in carrying the attributes persist_todo_store reads."""

    def __init__(self, session_id: str = ""):
        from tools.todo_tool import TodoStore

        self.session_id: Optional[str] = session_id or None
        self._todo_store: Optional[Any] = TodoStore()
        self._persist_disabled = False


class TestSaveLoadTodo:
    def test_save_and_load_round_trip(self, hermes_home):
        from hermes_cli.tasks import load_todo, save_todo
        from tools.todo_tool import TodoStore

        store = TodoStore()
        store.write([{"id": "1", "content": "Ship it", "status": "in_progress"}])
        save_todo("sess-1", store)

        loaded = load_todo("sess-1")
        assert loaded is not None
        assert loaded.read() == store.read()

    def test_load_missing_session_returns_none(self, hermes_home):
        from hermes_cli.tasks import load_todo

        assert load_todo("nope") is None

    def test_load_empty_session_id_returns_none(self, hermes_home):
        from hermes_cli.tasks import load_todo

        assert load_todo("") is None

    def test_corrupt_row_returns_none(self, hermes_home):
        from hermes_cli import tasks
        from hermes_cli.tasks import _get_session_db

        db = _get_session_db()
        assert db is not None
        db.set_meta("todo:sess-bad", "{{{ not json")
        assert tasks.load_todo("sess-bad") is None

    def test_save_is_noop_without_db(self, hermes_home, monkeypatch):
        from hermes_cli import tasks

        monkeypatch.setattr(tasks, "_get_session_db", lambda: None)
        # Must not raise.
        tasks.save_todo("sess-1", object())


class TestClearTodo:
    def test_clear_removes_row(self, hermes_home):
        from hermes_cli.tasks import clear_todo, load_todo, save_todo
        from tools.todo_tool import TodoStore

        save_todo("sess-1", TodoStore())
        assert clear_todo("sess-1") is True
        assert load_todo("sess-1") is None

    def test_clear_missing_row_returns_false(self, hermes_home):
        from hermes_cli.tasks import clear_todo

        assert clear_todo("missing") is False

    def test_clear_empty_session_id_returns_false(self, hermes_home):
        from hermes_cli.tasks import clear_todo

        assert clear_todo("") is False


class TestMigrateTodoToSession:
    def test_migrates_active_store_to_child(self, hermes_home):
        from hermes_cli.tasks import load_todo, migrate_todo_to_session, save_todo
        from tools.todo_tool import TodoStore

        store = TodoStore()
        store.write([{"id": "1", "content": "Ship the feature", "status": "in_progress"}])
        save_todo("parent-sid", store)

        assert migrate_todo_to_session("parent-sid", "child-sid", reason="compression") is True
        child = load_todo("child-sid")
        assert child is not None and child.read()[0]["content"] == "Ship the feature"
        # Parent row removed so only the child is active.
        assert load_todo("parent-sid") is None

    def test_no_store_to_migrate_returns_false(self, hermes_home):
        from hermes_cli.tasks import migrate_todo_to_session

        assert migrate_todo_to_session("empty-parent", "child2") is False

    def test_does_not_clobber_existing_child_store(self, hermes_home):
        from hermes_cli.tasks import load_todo, migrate_todo_to_session, save_todo
        from tools.todo_tool import TodoStore

        store = TodoStore()
        store.write([{"id": "1", "content": "parent", "status": "pending"}])
        save_todo("p3", store)
        child = TodoStore()
        child.write([{"id": "9", "content": "child has own", "status": "pending"}])
        save_todo("c3", child)

        assert migrate_todo_to_session("p3", "c3") is False
        child = load_todo("c3")
        assert child is not None
        assert child.read()[0]["content"] == "child has own"

    def test_same_id_is_noop(self, hermes_home):
        from hermes_cli.tasks import migrate_todo_to_session, save_todo
        from tools.todo_tool import TodoStore

        save_todo("same", TodoStore())
        assert migrate_todo_to_session("same", "same") is False

    def test_empty_store_migration_drops_stale_row(self, hermes_home):
        from hermes_cli.tasks import load_todo, migrate_todo_to_session, save_todo
        from tools.todo_tool import TodoStore

        save_todo("empty-parent", TodoStore())
        assert migrate_todo_to_session("empty-parent", "child4") is False
        assert load_todo("empty-parent") is None

    def test_migrates_captures_too(self, hermes_home):
        from hermes_cli.tasks import load_todo, migrate_todo_to_session, save_todo
        from tools.todo_tool import TodoStore

        store = TodoStore()
        store.write([{"id": "1", "content": "busy", "status": "in_progress"}])
        store.capture_request("pending request")
        save_todo("p5", store)

        assert migrate_todo_to_session("p5", "c5") is True
        child = load_todo("c5")
        assert child is not None
        assert len(child.pending_captures()) == 1


class TestPersistTodoStoreHelper:
    def test_writes_through_for_agent(self, hermes_home):
        from hermes_cli.tasks import load_todo, persist_todo_store

        agent = _StubAgent(session_id="sess-a")
        assert agent._todo_store is not None
        agent._todo_store.write([{"id": "1", "content": "task", "status": "pending"}])

        persist_todo_store(agent)
        loaded = load_todo("sess-a")
        assert loaded is not None
        assert loaded.read()[0]["content"] == "task"

    def test_respects_persist_disabled(self, hermes_home):
        from hermes_cli.tasks import load_todo, persist_todo_store

        agent = _StubAgent(session_id="sess-fork")
        agent._persist_disabled = True
        assert agent._todo_store is not None
        agent._todo_store.write([{"id": "1", "content": "task", "status": "pending"}])

        persist_todo_store(agent)
        assert load_todo("sess-fork") is None

    def test_skips_agents_without_session(self, hermes_home):
        from hermes_cli.tasks import persist_todo_store

        agent = _StubAgent(session_id=None)
        persist_todo_store(agent)  # must not raise

    def test_skips_agents_without_store(self, hermes_home):
        from hermes_cli.tasks import persist_todo_store

        agent = _StubAgent(session_id="sess-x")
        agent._todo_store = None
        persist_todo_store(agent)  # must not raise


class TestMergeTodoStores:
    def test_advanced_status_wins(self, hermes_home):
        """Fix 3: a judge-finalized DB row (completed) must not be regressed
        by a stale in-memory store (closing)."""
        from hermes_cli.tasks import _merge_todo_stores, load_todo, save_todo
        from tools.todo_tool import TodoStore

        memory = TodoStore()
        memory.write([{"id": "1", "content": "task", "status": "closing"}])
        persisted = TodoStore()
        persisted.write([{"id": "1", "content": "task", "status": "completed"}])
        save_todo("sess-merge-1", persisted)

        merged = _merge_todo_stores(memory, persisted)
        assert merged.read()[0]["status"] == "completed"

    def test_credited_map_rows_are_unioned_across_the_merge(self, hermes_home):
        """A row the gate credited onto the persisted store and a row the
        agent's store already credited must both survive the write-through."""
        from hermes_cli.tasks import _merge_todo_stores
        from tools.todo_tool import TodoStore

        memory = TodoStore()
        memory.write([{"id": "1", "content": "task", "status": "in_progress"}])
        memory._rows_done = {"1": ["row a"]}
        persisted = TodoStore()
        persisted.write([{"id": "1", "content": "task", "status": "in_progress"}])
        persisted._rows_done = {"1": ["row b"], "2": ["row c"]}

        merged = _merge_todo_stores(memory, persisted)

        assert merged._rows_done == {"1": ["row a", "row b"], "2": ["row c"]}

    def test_malformed_credited_rows_are_ignored(self, hermes_home):
        """A ledger that is not a dict and a task entry that is not a list
        must not break the merge, and the valid entries must survive."""
        from hermes_cli.tasks import _merge_todo_stores
        from tools.todo_tool import TodoStore

        memory = TodoStore()
        memory.write([{"id": "1", "content": "task", "status": "in_progress"}])
        setattr(memory, "_rows_done", ["row a"])
        persisted = TodoStore()
        persisted.write([{"id": "1", "content": "task", "status": "in_progress"}])
        setattr(persisted, "_rows_done", {"1": ["row b"], "2": "row c"})

        merged = _merge_todo_stores(memory, persisted)

        assert merged._rows_done == {"1": ["row b"]}

    def test_seeded_references_survive_the_kept_memory_row(self, hermes_home):
        """A plan seed writes the plan and spec references into the stored row
        while the agent's copy predates them. The row the merge keeps must
        carry those references, or the task in force has no specification."""
        from hermes_cli.tasks import _merge_todo_stores
        from tools.todo_tool import TodoStore

        memory = TodoStore()
        memory.write([{"id": "1", "content": "task", "status": "in_progress"}])
        persisted = TodoStore()
        persisted.write(
            [
                {
                    "id": "1",
                    "content": "task",
                    "status": "in_progress",
                    "plan": "/plans/p/plan.md",
                    "spec": "/plans/p/task.md",
                }
            ]
        )

        merged = _merge_todo_stores(memory, persisted)
        row = merged.read()[0]
        assert row["status"] == "in_progress"
        assert row["plan"] == "/plans/p/plan.md"
        assert row["spec"] == "/plans/p/task.md"

    def test_reference_the_row_already_carries_is_not_overwritten(self, hermes_home):
        from hermes_cli.tasks import _merge_todo_stores
        from tools.todo_tool import TodoStore

        memory = TodoStore()
        memory.write(
            [{"id": "1", "content": "task", "status": "in_progress", "spec": "/plans/own.md"}]
        )
        persisted = TodoStore()
        persisted.write(
            [{"id": "1", "content": "task", "status": "in_progress", "spec": "/plans/stored.md"}]
        )

        merged = _merge_todo_stores(memory, persisted)
        assert merged.read()[0]["spec"] == "/plans/own.md"

    def test_memory_only_items_kept(self, hermes_home):
        from hermes_cli.tasks import _merge_todo_stores
        from tools.todo_tool import TodoStore

        memory = TodoStore()
        memory.write([{"id": "1", "content": "mem-new", "status": "in_progress"}])
        persisted = TodoStore()
        persisted.write(
            [
                {"id": "1", "content": "db-old", "status": "completed"},
                {"id": "2", "content": "db-only", "status": "completed"},
            ]
        )

        merged = _merge_todo_stores(memory, persisted)
        by_content = {i["content"]: i["status"] for i in merged.read()}
        # The shared id names a different row now: the list's row survives and
        # the stored row it displaced is not restored. A row the list does not
        # hold at all is still restored.
        assert by_content == {"mem-new": "in_progress", "db-only": "completed"}

    def test_renumbered_write_is_not_overwritten_by_replaced_rows(self, hermes_home):
        """A replace write renumbers rows 1..N, so a stored id can point at a
        different logical row. The list the write produced must survive."""
        from hermes_cli.tasks import _merge_todo_stores
        from tools.todo_tool import TodoStore

        memory = TodoStore()
        memory.write(
            [
                {"id": "1", "content": "scaffold", "status": "pending"},
                {"id": "2", "content": "sign-in", "status": "pending"},
                {"id": "3", "content": "container", "status": "cancelled"},
            ]
        )
        persisted = TodoStore()
        persisted.write(
            [
                {"id": "1", "content": "old bridge", "status": "cancelled"},
                {"id": "2", "content": "meta connect", "status": "in_progress"},
            ]
        )

        merged = _merge_todo_stores(memory, persisted)
        assert [i["content"] for i in merged.read()] == [
            "scaffold",
            "sign-in",
            "container",
        ]

    def test_persist_does_not_regress_db_finalization(self, hermes_home):
        """Fix 3 end-to-end: write-through with a stale in-memory store
        must preserve the DB's completed status and update the agent's
        store to the merged truth."""
        from hermes_cli.tasks import load_todo, persist_todo_store, save_todo
        from tools.todo_tool import TodoStore

        persisted = TodoStore()
        persisted.write([{"id": "1", "content": "task", "status": "completed"}])
        save_todo("sess-merge-2", persisted)

        agent = _StubAgent(session_id="sess-merge-2")
        assert agent._todo_store is not None
        agent._todo_store.write([{"id": "1", "content": "task", "status": "closing"}])

        persist_todo_store(agent)
        loaded = load_todo("sess-merge-2")
        assert loaded is not None
        assert loaded.read()[0]["status"] == "completed"
        # The agent's store now reflects the DB truth.
        assert agent._todo_store.read()[0]["status"] == "completed"

    def test_merge_preserves_pending_notices(self, hermes_home):
        """The merge reconciles items; it must not destroy the transitions the
        turn produced, or the turn-end drain finds nothing to emit."""
        from hermes_cli.tasks import _merge_todo_stores
        from tests.todo.map_helpers import MAP_ROW, one_row_spec
        from tools.todo_tool import TodoStore

        memory = TodoStore()
        memory.write([
            {
                "id": "1",
                "content": "task one",
                "status": "in_progress",
                "spec": one_row_spec("notice-one.md"),
            },
            {"id": "2", "content": "task two", "status": "pending"},
        ])
        memory.mark_work(rows=[MAP_ROW])
        pending = memory.pending_notices()
        assert [n["kind"] for n in pending] == ["completed"]

        persisted = TodoStore()
        persisted.write([{"id": "1", "content": "task one", "status": "in_progress"}])

        merged = _merge_todo_stores(memory, persisted)
        assert merged.pending_notices() == pending

    def test_persist_keeps_notices_for_the_turn_drain(self, hermes_home):
        """End-to-end: after a write-through the persisted row still carries
        the pending notices, so the gateway's turn-end drain can emit them."""
        from hermes_cli.tasks import load_todo, persist_todo_store, save_todo
        from tests.todo.map_helpers import MAP_ROW, one_row_spec
        from tools.todo_tool import TodoStore

        persisted = TodoStore()
        persisted.write([{"id": "1", "content": "task one", "status": "in_progress"}])
        save_todo("sess-notice-1", persisted)

        agent = _StubAgent(session_id="sess-notice-1")
        assert agent._todo_store is not None
        agent._todo_store.write([
            {
                "id": "1",
                "content": "task one",
                "status": "in_progress",
                "spec": one_row_spec("drain-one.md"),
            },
            {"id": "2", "content": "task two", "status": "pending"},
        ])
        agent._todo_store.mark_work(rows=[MAP_ROW])

        persist_todo_store(agent)

        loaded = load_todo("sess-notice-1")
        assert loaded is not None
        assert [n["kind"] for n in loaded.pending_notices()] == ["completed"]
