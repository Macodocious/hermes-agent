"""Persistent session task state — the todo store across sessions.

The in-memory TodoStore lives on the AIAgent and dies with it; the gateway
mints a fresh agent per message, so without persistence the task list
reverts to whatever the history scan can replay. This module persists the
store to SessionDB's ``state_meta`` table keyed by ``todo:<session_id>``
(mirroring ``goal:<session_id>`` in hermes_cli/goals.py) and carries it
across the compression boundary via ``migrate_todo_to_session``.

Design notes / invariants:

- The DB row is the source of truth; the history scan in
  ``AIAgent._hydrate_todo_store`` remains the legacy fallback for sessions
  with no row.
- Writes are best-effort and never raise: a broken DB must not wedge the
  agent's turn (mirrors goals.py).
- Migration copies to the child and removes the parent row so exactly one
  active todo row exists per logical conversation.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _meta_key(session_id: str) -> str:
    return f"todo:{session_id}"


_DB_CACHE: Dict[str, Any] = {}


def _get_session_db() -> Optional[Any]:
    """Return a SessionDB instance for the current HERMES_HOME.

    Mirrors hermes_cli/goals.py: cache one instance per hermes_home path so
    profile switches still pick up the right DB, and fail soft so tests and
    non-standard launchers can still use the helpers.
    """
    try:
        from hermes_constants import get_hermes_home
        from hermes_state import SessionDB

        home = str(get_hermes_home())
    except Exception as exc:  # pragma: no cover
        logger.debug("TaskState: SessionDB bootstrap failed (%s)", exc)
        return None

    cached = _DB_CACHE.get(home)
    if cached is not None:
        return cached
    try:
        db = SessionDB()
    except Exception as exc:  # pragma: no cover
        logger.debug("TaskState: SessionDB() raised (%s)", exc)
        return None
    _DB_CACHE[home] = db
    return db


def load_todo(session_id: str) -> Optional[Any]:
    """Load the persisted TodoStore for a session, or None if none exists."""
    if not session_id:
        return None
    db = _get_session_db()
    if db is None:
        return None
    try:
        raw = db.get_meta(_meta_key(session_id))
    except Exception as exc:
        logger.debug("TaskState: get_meta failed: %s", exc)
        return None
    if not raw:
        return None
    try:
        from tools.todo_tool import TodoStore

        return TodoStore.from_json(raw)
    except Exception as exc:
        logger.warning(
            "TaskState: could not parse stored todo for %s: %s", session_id, exc
        )
        return None


def save_todo(session_id: str, store: Any) -> None:
    """Persist a TodoStore to SessionDB. No-op if DB unavailable."""
    if not session_id:
        return
    db = _get_session_db()
    if db is None:
        return
    try:
        db.set_meta(_meta_key(session_id), store.to_json())
    except Exception as exc:
        logger.debug("TaskState: set_meta failed: %s", exc)


# Lifecycle advancement rank for the write-through merge (fix 3). A higher
# rank means the task is further along its lifecycle; when the persisted
# row and the in-memory store disagree, the more advanced status wins so a
# stale in-memory store can never regress a judge finalization.
_LIFECYCLE_RANK = {
    "pending": 0,
    "in_progress": 1,
    "paused": 1,
    "closing": 2,
    "completed": 3,
    "escalated": 3,
    "cancelled": 3,
}

TASK_REFERENCE_FIELDS = ("plan", "spec")


def _task_references_carried(row: dict, stored: dict) -> dict:
    """Fill in the plan and specification references ``stored`` carries.

    A plan seed writes its references into the stored list while the running
    agent's copy still predates them, and the status rule keeps the in-memory
    row, so without this the references are dropped and the task in force is
    left with no specification to be judged against. Content and status stay
    the in-memory row's own, and a reference the row already carries is never
    overwritten.
    """
    carried = dict(row)
    for field in TASK_REFERENCE_FIELDS:
        if str(carried.get(field) or "").strip():
            continue
        value = stored.get(field)
        if isinstance(value, str) and value.strip():
            carried[field] = value.strip()
    return carried


def _merge_todo_stores(memory: Any, persisted: Any) -> Any:
    """Merge a persisted store into an in-memory store, advanced status wins.

    The task-lifecycle judge finalizes the persisted row (closing →
    completed) without touching the agent's in-memory store, so a naive
    write-through clobbers the finalization. A persisted row joins an
    in-memory row only when both its id and its content match: a replace-mode
    write renumbers rows 1..N, so an id on its own can name a different
    logical row, and merging on id alone let a row the write had replaced
    overwrite the row now holding that id. A genuine match takes the more
    advanced status; items only in the DB are restored; items only in memory
    (fresh writes) are kept. Returns a new TodoStore; never mutates either
    input.
    """
    from tools.todo_tool import TodoStore

    memory_items = memory.read()
    persisted_items = persisted.read()
    persisted_by_id = {item["id"]: item for item in persisted_items}
    merged_items = []
    claimed_ids = set()
    for mem in memory_items:
        item_id = mem["id"]
        claimed_ids.add(item_id)
        per = persisted_by_id.get(item_id)
        if per is not None and per.get("content") == mem.get("content"):
            if _LIFECYCLE_RANK.get(per["status"], 0) > _LIFECYCLE_RANK.get(mem["status"], 0):
                merged_items.append(per)
                continue
            mem = _task_references_carried(mem, per)
        merged_items.append(mem)
    # Rows the list does not hold at all are still restored: a store rebuilt
    # from history, or a row another writer added, must survive. A stored row
    # whose content already appears under a different id is the same logical
    # row, and adding it would duplicate it.
    memory_content = {item.get("content") for item in memory_items}
    for per in persisted_items:
        if per["id"] in claimed_ids:
            continue
        if per.get("content") in memory_content:
            continue
        merged_items.append(per)
    merged = TodoStore()
    merged.write(merged_items, merge=False)
    # The merge reconciles ITEMS; it is not a lifecycle transition, so it must
    # neither create nor destroy a notice. `write` on a fresh store records a
    # start for the in-progress row, and the pending notices live only on the
    # in-memory store — carry them across so the turn-end drain still sees the
    # transitions this turn produced.
    merged.adopt_notices(memory.pending_notices())
    # The close checks ride beside the items, so they must cross the merge too:
    # otherwise the replace below forgets the work mark the executor just
    # recorded and forgives a second close in the same assistant message.
    merged._worked_id = memory._worked_id
    merged._last_close_request = memory._last_close_request
    merged._start_line_sent_id = memory._start_line_sent_id
    merged._map_snapshot = dict(memory._map_snapshot)
    merged._crossing = dict(memory._crossing)
    merged._crossing_reported = memory._crossing_reported
    merged._pullback_armed = memory._pullback_armed
    merged._lifecycle_line = memory._lifecycle_line
    # The credited-row ledger rides the items: a row the gate credited on the
    # persisted store and a row the agent's store already credited must both
    # survive, so the merge unions them per task.
    merged_rows_done: Dict[str, list] = {}
    for ledger in (
        getattr(memory, "_rows_done", {}),
        getattr(persisted, "_rows_done", {}),
    ):
        if not isinstance(ledger, dict):
            continue
        for task_id, rows in ledger.items():
            if not isinstance(rows, list):
                continue
            credited = merged_rows_done.setdefault(str(task_id), [])
            for row in rows:
                value = str(row)
                if value and value not in credited:
                    credited.append(value)
    merged._rows_done = merged_rows_done
    return merged


def persist_todo_store(agent: Any) -> None:
    """Write-through helper: persist an agent's in-memory todo store.

    Called by the todo execution paths after a mutating call. Respects
    ``_persist_disabled`` so background forks that share a session_id can
    never clobber the owner's row (the curator-takeover guard), and skips
    agents without a session id or store. Best-effort, never raises.

    Fix 3 (store divergence): before saving, the persisted row is merged
    into the in-memory store (advanced lifecycle status wins per item) so
    judge finalizations in the DB are never regressed by a stale in-memory
    store. The agent's store is replaced with the merged result so it acts
    on the DB truth.
    """
    if getattr(agent, "_persist_disabled", False):
        return
    session_id = getattr(agent, "session_id", None)
    store = getattr(agent, "_todo_store", None)
    if not session_id or store is None:
        return
    try:
        persisted = load_todo(session_id)
        if persisted is not None:
            merged = _merge_todo_stores(store, persisted)
            save_todo(session_id, merged)
            try:
                agent._todo_store = merged
            except Exception:
                pass
        else:
            save_todo(session_id, store)
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("TaskState: write-through failed: %s", exc)


def clear_todo(session_id: str) -> bool:
    """Delete the persisted todo row for a session.

    Returns True when a row was removed, False when there was nothing to
    remove or the DB was unavailable. Best-effort and never raises.
    """
    if not session_id:
        return False
    db = _get_session_db()
    if db is None:
        return False
    try:
        if db.get_meta(_meta_key(session_id)) is None:
            return False
        db.delete_meta(_meta_key(session_id))
        return True
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("TaskState: clear_todo failed: %s", exc)
        return False


def migrate_todo_to_session(
    old_session_id: str, new_session_id: str, *, reason: str = ""
) -> bool:
    """Carry a persisted todo store from a parent session to its continuation.

    Context compression rotates ``session_id`` to a fresh child session,
    but ``load_todo`` does a flat ``todo:<session_id>`` lookup with no
    parent-lineage walk — so an active task list silently dies at the
    compaction boundary (the same hazard goals.py documents for /goal).
    Copy the store onto the new session and remove the old row so exactly
    one active todo row exists per logical conversation.

    Returns True when a store was migrated, False when there was nothing
    to migrate or the DB was unavailable. Best-effort and never raises —
    a failure here must not block compression.
    """
    if not old_session_id or not new_session_id or old_session_id == new_session_id:
        return False
    try:
        store = load_todo(old_session_id)
        if store is None:
            return False
        if not store.has_items() and not store.pending_captures():
            # Nothing live to carry; drop the stale row instead of
            # persisting empty state on the child.
            clear_todo(old_session_id)
            return False
        # Don't clobber a store already set on the child (e.g. a resumed
        # lineage that re-established its own task list).
        if load_todo(new_session_id) is not None:
            return False
        save_todo(new_session_id, store)
        clear_todo(old_session_id)
        logger.debug(
            "TaskState: migrated todo %s -> %s (%s)",
            old_session_id, new_session_id, reason or "rotation",
        )
        return True
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("TaskState: todo migration failed: %s", exc)
        return False
