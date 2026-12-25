#!/usr/bin/env python3
"""
Todo Tool Module - Planning & Task Management

Provides an in-memory task list the agent uses to decompose complex tasks,
track progress, and maintain focus across long conversations. The state
lives on the AIAgent instance (one per session) and is re-injected into
the conversation after context compression events.

Design:
- Single `todo` tool: provide `todos` param to write, omit to read
- Every call returns the full current list
- No system prompt mutation, no tool response modification
- Behavioral guidance lives entirely in the tool schema description
"""

import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)


# Valid status values for todo items. The agent owns every state end to
# end: a task is pending, being worked (in_progress), held (paused),
# finished (completed), or set aside (cancelled). The judge-era holding
# states (closing/escalated) are gone with the judge.
VALID_STATUSES = {
    "pending", "in_progress", "paused", "completed", "cancelled",
}

# Lifecycle actions the agent can issue against a single task. Each action is
# a deterministic state transition enforced by TodoStore.transition; the model
# never writes lifecycle statuses directly through the todos list. ``begin``
# opens a task and ``complete`` closes it — there is no second key and no
# judge. ``cancel`` sets a task aside with a reason. ``pause``/``resume`` hold
# and re-open a task. Adding a task and editing its content are NOT actions:
# they ride the store's existing list-write path (merge by id), unchanged.
LIFECYCLE_ACTIONS = {"begin", "complete", "cancel", "pause", "resume"}

# The action that owns each lifecycle status a direct todos-list write must
# not change. A write that would set one of these statuses is refused, naming
# the action to use instead — it never redirects to a judge. ``cancelled`` is
# deliberately absent: a list write may set an item aside directly, while
# ``in_progress``/``paused``/``completed`` must go through their action so the
# single-current-task invariant and next-task activation stay mechanical.
LIFECYCLE_WRITE_ACTION = {
    "in_progress": "begin",
    "paused": "pause",
    "completed": "complete",
}

# Row format for the always-on "[Active task]" block. A task's external
# identity is its position in the sequence the user counts — the plan's tasks
# when the row belongs to a plan, the list itself when no plan is in play —
# rendered as "position/total". The store id is an internal address only: it is
# not a position a reader can follow (a replace-mode write renumbers it), and
# printing it here handed the model a second counter to quote back at the user
# ("task 4" for plan task 2), so the block no longer renders it.
TASK_BLOCK_ROW_TEMPLATE = "- [{label}] [{status}] {content}"
# A row outside every live plan's sequence is not counted at all. It renders
# without a label rather than borrowing a number from the list it happens to
# share with the plan.
TASK_BLOCK_UNCOUNTED_ROW_TEMPLATE = "- [{status}] {content}"

# A task's label: its 1-based position in the sequence it belongs to, over that
# sequence's size. One template so every surface agrees on the form. The
# separator is what tells a label from an id in a write payload.
TASK_LABEL_TEMPLATE = "{position}/{total}"
TASK_LABEL_SEPARATOR = "/"
# A refusal names a row it cannot label by its content instead of by an id; the
# content is capped because a task description can be a paragraph.
TASK_REF_CONTENT_MAX_CHARS = 60

# The specification document's Implementation Map table and the column whose
# backticked path is the file a task's work must touch. Read from the document
# on every check — a task edited mid-run governs immediately.
IMPLEMENTATION_MAP_HEADING = "## Implementation Map"
IMPLEMENTATION_MAP_LOCATION_COLUMN = "Location"
IMPLEMENTATION_MAP_UNIT_COLUMN = "Unit"


def implementation_map_locations(spec_path: str) -> Optional[List[str]]:
    """The file locations a specification document's Implementation Map names.

    The document is read from disk on every call, never cached on the row.
    Returns None when there is no specification path, the file cannot be read,
    or the document carries no Implementation Map table — the caller then keeps
    the pre-map credit rule.
    """
    if not spec_path:
        return None
    try:
        with open(spec_path, "r", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    inside = False
    column: Optional[int] = None
    locations: List[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped == IMPLEMENTATION_MAP_HEADING:
            inside, column = True, None
            continue
        if not inside:
            continue
        if stripped.startswith("## "):
            break
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if column is None:
            if IMPLEMENTATION_MAP_LOCATION_COLUMN in cells:
                column = cells.index(IMPLEMENTATION_MAP_LOCATION_COLUMN)
            continue
        if column >= len(cells):
            continue
        match = re.search(r"`([^`]+)`", cells[column])
        if match and match.group(1) not in locations:
            locations.append(match.group(1))
    if not locations:
        return None
    return locations


def implementation_map_rows(spec_path: str) -> Optional[List[str]]:
    """The row names a specification document's Implementation Map declares.

    Returns None when there is no specification path or it cannot be read, and
    an empty list when the document carries no readable map table.
    """
    if not spec_path:
        return None
    try:
        with open(spec_path, "r", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    inside = False
    column: Optional[int] = None
    rows: List[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped == IMPLEMENTATION_MAP_HEADING:
            inside, column = True, None
            continue
        if not inside:
            continue
        if stripped.startswith("## "):
            break
        if not stripped.startswith("|"):
            continue
        cells = [cell.strip() for cell in stripped.strip("|").split("|")]
        if column is None:
            if IMPLEMENTATION_MAP_UNIT_COLUMN in cells:
                column = cells.index(IMPLEMENTATION_MAP_UNIT_COLUMN)
            continue
        if column >= len(cells):
            continue
        name = cells[column].strip("`").strip()
        if name and not set(name) <= set("-: ") and name not in rows:
            rows.append(name)
    return rows


def read_specification_document(spec_path: str) -> str:
    """The row's specification document text, or a line naming the missing one.

    Read from disk each time a row becomes current — never cached on the row.
    """
    if not spec_path:
        return "Specification document missing: this task names no spec path."
    try:
        with open(spec_path, "r", encoding="utf-8") as handle:
            return handle.read()
    except OSError:
        return f"Specification document missing: {spec_path} is not readable."


def render_task_board(store: "TodoStore", items: List[Dict[str, Any]]) -> List[str]:
    """Render the always-on task block rows.

    One ``"- [label] [status] content"`` line per item, where the label is the
    task's position in the sequence the user counts (see
    ``TodoStore.task_label``). The status is the live store status. A row
    outside every plan's sequence renders without a label — it is not one of
    the tasks the user is counting.
    """
    rows = []
    for item in items:
        label = store.task_label(item.get("id", ""))
        template = (
            TASK_BLOCK_ROW_TEMPLATE if label else TASK_BLOCK_UNCOUNTED_ROW_TEMPLATE
        )
        rows.append(
            template.format(
                label=label,
                status=item.get("status", "?"),
                content=item.get("content", ""),
            )
        )
    return rows


def _frozen_position(notice: Dict[str, Any]):
    """The position frozen at commit, or None when this notice predates it.

    None means "ask the store", which only a notice queued by an older build
    can produce; every notice recorded now carries its own label.
    """
    if "in_plan" not in notice:
        return None
    if not notice.get("in_plan"):
        return 0, 0
    return int(notice.get("position") or 0), int(notice.get("total") or 0)


def format_notice(notice: Dict[str, Any], store: "TodoStore") -> str:
    """Render one store lifecycle notice as a user-facing line.

    The store is the sole producer of a lifecycle notification: it records a
    notice per start/complete/cancel transition, and the emitter delivers each
    through here. The gateway's task card and the CLI's spinner describe what a
    call is doing, not which transition it caused, so a lifecycle line is
    composed in one place. Plan completion is derived from the store once the
    plan's last task is terminal — the completion line then reports the plan,
    not a list position. The position form belongs to a plan's rows alone, on
    every lifecycle line: a row carrying no plan ref is not in a plan's
    sequence, so it keeps the plain form rather than being numbered against
    the whole list.
    Returns "" for an unknown notice kind.
    """
    kind = str(notice.get("kind") or "")
    content = str(notice.get("content") or "(no description)")
    if kind == NOTICE_STARTED:
        frozen = _frozen_position(notice)
        if frozen is not None:
            position, total = frozen
        else:
            try:
                from agent.task_manager import task_plan_ref, task_position

                # Numbering the whole list made the store's seed of the opening
                # message read as a plan task — "task 1 of 2" where the plan line
                # said "all 1" — so the position is emitted only where a plan ref
                # anchors it, and every other row keeps the plain form.
                if task_plan_ref(store, notice.get("id")):
                    position, total = task_position(store, notice.get("id"))
                else:
                    position, total = 0, 0
            except Exception:  # pragma: no cover - defensive
                position, total = 0, 0
        if position:
            return f"▶️ Working on task {position} of {total}: {content}"
        return f"▶️ Working on: {content}"
    if kind == NOTICE_CANCELLED:
        frozen = _frozen_position(notice)
        if frozen is not None:
            position, total = frozen
        else:
            try:
                from agent.task_manager import task_plan_ref, task_position

                # The position form belongs to a plan's rows alone, exactly as on
                # the start line: a row carrying no plan ref is not in a plan's
                # sequence, so it keeps the plain form rather than being numbered
                # against the whole list.
                if task_plan_ref(store, notice.get("id")):
                    position, total = task_position(store, notice.get("id"))
                else:
                    position, total = 0, 0
            except Exception:  # pragma: no cover - defensive
                position, total = 0, 0
        line = (
            f"🚫 Cancelled task {position} of {total}: {content}"
            if position
            else f"🚫 Cancelled: {content}"
        )
        reason = str(notice.get("reason") or "").strip()
        return f"{line}\n  reason: {reason}" if reason else line
    if kind == NOTICE_COMPLETED:
        plan_ref = str(notice.get("plan") or "").strip()
        frozen_complete = notice.get("plan_complete")
        if frozen_complete is None:
            # A notice queued by an older build carries no frozen decision;
            # derive it from the live store exactly as before.
            try:
                from agent.task_manager import (
                    plan_final_row_id,
                    plan_is_complete,
                    plan_task_total,
                )

                if (
                    plan_ref
                    and plan_is_complete(store, plan_ref)
                    and str(notice.get("id") or "").strip()
                    == plan_final_row_id(store, plan_ref)
                ):
                    return (
                        f"🏁 Plan complete: all {plan_task_total(store, plan_ref)} "
                        f"tasks done ({plan_ref})"
                    )
            except Exception:  # pragma: no cover - defensive
                pass
        elif frozen_complete:
            # The decision and the count were frozen at the close: a list
            # write, a merge, or a reload between the close and the turn's
            # end cannot rewrite the line the turn promised.
            return (
                f"🏁 Plan complete: all {int(notice.get('plan_total') or 0)} "
                f"tasks done ({plan_ref})"
            )
        # The position form belongs to a plan's rows alone, exactly as on
        # the start line: a row carrying no plan ref is not in a plan's
        # sequence, so it keeps the plain form rather than being numbered
        # against the whole list.
        frozen = _frozen_position(notice)
        if frozen is not None:
            position, total = frozen
        else:
            try:
                from agent.task_manager import task_plan_ref, task_position

                if task_plan_ref(store, notice.get("id")):
                    position, total = task_position(store, notice.get("id"))
                else:
                    position, total = 0, 0
            except Exception:  # pragma: no cover - defensive
                position, total = 0, 0
        if position:
            return f"✅ Task {position} of {total} complete: {content}"
        return f"✅ Task completed: {content}"
    return ""


# Allowed transitions per lifecycle action, keyed by the item's current
# status. Anything not listed is refused with an error. ``complete`` and
# ``cancel`` are the two terminal moves; ``pause``/``resume`` are the hold and
# re-open pair. Adding and content-editing are not actions — they ride the
# list-write path.
_LIFECYCLE_TRANSITIONS = {
    "begin": {"pending"},
    "pause": {"in_progress"},
    "resume": {"paused"},
    "complete": {"in_progress"},
    "cancel": {"pending", "in_progress"},
}

# Bounds on persisted todo state. The todo list is a planning aid the model
# re-reads after every context-compression event (see format_for_injection),
# so unbounded item content or count defeats the compression it rides through.
# These caps keep a single oversized item (whether authored by the model or
# replayed from caller-supplied history on the API server) from inflating the
# re-injection block. Generous relative to real plans — a todo item is a short
# task description, and active lists are a handful of items, not hundreds.
MAX_TODO_CONTENT_CHARS = 4000
MAX_TODO_ITEMS = 256
# Upper bound on a single todo tool-result payload accepted during history
# hydration. The gateway/API server replays caller-supplied conversation
# history to rebuild the store, so an oversized forged result is dropped
# before it is parsed and re-injected (see AIAgent._hydrate_todo_store).
MAX_TODO_RESULT_CHARS = 512_000
_TRUNCATION_MARKER = "… [truncated]"

# Bounds on the captured-request candidate buffer (P3). The buffer is
# re-injected every turn alongside the active list, so it is bounded the
# same way as the item list: a handful of candidates, content capped at the
# same limit as todo items.
MAX_CAPTURED_REQUESTS = 8
# Lifecycle states for a captured request candidate. "captured" awaits
# disposition; "merged"/"addressed"/"rejected" are archived outcomes.
CAPTURE_STATUSES = {"captured", "merged", "addressed", "rejected"}
# Provenance tag for user-sourced items (P4). Agent-authored items carry no
# source key (backward compatible); user-sourced items are tagged and
# protected from silent replacement.
USER_SOURCE = "user"

# Lifecycle transition notices the store records for the emitter to drain.
# The gateway and CLI read and clear these after a turn, so a task's
# start/completion/cancellation reaches the user deterministically — the
# store owns the transitions, so the store owns the notices (no judge
# verdict, no verdict-finalized id).
NOTICE_STARTED = "started"
NOTICE_COMPLETED = "completed"
NOTICE_CANCELLED = "cancelled"
# Bounded: the emitter drains every turn, so the cap only bites when notices
# are never emitted (e.g. a headless run); keep the most recent so the newest
# transition is never lost. A held line is exempt: the cap drops the oldest
# line that is not held, so the line the turn promised still ships.
MAX_TODO_NOTICES = 32
# The notice a status change produces, and the rank that orders notices
# within one commit. A start is recorded at the first call under the row, not
# at the transition, so ``in_progress`` is absent here; statuses absent here
# (pending, paused, in_progress) produce no notice.
_NOTICE_FOR_STATUS = {
    "completed": NOTICE_COMPLETED,
    "cancelled": NOTICE_CANCELLED,
}
_NOTICE_RANK = {NOTICE_COMPLETED: 0, NOTICE_CANCELLED: 0}
# Rows that are still to be worked or are being worked. The head is the first
# of these, and it is the only row allowed to be in_progress: the list is a
# sequence, so nothing after the head may start while the head is open.
_OPEN_STATUSES = frozenset({"pending", "in_progress", "paused"})
# Terminal rows. A completion never promotes one, and never looks past the
# first non-terminal row to find something else to start.
_CLOSED_STATUSES = frozenset({"completed", "cancelled"})

# The write-plan plugin signs an authorized plan by appending this marker to
# the plan document. The lifecycle reads it to tell authoring (before the
# marker) from execution (after it): only an authorized plan confines work.
_EXECUTED_MARK_PREFIX = "# ── EXECUTED"


def _plan_doc_is_executed(plan_doc: str) -> bool:
    """True when the plan document carries the write-plan executed marker.

    An unreadable or missing document reads as not executed, so the gate stays
    open while the plan is still being written.
    """
    try:
        with open(plan_doc, "r", encoding="utf-8", errors="replace") as handle:
            return any(line.startswith(_EXECUTED_MARK_PREFIX) for line in handle)
    except OSError:
        return False

# ---------------------------------------------------------------------------
# User-message scaffold stripping (P5)
#
# The gateway prepends structural scaffolding to inbound user messages:
# the Discord triggering-message envelope, reply-to pointers, and
# (optionally) message timestamps. That scaffolding is routing metadata for
# the model, not task content — when it is stored verbatim as a seeded task
# or a captured request it pollutes the todo list and /task output (the
# "[Triggering message id: ...]" rows).
#
# System notes and goal-loop continuations are NOT stripped here: they are
# exclusion markers. The seed/capture callers check the stripped text
# against the excluded prefixes and skip the message entirely, so the
# markers must survive stripping to be seen.
#
# Stripping is structural and leading-only: each pattern is matched at the
# very start of the text (after any already-stripped prefixes), so genuine
# user content that merely contains a similar phrase mid-message is never
# touched. The sender-name prefix ("[Mac] ...") is only removed when it
# directly follows a stripped header line, because a bare "[Mac] ..." at the
# start of a message is the user's own text on platforms that do not add
# sender prefixes.
# ---------------------------------------------------------------------------

# Discord: "[Triggering message id: `123` — use as `message_id` for
# reply/react/pin via the discord tools.]" (gateway/run.py).
_TRIGGERING_MESSAGE_ID_RE = re.compile(
    r"^\[Triggering message id: `[^`]+`[^\]]*\]\s*"
)
# Reply pointers: "[Replying to: \"...\"]" and
# "[Replying to your previous message: \"...\"]" (gateway/run.py).
_REPLY_TO_RE = re.compile(r"^\[Replying to(?: your previous message)?: \"[^\"]*\"\]\s*")
# Optional gateway message timestamps: "[Wed 2026-08-13 09:15:00 UTC]"
# and the older "[2026-08-13T09:15:00+00:00]" format
# (gateway/message_timestamps.py).
_TIMESTAMP_RE = re.compile(
    r"^\[(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) \d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} [^\]]+\]\s*"
)
_ISO_TIMESTAMP_RE = re.compile(r"^\[\d{4}-\d{2}-\d{2}T[^\]]+\]\s*")
# Sender-name prefix ("[Mac] ...") — only stripped when it follows a header.
_SENDER_PREFIX_RE = re.compile(r"^\[[^\]]+\]\s*")

_HEADER_STRIP_PATTERNS = (
    _TRIGGERING_MESSAGE_ID_RE,
    _REPLY_TO_RE,
    _TIMESTAMP_RE,
    _ISO_TIMESTAMP_RE,
)


def strip_user_scaffold(text: Any) -> str:
    """Strip leading gateway scaffolding from a user message.

    Removes, in order: the Discord triggering-message envelope, reply-to
    pointers, and message timestamps. A sender-name prefix (``[Name]``) is
    removed only when it directly follows one of those headers. System notes
    and goal-loop continuations are left intact — they are exclusion markers
    the callers check before storing content. Returns the stripped text;
    non-string input is stringified first.
    """
    text = str(text or "")
    stripped_header = False
    changed = True
    while changed:
        changed = False
        for pattern in _HEADER_STRIP_PATTERNS:
            match = pattern.match(text)
            if match:
                text = text[match.end():]
                stripped_header = True
                changed = True
    if stripped_header:
        sender_match = _SENDER_PREFIX_RE.match(text)
        if sender_match:
            text = text[sender_match.end():]
    return text.strip()


class TodoStore:
    """
    In-memory todo list. One instance per AIAgent (one per session).

    Items are ordered -- list position is priority. Each item has:
      - id: sequential integer identifier (store-assigned, 1..N in list order)
      - content: task description
      - status: pending | in_progress | completed | cancelled
    """

    def __init__(self):
        self._items: List[Dict[str, str]] = []
        self._rows_done: Dict[str, List[str]] = {}
        # Persistent candidate buffer for new-request capture (P3). Each
        # entry: {id, content, source: "user", status, captured_at}. Bounded
        # to MAX_CAPTURED_REQUESTS; disposition is the model's explicit,
        # recorded action (see disposition_captures).
        self._captures: List[Dict[str, str]] = []
        self._next_capture_id = 1
        # True while the only item is the deterministic seed of the opening
        # user message (P5). The model has not yet authored the plan; the
        # per-turn block nudges it to rename the seed into a concise title
        # on the first todo write. Any model write clears the flag.
        self._seeded = False
        # Pending user-facing lifecycle notices — one per start/complete/
        # cancel transition, drained by the emitter (see drain_notices). The
        # store records them because the store owns the transition.
        self._notices: List[Dict[str, Any]] = []
        # Serializes every mutation and the notice append that follows it.
        # Multi-call assistant messages run their tool calls on a thread pool
        # (agent/tool_executor.py), so two todo calls can reach this store at
        # once. The lock is what makes queue order equal commit order; it is
        # not an optimization. Re-entrant because transition() commits from
        # inside the same critical section it mutates in.
        self._lock = threading.RLock()
        # Work-under-row mark (P7): the id of the row that has seen at least
        # one non-todo call since it became current. Only one row is current
        # at a time, so one id is the whole record; it lives beside the items
        # rather than on a row, so no model write can set it.
        self._worked_id = ""
        # Request id of the last successful close (P7): the executor hands the
        # assistant message's request id in with each todo call, so a second
        # complete inside the same message is refused.
        self._last_close_request = ""
        # The row whose start line has already gone out (P8). The start line
        # is recorded at the first non-todo call under a current row, not at
        # the transition that made it current, so the store must remember
        # which tenure has already spoken. Cleared at every tenure boundary —
        # begin, resume, a promotion, and a close — and carried through the
        # write-through merge and the JSON round-trip beside ``_worked_id``.
        self._start_line_sent_id = ""
        # Per-tenure pacing count: non-todo calls since the current row became
        # current, beside ``_worked_id`` so no model write can set it, reset at
        # the same tenure boundaries.
        self._work_count = 0
        # Per-tenure snapshot of the files the current row's Implementation Map
        # names: path -> [size, mtime_ns], or None for a file that was absent
        # when the row became current. A change to one of them while the row is
        # current is what credits the row as worked on.
        self._map_snapshot: Dict[str, Any] = {}
        # The crossing seen under the current row: {"path", "owner_id"}.
        self._crossing: Dict[str, str] = {}
        # The crossing location already named in a tool result for this
        # tenure, and whether the turn-end pull-back already fired for it.
        self._crossing_reported = ""
        self._pullback_armed = False
        # The last lifecycle line sent to the agent for this tenure, so the
        # same reading is not repeated on every tool result.
        self._lifecycle_line = ""

    def seed_from_user_message(self, text: Any, origin: str = "") -> Optional[Dict[str, str]]:
        """Seed an empty store with the user's opening message (P5).

        Stores the scaffold-stripped text as the seeded user-sourced task
        (born ``pending`` — the lifecycle begins with an explicit ``begin``
        transition) and marks the store as seeded so the per-turn block can
        nudge the model to rename it. ``origin`` is the triggering message
        id captured before the scaffold strip — it anchors the inline-plan
        window for the post-close review (a plan/proposal lives in the
        conversation, not a file). Returns the seeded item, or None when
        the text is empty after stripping or the store already has items.
        """
        with self._lock:
            if self.has_items():
                return None
            content = strip_user_scaffold(text)
            if not content:
                return None
            self._seeded = True
            item = {"id": "1", "content": self._cap_content(content), "status": "pending", "source": USER_SOURCE}
            if origin:
                item["origin"] = origin
            self._items = [item]
            return self._items[0].copy()

    def _seeded_row_id(self) -> str:
        if not self._seeded:
            return ""
        open_rows = [item for item in self._items if item["status"] in _OPEN_STATUSES]
        if len(open_rows) != 1:
            return ""
        return str(open_rows[0].get("id", ""))

    def write(self, todos: List[Dict[str, Any]], merge: bool = False) -> List[Dict[str, str]]:
        """
        Write todos. Returns the full current list after writing.

        Args:
            todos: list of {id, content, status} dicts
            merge: if False, replace the entire list. If True, update
                   existing items by id and append new ones.
        """
        with self._lock:
            return self._write_locked(todos, merge=merge)

    def _write_locked(self, todos: List[Dict[str, Any]], merge: bool) -> List[Dict[str, str]]:
        """``write`` under the store lock: mutate, derive, commit."""
        before = self._snapshot()
        seeded_id = self._seeded_row_id()
        applied = False
        if not merge:
            # Replace mode: new list entirely. User-sourced active items are
            # append-only (P4): a replace may mark them (complete/cancel) but
            # never silently drop them, so any active user item missing from
            # the new list is re-appended at the tail.
            incoming = [self._validate(t) for t in self._dedupe_by_id(todos)]
            incoming = self._one_row_per_task(incoming)
            if seeded_id and incoming:
                incoming[0]["id"] = seeded_id
                seeded_id = ""
                applied = True
            incoming_ids = {item["id"] for item in incoming}
            for item in self._items:
                if (
                    item.get("source") == USER_SOURCE
                    and item["status"] in {"pending", "in_progress"}
                    and item["id"] not in incoming_ids
                ):
                    incoming.append(item)
            self._items = incoming
        else:
            # Merge mode: update existing items by id, append new ones
            existing = {item["id"]: item for item in self._items}
            for t in self._dedupe_by_id(todos):
                # A row may be named by its label (what the block renders) or by
                # its id (what persistence and the plan seeder speak).
                reference = str(t.get("id") or t.get("label") or "").strip()
                item_id = self.resolve_item_id(reference)
                if not item_id:
                    if TASK_LABEL_SEPARATOR in reference:
                        # A label that names no row must not become a new row:
                        # the caller meant an existing task and got it wrong.
                        continue
                    if seeded_id:
                        item_id = seeded_id
                        seeded_id = ""
                    else:
                        item_id = reference  # a new row's own id
                elif item_id == seeded_id:
                    seeded_id = ""

                if item_id in existing:
                    applied = True
                    # Update only the fields the LLM actually provided
                    if "content" in t and t["content"]:
                        existing[item_id]["content"] = self._cap_content(str(t["content"]).strip())
                    if "status" in t and t["status"]:
                        status = str(t["status"]).strip().lower()
                        if status in VALID_STATUSES:
                            existing[item_id]["status"] = status
                    # The plan and spec references are model-authorable (see
                    # _validate), so a merge update carries them too. The plan's
                    # first task adopts the row the store seeded from the user's
                    # opening message by gaining these references, and a merge
                    # that dropped them would leave the adopted row unbound.
                    for reference in ("plan", "spec"):
                        if isinstance(t.get(reference), str) and str(t[reference]).strip():
                            existing[item_id][reference] = str(t[reference]).strip()
                else:
                    holder = self._row_holding_task(self._items, t)
                    if holder is not None:
                        # The same task, named under an id the store does not
                        # hold. Appending it put one task in the list twice, and
                        # the model had no way to clear the copy but to cancel it
                        # with a reason — a user-visible line per duplicate. Keep
                        # the row that is there and take only what it lacks.
                        row = existing.get(holder)
                        if row is not None:
                            for reference in ("plan", "spec"):
                                value = t.get(reference)
                                if (
                                    isinstance(value, str)
                                    and value.strip()
                                    and not str(row.get(reference) or "").strip()
                                ):
                                    row[reference] = value.strip()
                        continue
                    # New item -- validate fully, assign the next sequential
                    # id (merge mode keeps existing ids stable so merge-by-id
                    # stays safe), append to end
                    validated = self._validate(t)
                    validated["id"] = self._next_item_id()
                    existing[validated["id"]] = validated
                    self._items.append(validated)
                    applied = True
            # Rebuild _items preserving order for existing items
            seen = set()
            rebuilt = []
            for item in self._items:
                current = existing.get(item["id"], item)
                if current["id"] not in seen:
                    rebuilt.append(current)
                    seen.add(current["id"])
            self._items = rebuilt
        # Bound total item count so a replayed/oversized list can't grow the
        # re-injection block without limit. Keep the highest-priority head
        # (list order is priority).
        if len(self._items) > MAX_TODO_ITEMS:
            self._items = self._items[:MAX_TODO_ITEMS]
        # Enforce the single-current-task invariant (see
        # _enforce_invariants). The started task (if any) is the one that
        # stays current. Replace mode then renumbers to sequential ids;
        # merge mode keeps existing ids stable (merge-by-id stays safe).
        started_id = self._started_id(before)
        self._enforce_invariants(started_id=started_id)
        if started_id is not None:
            # A list write that starts the head row opens a fresh tenure: the
            # start line is recorded at the first call under it, not here.
            self._start_line_sent_id = ""
            self._work_count = 0
        if not merge:
            self._renumber_items(self._items)
        if applied:
            self._seeded = False
        self._commit(before)
        return self.read()

    def read(self) -> List[Dict[str, str]]:
        """Return a copy of the current list."""
        return [item.copy() for item in self._items]

    def current_card(self) -> Optional[Dict[str, Any]]:
        """The one task the model may see: name, position, and spec path.

        The begun task is the card; with nothing begun, the head open row is,
        because that is the row the agent must begin. None when nothing is
        left to work.
        """
        with self._lock:
            item = next(
                (i for i in self._items if i["status"] == "in_progress"), None
            )
            if item is None:
                item = next(
                    (i for i in self._items if i["status"] in _OPEN_STATUSES),
                    None,
                )
            if item is None:
                return None
            return {
                "id": item["id"],
                "task": self.task_label(item["id"]),
                "content": item["content"],
                "status": item["status"],
                "spec": str(item.get("spec") or ""),
            }

    def has_items(self) -> bool:
        """Check if there are any items in the list."""
        return bool(self._items)

    def has_startable(self) -> bool:
        """Whether any row can still be worked: anything not closed.

        ``has_items()`` stays true for the rest of a session once a row
        completes, so a caller asking whether the lifecycle still has something
        to demand of the agent must ask this instead. A list of finished rows
        is not a live lifecycle, and the empty-case reminder must not speak
        against one.
        """
        return any(
            item.get("status") not in _CLOSED_STATUSES for item in self._items
        )

    def _sequence_for(self, item: Dict[str, Any]) -> List[Dict[str, str]]:
        """The ordered rows this item is counted against, or ``[]`` for none.

        The user counts one sequence. A row carrying a plan reference belongs
        to that plan's rows. A row carrying none belongs to the plain list —
        but only while no row carries a plan reference: once a plan is in play,
        a row outside it is not part of what the user is counting, so it gets no
        position rather than borrowing one from the list it shares with the
        plan. This is the same rule the lifecycle notices have always used.
        """
        ref = str(item.get("plan") or "").strip()
        if ref:
            return [
                row
                for row in self._items
                if str(row.get("plan") or "").strip() == ref
            ]
        if any(str(row.get("plan") or "").strip() for row in self._items):
            return []
        return list(self._items)

    def task_label(self, item_id: Any) -> str:
        """The task's one external identity: ``"position/total"``, or ``""``.

        Position is the row's place in the sequence it is counted against (see
        ``_sequence_for``), never its id: replace-mode writes renumber ids, and
        a second counter is what let the agent report plan task 2 as "task 4".
        Returns ``""`` when the row is absent or outside every live plan's
        sequence, so a caller renders it uncounted rather than inventing a
        number for it.
        """
        with self._lock:
            target = str(item_id or "").strip()
            if not target:
                return ""
            item = next(
                (row for row in self._items if str(row.get("id", "")) == target),
                None,
            )
            if item is None:
                return ""
            sequence = self._sequence_for(item)
            for position, row in enumerate(sequence, start=1):
                if str(row.get("id", "")) == target:
                    return TASK_LABEL_TEMPLATE.format(
                        position=position, total=len(sequence)
                    )
            return ""

    def _task_ref(self, item: Dict[str, Any]) -> str:
        """How a refusal names a row: its label, or its quoted content.

        A refusal is read by the user as often as by the model, so it names the
        row the way the block does. A row with no label has no task number to
        give, so it is named by what it says.
        """
        label = self.task_label(item.get("id", ""))
        if label:
            return f"task {label}"
        content = str(item.get("content") or "")
        if len(content) > TASK_REF_CONTENT_MAX_CHARS:
            content = content[:TASK_REF_CONTENT_MAX_CHARS].rstrip() + "…"
        return f'"{content}"'

    def resolve_item_id(self, value: Any) -> str:
        """The store id named by ``value``, which may be an id or a label.

        The block renders labels, so a model addresses a row by the label it
        reads there. An exact id still resolves first — persistence, the plan
        seeder and internal callers speak ids. A label that names no row, or
        more than one (two plans can each hold a position 2), resolves to
        nothing so the caller refuses instead of guessing a row.
        """
        with self._lock:
            raw = str(value or "").strip()
            if not raw:
                return ""
            if any(str(row.get("id", "")) == raw for row in self._items):
                return raw
            matches = [
                str(row.get("id", ""))
                for row in self._items
                if self.task_label(row.get("id", "")) == raw
            ]
            return matches[0] if len(matches) == 1 else ""

    def apply_labels(self, todos: List[Any]) -> List[Any]:
        """Map a write payload's ``label`` onto the row id it names.

        The block shows labels, not ids, so editing or starting an existing row
        names it by the label the model read. Resolving here keeps the store's
        write path keyed by id, which is the address the store owns. Entries
        without a label pass through untouched.
        """
        resolved: List[Any] = []
        for entry in todos:
            if not isinstance(entry, dict):
                resolved.append(entry)
                continue
            label = str(entry.get("label") or "").strip()
            if not label:
                resolved.append(entry)
                continue
            copy = {key: val for key, val in entry.items() if key != "label"}
            copy["id"] = self.resolve_item_id(label)
            resolved.append(copy)
        return resolved

    def unmatched_label(self, todos: List[Any]) -> str:
        for entry in todos:
            if not isinstance(entry, dict):
                continue
            label = str(entry.get("label") or "").strip()
            if label and not self.resolve_item_id(label):
                return label
        return ""

    def _enforce_invariants(self, started_id: Optional[str] = None) -> None:
        """Enforce the single-current-task invariant.

        At most one item may be ``in_progress``.
        The kept item is the task this write started (``started_id``,
        derived from the before/after state by ``_started_id``) when it is
        present and ``in_progress``; otherwise the first ``in_progress``
        in list order (list order is priority). Any others demote to
        ``pending``. This makes two ``[>]`` rows impossible at the data
        layer regardless of what the model writes, and makes a task
        switch via merge keep the newly started task current.

        Renumbering is NOT part of this method: replace-mode writes and
        the load path renumber (see _renumber_items); merge-mode writes
        keep existing ids stable so merge-by-id stays safe.
        """
        current_id = started_id
        if current_id is not None:
            current = next(
                (item for item in self._items if item["id"] == current_id),
                None,
            )
            if current is None or current["status"] != "in_progress":
                current_id = None  # Started item not current in the new list
        if current_id is None:
            current = next(
                (item for item in self._items if item["status"] == "in_progress"),
                None,
            )
        for item in self._items:
            if item["status"] == "in_progress" and item is not current:
                item["status"] = "pending"

    @classmethod
    def _renumber_items(cls, items: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Renumber a list of validated items to sequential ids (1..N)."""
        for index, item in enumerate(items, start=1):
            item["id"] = str(index)
        return items

    def _next_item_id(self) -> str:
        """Next sequential id for merge-mode new items (max existing + 1)."""
        numeric_ids = [int(item["id"]) for item in self._items if item["id"].isdigit()]
        return str(max(numeric_ids, default=0) + 1)

    def _snapshot(self) -> List[Dict[str, str]]:
        """The ordered state a commit diffs against.

        Captured before a mutation and compared with the list afterwards, so
        the notices describe what actually changed rather than what the
        caller said it intended.
        """
        return [
            {
                "id": str(item.get("id", "")),
                "status": str(item.get("status", "")),
                "content": str(item.get("content", "")),
                "reason": str(item.get("reason", "")),
                "plan": str(item.get("plan", "")),
            }
            for item in self._items
        ]

    def _started_id(self, before: List[Dict[str, str]]) -> Optional[str]:
        """The first row this mutation moved into ``in_progress``.

        Replaces the request-inspecting start detector: the invariant keeps
        the row the state change actually started, not the row the payload
        claimed to start.
        """
        previous = {row["id"]: row for row in before}
        for item in self._items:
            if item.get("status") != "in_progress":
                continue
            prior = previous.get(str(item.get("id", "")))
            if prior is not None and prior["status"] == "in_progress":
                continue
            return str(item.get("id", ""))
        return None

    def _commit(self, before: List[Dict[str, str]]) -> None:
        """Append the notices for the transitions between ``before`` and now.

        Called inside the caller's critical section, so append order is commit
        order. Notices are ordered by list position; a transition records only
        a completion or a cancellation, so there is no cause to sort ahead of
        anything.

        A start is not recorded here: the row becoming current is not the
        work starting, so the start line is recorded by ``mark_work`` at the
        first non-``todo`` call under the row. A completion whose close leaves
        no successor is the turn's final completion, and its line is held
        until the turn ends.
        """
        previous = {row["id"]: row for row in before}
        transitions: List[Any] = []
        for position, item in enumerate(self._items, start=1):
            item_id = str(item.get("id", ""))
            content = str(item.get("content", ""))
            prior = previous.get(item_id)
            if prior is None or prior["content"] != content:
                # Replace mode renumbers ids 1..N, so an id can point at a
                # different logical row than it did before. Match on content
                # before treating the status change as real, or every renumber
                # would announce a start.
                prior = next(
                    (row for row in before if row["content"] == content), prior
                )
            prior_status = prior["status"] if prior else ""
            status = str(item.get("status", ""))
            if status == prior_status:
                continue
            kind = _NOTICE_FOR_STATUS.get(status)
            if kind is None:
                continue
            transitions.append(
                (_NOTICE_RANK.get(kind, 2), position, kind, item, prior_status)
            )
        transitions.sort(key=lambda entry: (entry[0], entry[1]))
        for _rank, position, kind, item, prior_status in transitions:
            self._record_notice(
                kind,
                item,
                from_status=prior_status,
                to_status=str(item.get("status", "")),
            )

    def transition(
        self, action: str, item_id: Any, reason: str = "", request_id: str = ""
    ) -> Dict[str, Any]:
        """Apply a lifecycle action to one task.

        The deterministic state machine the agent owns end to end:

        - ``begin``    pending     -> in_progress
        - ``pause``    in_progress -> paused
        - ``resume``   paused      -> in_progress
        - ``complete`` in_progress -> completed  (the next open row is
          promoted to in_progress in the same commit; its start line is
          recorded at the first call under it)
        - ``cancel``   pending | in_progress -> cancelled  (requires a reason,
          stored on the row and rendered beneath the struck-through item)

        ``begin`` and ``resume`` — the two doors into ``in_progress`` — are
        refused while any earlier row is still open: the in-progress row is
        always the earliest open row, so the list advances in order. A
        ``complete`` likewise closes only the head, and promotes the next row
        that is neither completed nor cancelled — a paused successor becomes
        current rather than being stranded. It also requires work under the
        row (a non-``todo`` call made while the row was current) and one close
        per assistant message, so a list cannot be ticked off in one batch.
        Anything not listed is refused with an error dict.

        Returns ``{"ok": True, "item": {...}}`` on success or
        ``{"ok": False, "error": "..."}`` on refusal. Never raises.
        """
        with self._lock:
            before = self._snapshot()
            result = self._transition_locked(action, item_id, reason, request_id)
            if result.get("ok"):
                self._commit(before)
            return result

    def _earlier_open(self, item_id: str) -> Optional[Dict[str, Any]]:
        """The first row before ``item_id`` that is still open.

        This is the invariant in one function: the in-progress row is always
        the earliest open row, so no later row may start, resume, or close
        while something in front of it is unfinished.
        """
        for other in self._items:
            if other["id"] == item_id:
                return None
            if other["status"] in _OPEN_STATUSES:
                return other
        return None

    def _transition_locked(
        self, action: str, item_id: Any, reason: str, request_id: str = ""
    ) -> Dict[str, Any]:
        """``transition`` under the store lock: validate, mutate, return."""
        action = str(action or "").strip().lower()
        requested = str(item_id or "").strip()
        item_id = self.resolve_item_id(requested)
        if action not in LIFECYCLE_ACTIONS:
            return {"ok": False, "error": f"unknown lifecycle action: {action}"}
        item = next((i for i in self._items if i["id"] == item_id), None)
        if item is None:
            return {"ok": False, "error": f"no task with id or label {requested}"}
        if action == "begin" and item["status"] == "in_progress":
            # Already current: the promotion on the previous task's
            # ``complete`` began it. Idempotent, so the agent's own ``begin``
            # is not refused for a task the store already started, and no
            # second start notice is recorded.
            return {"ok": True, "item": item.copy(), "unchanged": True}
        allowed = _LIFECYCLE_TRANSITIONS.get(action, set())
        if item["status"] not in allowed:
            return {
                "ok": False,
                "error": (
                    f"cannot {action} {self._task_ref(item)} in status "
                    f"'{item['status']}' (allowed from: {sorted(allowed) or 'none'})"
                ),
            }
        if action in ("begin", "resume"):
            earlier = self._earlier_open(item_id)
            if earlier is not None:
                return {
                    "ok": False,
                    "error": (
                        f"cannot {action} {self._task_ref(item)}: "
                        f"{self._task_ref(earlier)} is still open "
                        f"('{earlier['status']}') — complete it, cancel it with "
                        f"a reason, or move {self._task_ref(item)} above it"
                    ),
                }
            # One task executes at a time: another in_progress task is the
            # one being worked. Refuse, naming it, before mutating.
            for other in self._items:
                if other is not item and other["status"] == "in_progress":
                    return {
                        "ok": False,
                        "error": (
                            f"cannot {action} {self._task_ref(item)}: "
                            f"{self._task_ref(other)} is still in_progress — "
                            "complete or cancel it first"
                        ),
                    }
            item["status"] = "in_progress"
            self._worked_id = ""
            self._work_count = 0
            # Every entry into work speaks here, inside the transition that
            # performed it: the start line describes this call, not a later
            # one. A resumed task therefore carries a second start line.
            self._start_line_sent_id = str(item["id"])
            self._open_tenure(item)
            self._record_notice(
                NOTICE_STARTED,
                item,
                from_status="pending" if action == "begin" else "paused",
                to_status="in_progress",
            )
            return {"ok": True, "item": item.copy()}
        if action == "pause":
            item["status"] = "paused"
            return {"ok": True, "item": item.copy()}
        if action == "cancel":
            # The reason is what renders beneath the struck-through item;
            # a reasonless cancel would leave the user with a bare strike.
            reason = str(reason or "").strip()
            if not reason:
                return {
                    "ok": False,
                    "error": (
                        f"cannot cancel {self._task_ref(item)}: a reason is required "
                        "(it renders beneath the cancelled item)"
                    ),
                }
            was_current = item["status"] == "in_progress"
            item["status"] = "cancelled"
            item["reason"] = self._cap_content(reason)
            if was_current:
                # Cancelling the current task is a terminal move like
                # completing it: the task's tenure ends here. The next task
                # starts only by the agent's own begin.
                self._start_line_sent_id = ""
                self._work_count = 0
            return {"ok": True, "item": item.copy()}
        # action == "complete": only the head may close, and its successor —
        # the next row that is neither completed nor cancelled — becomes
        # current in the same commit. Selecting "the first pending row
        # anywhere" instead made a completion jump backwards over a paused
        # row and stranded it; the successor rule has no such case.
        earlier = self._earlier_open(item_id)
        if earlier is not None:
            return {
                "ok": False,
                "error": (
                    f"cannot complete {self._task_ref(item)}: "
                    f"{self._task_ref(earlier)} is "
                    f"still open ('{earlier['status']}') — complete it, cancel "
                    f"it with a reason, or move {self._task_ref(item)} above it"
                ),
            }
        # A close the lifecycle did not see happen is refused. The row must
        # carry work, and a message may close one task: those two checks are
        # what spread the completion notices along the work instead of letting
        # a list be ticked off in one batch at the end.
        spec_path = str(item.get("spec") or "")
        if spec_path:
            map_rows = implementation_map_rows(spec_path)
            if not map_rows:
                return {
                    "ok": False,
                    "error": (
                        f"cannot complete {self._task_ref(item)}: its "
                        f"Implementation Map has no readable rows"
                    ),
                }
            credited = set(self._rows_done.get(item_id, []))
            missing = [row for row in map_rows if row not in credited]
            if missing:
                return {
                    "ok": False,
                    "error": (
                        f"cannot complete {self._task_ref(item)}: map rows still "
                        f"uncredited: {', '.join(missing)}"
                    ),
                }
        if self._worked_id != item_id:
            return {
                "ok": False,
                "error": (
                    f"cannot complete {self._task_ref(item)}: no work under it "
                    f"— make a call other than todo while it is current, or "
                    f"cancel it with a reason"
                ),
            }
        request_id = str(request_id or "").strip()
        if request_id and request_id == self._last_close_request:
            return {
                "ok": False,
                "error": (
                    f"cannot complete {self._task_ref(item)}: a task was already "
                    f"closed in this message — tick each task in its own step"
                ),
            }
        item["status"] = "completed"
        self._last_close_request = request_id
        self._worked_id = ""
        self._start_line_sent_id = ""
        self._work_count = 0
        self._map_snapshot = {}
        self._crossing = {}
        self._crossing_reported = ""
        self._pullback_armed = False
        self._lifecycle_line = ""
        self._promote_successor(item)
        return {"ok": True, "item": item.copy()}

    def _promote_successor(self, item: Dict[str, Any]) -> None:
        """Make the next open row current — the successor rule, in one place.

        A successor is the next row after ``item`` that is neither completed
        nor cancelled: a paused row becomes current rather than being
        stranded, and a closed row is skipped. The list is a sequence, so
        there is at most one candidate.
        """
        position = self._items.index(item)
        nxt = next(
            (
                other
                for other in self._items[position + 1:]
                if other["status"] not in _CLOSED_STATUSES
            ),
            None,
        )
        if nxt is not None:
            nxt["status"] = "in_progress"
            # A promoted row starts a fresh tenure: work done under the row
            # that just closed is not work under this one, and its start line
            # has not gone out yet.
            self._worked_id = ""
            self._start_line_sent_id = ""
            self._work_count = 0
            self._open_tenure(nxt)

    @staticmethod
    def file_stamp(path: str) -> Optional[List[int]]:
        """A file's size and modification time now, or None when it is absent."""
        try:
            stat = os.stat(path)
        except (OSError, ValueError):
            return None
        return [int(stat.st_size), int(stat.st_mtime_ns)]

    def _location_paths(self, item: Dict[str, Any]) -> Optional[List[str]]:
        """The locations the row's Implementation Map names, read from its
        specification document on every call."""
        return implementation_map_locations(str(item.get("spec") or ""))

    def _open_tenure(self, item: Dict[str, Any]) -> None:
        """Snapshot the locations the newly current row's map names."""
        locations = self._location_paths(item)
        self._map_snapshot = (
            {path: self.file_stamp(path) for path in locations} if locations else {}
        )
        self._crossing = {}
        self._crossing_reported = ""
        self._pullback_armed = False
        self._lifecycle_line = ""

    def _owner_of_location(self, changed_path: str) -> Optional[Dict[str, Any]]:
        """The row whose Implementation Map names ``changed_path``."""
        target = os.path.realpath(changed_path)
        for other in self._items:
            locations = self._location_paths(other)
            if not locations:
                continue
            if any(os.path.realpath(location) == target for location in locations):
                return other
        return None

    def mark_work(self, changed_path: str = "", rows=None) -> bool:
        """Record that a non-todo call ran under the current row.

        Called by the executor after every tool call. Records nothing when no
        row is current; the mark is what a close is checked against.

        A row of the current task's Implementation Map is credited only from
        the rows the user picked on an approval prompt. Without a
        specification document the pre-map rule stands: any non-todo call
        credits the row. When the map's last row is credited the task
        completes and the next row is promoted.
        """
        with self._lock:
            current = next(
                (i for i in self._items if i["status"] == "in_progress"), None
            )
            if current is None:
                return False
            self._work_count += 1
            spec_path = str(current.get("spec") or "")
            if not spec_path:
                self._worked_id = str(current["id"])
                return False
            map_rows = implementation_map_rows(spec_path)
            if not map_rows:
                return False
            picked = [str(row) for row in (rows or []) if str(row) in map_rows]
            if not picked:
                return False
            done = self._rows_done.setdefault(str(current["id"]), [])
            for row in picked:
                if row not in done:
                    done.append(row)
            self._worked_id = str(current["id"])
            if set(map_rows) <= set(done):
                self.transition("complete", current["id"], "")
            return False

    def containment_refusal(self) -> str:
        """The refusal for a non-todo call under a pending head row.

        Empty when the call may run: a task is already in progress, or the head
        row's plan is still being written. Before the executed mark the agent
        is still authoring the plan's specifications, so a pending row must not
        block it. A row with no plan is a user task and is confined like any
        other: work cannot start before ``begin``.
        """
        with self._lock:
            if any(i["status"] == "in_progress" for i in self._items):
                return ""
            pending = next(
                (i for i in self._items if i["status"] == "pending"), None
            )
            if pending is None:
                return ""
            plan_doc = str(pending.get("plan") or "")
            if plan_doc and not _plan_doc_is_executed(plan_doc):
                return ""
            return (
                f"Refused: {self._task_ref(pending)} has not begun. "
                "Call todo with action='begin' on it before any other tool."
            )

    def work_count(self) -> int:
        """Non-todo calls recorded under the current tenure (pacing line)."""
        with self._lock:
            return self._work_count

    def map_progress(self) -> Optional[tuple]:
        """(changed, total) of the current row's mapped locations, or None."""
        with self._lock:
            current = next(
                (i for i in self._items if i["status"] == "in_progress"), None
            )
            if current is None:
                return None
            locations = self._location_paths(current)
            if locations is None:
                return None
            changed = sum(
                1
                for path in locations
                if self.file_stamp(path) != self._map_snapshot.get(path)
            )
            return changed, len(locations)

    def take_crossing(self) -> Optional[Dict[str, str]]:
        """The crossing recorded under the current row, returned once per location."""
        with self._lock:
            if not self._crossing:
                return None
            key = f"{self._crossing.get('path', '')}|{self._crossing.get('owner_id', '')}"
            if self._crossing_reported == key:
                return None
            self._crossing_reported = key
            return dict(self._crossing)

    def current_crossing(self) -> Optional[Dict[str, str]]:
        """The crossing recorded under the current row, without consuming it."""
        with self._lock:
            return dict(self._crossing) if self._crossing else None

    def claim_pullback(self) -> bool:
        """True the first time the turn-end pull-back fires for this tenure."""
        with self._lock:
            if self._pullback_armed:
                return False
            self._pullback_armed = True
            return True

    def send_lifecycle_line(self, text: str) -> bool:
        """True when ``text`` differs from the last line sent for this tenure."""
        with self._lock:
            if text == self._lifecycle_line:
                return False
            self._lifecycle_line = text
            return True

    def _record_notice(
        self,
        kind: str,
        item: Dict[str, Any],
        *,
        from_status: str = "",
        to_status: str = "",
        held: bool = False,
    ) -> None:
        """Record a user-facing lifecycle notice for the emitter to drain.

        The label is frozen here, at commit: the row's position, the plan's
        total, and the status pair are what the transition meant when it
        happened. Rendering reads these instead of the live list, so a
        replace-mode write or a merge that renumbers rows afterwards cannot
        make the line describe a different row.

        A completion also freezes whether its close completed the plan and the
        count the plan-complete line reads. A held line is rendered at the
        turn's end, after the close, so the decision must be the one the close
        made — not one derived from a list that may have changed since.

        Numbering is plan-scoped, matching what the renderer has always
        printed: a row carrying no plan ref is not in a plan's sequence, so it
        carries no position.

        Bounded to MAX_TODO_NOTICES. A held line survives the cap: when the
        queue is full the store drops the oldest line that is not held, so the
        line the turn promised still ships. Every drop is logged with its
        count.
        """
        ref = str(item.get("plan", "")).strip()
        position, total = 0, 0
        plan_complete = False
        plan_total = 0
        if ref:
            plan_rows = [
                row
                for row in self._items
                if str(row.get("plan", "")).strip() == ref
            ]
            plan_total = len(plan_rows)
            for offset, row in enumerate(plan_rows, start=1):
                if str(row.get("id", "")) == str(item.get("id", "")):
                    position, total = offset, len(plan_rows)
                    break
            if kind == NOTICE_COMPLETED:
                plan_complete = (
                    bool(plan_rows)
                    and all(
                        row["status"] in _CLOSED_STATUSES for row in plan_rows
                    )
                    and any(
                        row["status"] == "completed" for row in plan_rows
                    )
                    and str(plan_rows[-1].get("id", ""))
                    == str(item.get("id", ""))
                )
        self._notices.append({
            "kind": kind,
            "id": str(item.get("id", "")),
            "content": str(item.get("content", "")),
            "reason": str(item.get("reason", "")),
            "plan": str(item.get("plan", "")),
            "position": position,
            "total": total,
            "from": str(from_status),
            "to": str(to_status),
            "in_plan": bool(ref),
            "held": bool(held),
            "plan_complete": plan_complete,
            "plan_total": plan_total,
        })
        self._trim_notices()

    def _trim_notices(self) -> None:
        """Bound the notice queue, sparing held lines.

        A held line is the turn's promised completion; when the queue is full
        the oldest line that is not held is dropped instead. When every queued
        line is held, the newest line is the one that cannot be kept. Every
        drop is logged with its count.
        """
        if len(self._notices) <= MAX_TODO_NOTICES:
            return
        dropped = 0
        for _ in range(len(self._notices) - MAX_TODO_NOTICES):
            index = next(
                (
                    offset
                    for offset, notice in enumerate(self._notices)
                    if not notice.get("held")
                ),
                None,
            )
            if index is None:
                self._notices.pop()
            else:
                self._notices.pop(index)
            dropped += 1
        # A dropped line is a transition the user never sees. The cap only
        # bites when nothing is draining, so say so rather than lose it.
        logger.warning(
            "todo: dropped %d lifecycle notice(s) at the %d cap",
            dropped,
            MAX_TODO_NOTICES,
        )

    def drain_notices(
        self,
        count: Optional[int] = None,
        delivered: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """Return the pending lifecycle notices and clear them.

        The caller emits them to the user; clearing here guarantees a
        transition is never reported twice. ``count`` clears only that many
        from the head, so an emitter that could not hand a line over leaves
        the rest queued for the next drain instead of destroying them.

        ``delivered`` removes exactly the notices the emitter handed over, by
        identity. A held line sits in the queue while the lines behind it are
        delivered, so the delivered set is not a head prefix and a count would
        remove the wrong rows.
        """
        with self._lock:
            if delivered is not None:
                removed = {id(notice) for notice in delivered}
                self._notices = [
                    notice
                    for notice in self._notices
                    if id(notice) not in removed
                ]
                return list(delivered)
            if count is None:
                notices = self._notices
                self._notices = []
                return notices
            count = max(0, count)
            notices = self._notices[:count]
            del self._notices[:count]
            return notices

    def release_held_notices(self) -> None:
        """Clear the hold on every queued notice so the turn-end drain ships it.

        The turn finalizer calls this after the loop, on the normal and
        interrupted paths: a held line is the turn's last completion, and it
        ships when the turn ends whether or not the response was delivered.
        """
        with self._lock:
            for notice in self._notices:
                notice["held"] = False

    def pending_notices(self) -> List[Dict[str, Any]]:
        """The undrained lifecycle notices, without clearing them.

        Read-only counterpart to ``drain_notices`` for callers that must
        preserve the queue — the write-through merge reconciles items and is
        not a transition, so it must neither create nor destroy a notice.
        """
        with self._lock:
            return list(self._notices)

    def adopt_notices(self, notices: List[Dict[str, Any]]) -> None:
        """Replace the pending notices with ``notices``.

        The write-through merge rebuilds a store from items alone, so the
        pending transitions must be carried across explicitly or the turn-end
        drain finds nothing to emit.
        """
        with self._lock:
            self._notices = list(notices)

    def format_for_injection(self) -> Optional[str]:
        """Render the current task's card for post-compression injection.

        The card is the model's only view of the list: one task, its position,
        and its specification path. Other tasks' titles and content stay out
        of it — a completed row is still another task's content. Returns None
        when no task is left to work.
        """
        card = self.current_card()
        if card is None:
            return None
        position = f"[{card['task']}] " if card["task"] else ""
        lines = [
            "[Your active task was preserved across context compression]",
            f"- {position}{card['content']} ({card['status']})",
        ]
        if card["spec"]:
            lines.append(f"  spec: {card['spec']}")
        return "\n".join(lines)

    def format_for_turn(self) -> Optional[str]:
        """Render the per-turn task block merged into the user turn (P2/P3).

        The block carries the current task's card and nothing else: the model
        sees one task, its position, and its specification path. Other tasks'
        titles and content never appear, and captured requests still ride
        along because they are not task rows. Returns None when there is
        nothing to show.
        """
        card = self.current_card()
        pending_captures = self.pending_captures()
        if card is None and not pending_captures:
            return None

        lines = ["[Active task]"]
        if card is not None:
            position = f"[{card['task']}] " if card["task"] else ""
            lines.append(f"- {position}{card['content']} ({card['status']})")
            if card["spec"]:
                lines.append(f"  spec: {card['spec']}")
        if self._seeded and card is not None and len(
            [i for i in self._items if i["status"] in _OPEN_STATUSES]
        ) == 1:
            lines.append(
                "Rename the seeded task above into a concise title on your "
                "first todo write (the seed is the user's opening message)."
            )
        if pending_captures:
            lines.append("[Captured requests]")
            for capture in pending_captures:
                lines.append(f"- [ ] {capture['content']} (captured)")
            lines.append(
                "Disposition each captured request: merge into your plan, "
                "mark addressed, or reject."
            )
        return "\n".join(lines)

    def capture_request(self, content: str) -> Optional[Dict[str, str]]:
        """Capture a user turn as a candidate request (P3, deterministic tier).

        Structural capture only — no natural-language parsing. The model
        dispositions the candidate later via ``disposition_captures``; junk
        is rejected explicitly, never filtered here. Returns the capture
        entry, or None for empty content.
        """
        content = strip_user_scaffold(content)
        if not content:
            return None
        capture = {
            "id": str(self._next_capture_id),
            "content": self._cap_content(content),
            "source": USER_SOURCE,
            "status": "captured",
            "captured_at": datetime.now(timezone.utc).isoformat(),
        }
        self._next_capture_id += 1
        self._captures.append(capture)
        # Bound the buffer: keep the most recent candidates, dropping the
        # oldest first (archived entries included — the audit trail is the
        # DB row, which persists the same bounded buffer).
        if len(self._captures) > MAX_CAPTURED_REQUESTS:
            self._captures = self._captures[-MAX_CAPTURED_REQUESTS:]
        return capture

    def pending_captures(self) -> List[Dict[str, str]]:
        """Candidates still awaiting disposition."""
        return [c for c in self._captures if c["status"] == "captured"]

    def disposition_captures(
        self, dispositions: Any
    ) -> List[Dict[str, str]]:
        """Record explicit dispositions for captured candidates (P3).

        Accepts a mapping ``{capture_id: status}`` or a list of
        ``{"id": ..., "status": ...}`` dicts. Only known capture ids and
        valid lifecycle statuses are applied; everything else is ignored so
        a malformed model payload cannot corrupt the buffer. Returns the
        still-pending captures after the update.
        """
        if isinstance(dispositions, dict):
            pairs = dispositions.items()
        elif isinstance(dispositions, list):
            pairs = [
                (str(d.get("id", "")).strip(), str(d.get("status", "")).strip().lower())
                for d in dispositions
                if isinstance(d, dict)
            ]
        else:
            return self.pending_captures()

        by_id = {c["id"]: c for c in self._captures}
        for capture_id, status in pairs:
            capture = by_id.get(capture_id)
            if capture is not None and status in CAPTURE_STATUSES:
                capture["status"] = status
        return self.pending_captures()

    def to_json(self) -> str:
        """Serialize the full store state for persistence (P1)."""
        return json.dumps(
            {
                "items": self._items,
                "captures": self._captures,
                "notices": self._notices,
                "next_capture_id": self._next_capture_id,
                "seeded": self._seeded,
                "worked_id": self._worked_id,
                "rows_done": self._rows_done,
                "last_close_request": self._last_close_request,
                "start_line_sent_id": self._start_line_sent_id,
                "work_count": self._work_count,
                "map_snapshot": self._map_snapshot,
                "crossing": self._crossing,
                "crossing_reported": self._crossing_reported,
                "pullback_armed": self._pullback_armed,
                "lifecycle_line": self._lifecycle_line,
            },
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, raw: str) -> "TodoStore":
        """Restore a store from ``to_json`` output (P1).

        Raises ValueError on malformed input so callers can fall back to
        the history-scan path (mirrors ``GoalState.from_json``). Items are
        re-validated through the same pipeline as writes; capture entries
        are normalized defensively and invalid ones dropped.
        """
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("todo state must be a JSON object")
        items = data.get("items")
        if not isinstance(items, list):
            raise ValueError("todo state 'items' must be a list")

        store = cls()
        store._items = [store._validate(t) for t in items]
        # Heal polluted persisted state on load: enforce the same
        # single-current-task invariant and renumber to sequential ids.
        store._enforce_invariants()
        store._renumber_items(store._items)
        # Restore the seeded flag (P5). Old persisted state without the key
        # defaults to False, so pre-existing sessions never render the nudge.
        store._seeded = bool(data.get("seeded", False))
        # The work mark, the last close's request id, and the start-line mark
        # ride beside the items: a reload must not hand back a row that can be
        # ticked without work, a message that already closed a task and could
        # close another, or a row whose start line would be announced twice.
        store._worked_id = str(data.get("worked_id", "") or "").strip()
        raw_rows_done = data.get("rows_done")
        if isinstance(raw_rows_done, dict):
            store._rows_done = {
                str(task_id): [str(row) for row in rows if str(row)]
                for task_id, rows in raw_rows_done.items()
                if isinstance(rows, list)
            }
        store._last_close_request = str(
            data.get("last_close_request", "") or ""
        ).strip()
        store._start_line_sent_id = str(
            data.get("start_line_sent_id", "") or ""
        ).strip()
        # The pacing count rides beside the marks so a reload keeps counting
        # the same tenure; older state without the key starts at zero, and a
        # non-integer value is read as zero rather than breaking the reload.
        raw_count = data.get("work_count", 0)
        store._work_count = raw_count if isinstance(raw_count, int) else 0
        # The map snapshot and the crossing ride beside the marks so a reload
        # keeps comparing the same tenure's files; a malformed entry is dropped
        # to absent rather than breaking the reload.
        snapshot = data.get("map_snapshot")
        if isinstance(snapshot, dict):
            store._map_snapshot = {
                str(path): (
                    [int(stamp[0]), int(stamp[1])]
                    if isinstance(stamp, (list, tuple))
                    and len(stamp) == 2
                    and all(isinstance(value, int) for value in stamp)
                    else None
                )
                for path, stamp in snapshot.items()
            }
        crossing = data.get("crossing")
        if isinstance(crossing, dict) and crossing.get("owner_id"):
            store._crossing = {
                "path": str(crossing.get("path") or ""),
                "owner_id": str(crossing.get("owner_id") or ""),
            }
        store._lifecycle_line = str(data.get("lifecycle_line") or "")
        reported = data.get("crossing_reported", "")
        store._crossing_reported = reported if isinstance(reported, str) else ""
        store._pullback_armed = bool(data.get("pullback_armed", False))

        # Restore pending lifecycle notices (defensive): only well-formed
        # entries survive, so a replayed store cannot inject a bogus notice.
        # Every field the renderer reads is restored — a held line is rendered
        # after a reload, and a dropped position or frozen plan decision would
        # make it describe a different row.
        notices = data.get("notices")
        if isinstance(notices, list):
            for n in notices:
                if not isinstance(n, dict):
                    continue
                kind = str(n.get("kind", "")).strip()
                if kind not in (NOTICE_STARTED, NOTICE_COMPLETED, NOTICE_CANCELLED):
                    continue
                notice = {
                    "kind": kind,
                    "id": str(n.get("id", "")).strip(),
                    "content": store._cap_content(str(n.get("content", "")).strip()),
                    "reason": store._cap_content(str(n.get("reason", "")).strip()),
                    "plan": str(n.get("plan", "")).strip(),
                    "from": str(n.get("from", "")).strip(),
                    "to": str(n.get("to", "")).strip(),
                    "held": bool(n.get("held", False)),
                }
                if "in_plan" in n:
                    notice["in_plan"] = bool(n.get("in_plan"))
                    notice["position"] = int(n.get("position") or 0)
                    notice["total"] = int(n.get("total") or 0)
                if "plan_complete" in n:
                    notice["plan_complete"] = bool(n.get("plan_complete"))
                    notice["plan_total"] = int(n.get("plan_total") or 0)
                store._notices.append(notice)
            store._trim_notices()

        captures = data.get("captures")
        if isinstance(captures, list):
            for c in captures:
                if not isinstance(c, dict):
                    continue
                capture_id = str(c.get("id", "")).strip()
                content = str(c.get("content", "")).strip()
                if not capture_id or not content:
                    continue
                status = str(c.get("status", "captured")).strip().lower()
                if status not in CAPTURE_STATUSES:
                    status = "captured"
                store._captures.append({
                    "id": capture_id,
                    "content": store._cap_content(content),
                    "source": USER_SOURCE,
                    "status": status,
                    "captured_at": str(c.get("captured_at", "")).strip(),
                })

        # Never reuse a capture id that already exists in the restored
        # buffer; the parsed counter wins only when it is strictly larger.
        # Legacy persisted ids may carry the old "c" prefix (pre-inline
        # scheme); strip it so the counter stays numeric.
        max_existing = 0
        for c in store._captures:
            try:
                max_existing = max(max_existing, int(c["id"].lstrip("c")) or 0)
            except ValueError:
                continue
        parsed_counter = data.get("next_capture_id")
        try:
            parsed_counter = int(parsed_counter) if parsed_counter is not None else 0
        except (TypeError, ValueError):
            parsed_counter = 0
        store._next_capture_id = max(parsed_counter, max_existing + 1)
        return store

    @staticmethod
    def _cap_content(content: str) -> str:
        """Truncate oversized todo content to MAX_TODO_CONTENT_CHARS.

        A single huge item would otherwise inflate the post-compression
        re-injection block (format_for_injection) without bound. Keep the
        head — the actionable part of a task description — plus a marker.
        """
        if len(content) > MAX_TODO_CONTENT_CHARS:
            keep = MAX_TODO_CONTENT_CHARS - len(_TRUNCATION_MARKER)
            return content[:keep] + _TRUNCATION_MARKER
        return content

    @staticmethod
    def _validate(item: Dict[str, Any]) -> Dict[str, str]:
        """
        Validate and normalize a todo item.

        Ensures required fields exist and status is valid.
        Returns a clean dict with only {id, content, status}.
        """
        if not isinstance(item, dict):
            return {"id": "?", "content": "(invalid item)", "status": "pending"}

        item_id = str(item.get("id", "")).strip()
        if not item_id:
            item_id = "?"

        content = str(item.get("content", "")).strip()
        if not content:
            content = "(no description)"
        else:
            content = TodoStore._cap_content(strip_user_scaffold(content))

        status = str(item.get("status", "pending")).strip().lower()
        if status not in VALID_STATUSES:
            status = "pending"

        validated = {"id": item_id, "content": content, "status": status}
        # Provenance (P4): only the user tag is recognized; agent-authored
        # items stay untagged for backward compatibility.
        if str(item.get("source", "")).strip().lower() == USER_SOURCE:
            validated["source"] = USER_SOURCE
        # Review lineage (P6): the post-close review spawns fix tasks with
        # source=review and a review_of parent id. Both survive validation
        # so the lineage depth cap and the fix-task lookup work; the tag
        # is code-owned (task_manager), never model-authorable.
        if str(item.get("source", "")).strip().lower() == "review":
            validated["source"] = "review"
            if str(item.get("review_of", "")).strip():
                validated["review_of"] = str(item["review_of"]).strip()
        # Review metadata (P6): the explicit plan reference and the
        # seed-captured origin message id survive validation so the
        # post-close review can resolve the plan half of its packet.
        # origin is seed-owned — the model can never set it via writes;
        # only an explicit plan ref is model-authorable.
        if isinstance(item.get("plan"), str) and str(item["plan"]).strip():
            validated["plan"] = str(item["plan"]).strip()
        # The spec reference survives validation alongside the plan ref for
        # the same reason the plan ref exists: the post-close probe binds the
        # approved spec into its intent prompt. A single plan path cannot
        # name which spec — the spec artifact is <plan>-<spec>.md — so the
        # spec ref is carried explicitly rather than derived.
        if isinstance(item.get("spec"), str) and str(item["spec"]).strip():
            validated["spec"] = str(item["spec"]).strip()
        origin = str(item.get("origin", "")).strip()
        if origin:
            validated["origin"] = origin
        # A cancelled item's reason survives validation (and therefore a
        # store reload) so the strikethrough keeps its explanation.
        if str(item.get("reason", "")).strip():
            validated["reason"] = TodoStore._cap_content(str(item["reason"]).strip())
        return validated

    @staticmethod
    def _dedupe_by_id(todos: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Collapse duplicate ids, keeping the last occurrence in its position.

        A row carrying no id is a new row, not a duplicate of another one:
        keying every id-less row to a single placeholder collapsed a whole
        list written without ids into its last row (session
        20261027_165657_87243318, message 615174 — twelve rows in, one row
        out). Each id-less row therefore gets its own key.
        """
        last_index: Dict[str, int] = {}
        for i, item in enumerate(todos):
            if not isinstance(item, dict):
                # Non-dict items get a synthetic key so _validate can handle them
                last_index[f"__invalid_{i}"] = i
                continue
            item_id = str(item.get("id", "")).strip() or f"__new_{i}"
            last_index[item_id] = i
        return [todos[i] for i in sorted(last_index.values())]

    @classmethod
    def _row_holding_task(cls, items: List[Dict[str, Any]], incoming: Dict[str, Any]) -> Optional[str]:
        """The id of a live row that already holds ``incoming``'s task, or None.

        A task's identity is the plan and specification pair when both rows
        carry one — the plan seeder and the post-close review speak that pair —
        and the content otherwise, which is also the case where only one side
        carries the pair. A row in a terminal status is not a candidate: work
        that finished or was set aside may be created again on purpose.
        """
        plan = str(incoming.get("plan") or "").strip()
        spec = str(incoming.get("spec") or "").strip()
        content = cls._cap_content(str(incoming.get("content") or "").strip())
        for item in items:
            if str(item.get("status") or "") not in _OPEN_STATUSES:
                continue
            item_plan = str(item.get("plan") or "").strip()
            item_spec = str(item.get("spec") or "").strip()
            if plan and spec and item_plan and item_spec:
                if item_plan == plan and item_spec == spec:
                    return str(item.get("id") or "")
                continue
            if str(item.get("content") or "") == content:
                return str(item.get("id") or "")
        return None

    @classmethod
    def _one_row_per_task(cls, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Drop the copies that follow the first row of the same task.

        A row ``_validate`` could not read is a placeholder, not a task: two
        unreadable entries are two entries the caller sent, so they are kept
        as they are rather than folded into one.
        """
        kept: List[Dict[str, Any]] = []
        for item in items:
            if str(item.get("id") or "") == "?" or cls._row_holding_task(kept, item) is None:
                kept.append(item)
        return kept


def _lifecycle_write_violation(todos: List[Any], store: "TodoStore") -> Optional[str]:
    """Return an error message if a write would change a lifecycle status.

    Task state is driven through the ``action`` parameter; a direct status
    write through the todos list bypasses the transition table — an
    ``in_progress`` write silences the single-current-task invariant, and a
    ``completed`` write skips the mechanical next-task activation. Any write
    that would CHANGE one of those lifecycle statuses is refused, naming the
    action to use instead (never a judge). No-op echoes of the current state
    are allowed so replace-mode list maintenance keeps working.

    The one exception is the explicit head-row start: a write that sets the
    head open row to ``in_progress`` makes that row current, and only that
    row, and only while nothing else is current. The start line is still
    recorded at the first call under the row, not by this write.

    ``completed`` is refused for agent-authored items only — user-sourced
    items (P4) stay markable directly, since the user owns their own tasks.
    A ``cancelled`` write is allowed: setting an item aside is not a state the
    invariant or activation depends on.
    """
    rows = store.read()
    current = {item["id"]: item for item in rows}
    head_open_id = next(
        (item["id"] for item in rows if item["status"] in _OPEN_STATUSES),
        "",
    )
    current_in_progress = next(
        (item["id"] for item in rows if item["status"] == "in_progress"),
        "",
    )
    for t in todos:
        if not isinstance(t, dict):
            continue
        item_id = str(t.get("id", "")).strip()
        status = str(t.get("status", "")).strip().lower()
        if not status:
            continue
        prev = current.get(item_id)
        if prev is not None and prev["status"] == status:
            continue  # no-op echo of current state — never a transition
        action = LIFECYCLE_WRITE_ACTION.get(status)
        if action is None:
            continue  # not an action-owned lifecycle status — the write is allowed
        if (
            status == "in_progress"
            and item_id == head_open_id
            and not current_in_progress
        ):
            continue  # the explicit head-row start
        if (
            status == "completed"
            and prev is not None
            and prev.get("source") == USER_SOURCE
        ):
            continue  # the user marks their own task done
        target = current.get(item_id)
        named = store._task_ref(target) if target is not None else (item_id or "(new)")
        return (
            f"cannot write status '{status}' for {named} through the todos list "
            f"— use action={action} to change a task's lifecycle status"
        )
    return None


def todo_tool(
    todos: Optional[List[Dict[str, Any]]] = None,
    merge: bool = False,
    store: Optional[TodoStore] = None,
    dispositions: Any = None,
    action: Optional[str] = None,
    item_id: Any = None,
    reason: Optional[str] = None,
    request_id: str = "",
) -> str:
    """
    Single entry point for the todo tool. Reads or writes depending on params.

    Args:
        todos: if provided, write these items. If None, read current list.
        merge: if True, update by id. If False (default), replace entire list.
        store: the TodoStore instance from the AIAgent.
        dispositions: optional mapping/list of captured-request dispositions
            (P3). Applied after any write so a single call can both update
            the plan and disposition captured requests.
        action: lifecycle action (begin|complete|cancel|pause|resume)
            applied to the task named by item_id. Mutually exclusive
            with todos; when both are provided the lifecycle action wins
            and the write is ignored. ``cancel`` requires a reason.
        item_id: id of the task the lifecycle action targets.
        reason: why the task is cancelled. Required by ``cancel`` (the
            reason is shown beneath the cancelled item); ignored by other
            actions.
        request_id: the assistant message's request id, handed in by the
            executor. A close records it, so a second close in the same
            message is refused.

    Returns:
        JSON string with the full current list, pending captured requests,
        and summary metadata.
    """
    if store is None:
        return tool_error("TodoStore not initialized")

    opened = None
    if action is not None:
        result = store.transition(action, item_id, reason or "", request_id=request_id)
        if not result.get("ok"):
            return tool_error(result.get("error", "lifecycle transition refused"))
        items = store.read()
        # The row that became current: the started one for begin and resume,
        # the promoted successor for a close. None when no tenure opened.
        if action in ("begin", "resume"):
            opened = None if result.get("unchanged") else result["item"]
        elif action == "complete":
            opened = next(
                (item for item in items if item["status"] == "in_progress"), None
            )
    elif todos is not None:
        # Guard: LLM sometimes sends todos as a JSON string instead of a list
        if isinstance(todos, str):
            try:
                todos = json.loads(todos)
            except (json.JSONDecodeError, TypeError):
                return tool_error("todos must be a list of objects, got unparseable string")
        if not isinstance(todos, list):
            return tool_error(
                f"todos must be a list, got {type(todos).__name__}"
            )
        unmatched = store.unmatched_label(todos)
        if unmatched:
            return tool_error(f"no task with id or label {unmatched}")
        # A write may name an existing row by the label the block renders;
        # resolve it onto the id before anything inspects the payload.
        todos = store.apply_labels(todos)
        violation = _lifecycle_write_violation(todos, store)
        if violation is not None:
            return tool_error(violation)
        items = store.write(todos, merge)
    else:
        items = store.read()

    if dispositions is not None:
        store.disposition_captures(dispositions)

    # The user counts one sequence: the plan's tasks when the row belongs to a
    # plan, the list itself when no plan is in play. Summary counts are taken
    # over those rows, so every surface that reports progress — the block, the
    # lifecycle lines, the CLI tool preview — prints the same count. Rows
    # outside every live plan's sequence are still returned (they are real
    # rows) but they are not part of the number.
    counted = [item for item in items if store.task_label(item["id"])]

    def _count(status: str) -> int:
        return sum(1 for item in counted if item["status"] == status)

    payload: Dict[str, Any] = {
        "task": store.current_card(),
        "captures": store.pending_captures(),
        "summary": {
            "total": len(counted),
            "rows": len(items),
            "pending": _count("pending"),
            "in_progress": _count("in_progress"),
            "completed": _count("completed"),
            "cancelled": _count("cancelled"),
            "paused": _count("paused"),
        },
    }
    if opened is not None:
        # The task's specification document rides the result of the transition
        # that made the row current — to the agent only, never a user surface.
        payload["specification"] = read_specification_document(
            str(opened.get("spec") or "")
        )
    return json.dumps(payload, ensure_ascii=False)


def check_todo_requirements() -> bool:
    """Todo tool has no external requirements -- always available."""
    return True


# =============================================================================
# OpenAI Function-Calling Schema
# =============================================================================
# Behavioral guidance is baked into the description so it's part of the
# static tool schema (cached, never changes mid-conversation).

TODO_SCHEMA = {
    "name": "todo",
    "description": (
        "Manage your task list for the current session. Use for complex tasks "
        "with 3+ steps or when the user provides multiple tasks. "
        "Call with no parameters to read the current list.\n\n"
        "Lifecycle (task state machine):\n"
        "- begin: start the earliest unfinished task (it becomes "
        "in_progress). Refused while any earlier task is still open — "
        "complete it, cancel it with a reason, or move this task above it.\n"
        "- complete: finish the current task (it becomes completed); the "
        "task after it then becomes in_progress automatically, whether it "
        "was pending or paused.\n"
        "- cancel: set a task aside (it becomes cancelled). Requires a "
        "reason, which is shown beneath the item. Works on a pending or "
        "in_progress task.\n"
        "- pause: hold the current task (it becomes paused; resume later).\n"
        "- resume: continue a paused task (it becomes in_progress).\n"
        "Use action + item_id to apply a lifecycle action, naming the task by "
        "the label the task block shows it under (\"2/11\").\n\n"
        "Writing:\n"
        "- Provide 'todos' array to add or edit items\n"
        "- To add a task, write one new item (merge=true, or a fresh list)\n"
        "- To edit one item's content, write that item by its label with "
        "merge=true\n"
        "- Never overwrite the whole list to change one item — write only "
        "the item you mean\n"
        "Lifecycle statuses (in_progress, paused, completed, cancelled) are "
        "driven by the action parameter — a write that changes one is "
        "refused. User-sourced items (source=user) may be marked "
        "completed/cancelled directly.\n\n"
        "Each item: {label?: string, content: string, "
        "status: pending|in_progress|completed|cancelled, "
        "source?: user, plan?: string}\n"
        "A task's label is its position in the sequence the user counts — the "
        "plan's tasks when the row belongs to a plan, the task list itself "
        "otherwise — and it is the ONLY task number there is. Report progress "
        "by that label. A row with no label is outside every plan's sequence "
        "and is not counted. The store id is internal plumbing: it is not a "
        "position the user reads, so never describe a task to the user by its "
        "id.\n"
        "Items tagged source=user are the user's own tasks: you may mark "
        "them completed/cancelled but never silently drop them.\n"
        "List order is priority. Only ONE item in_progress at a time, and "
        "it must be the earliest unfinished task — the store refuses a "
        "start on any later task while an earlier one is open.\n"
        "Mark items completed immediately when done. If something fails, "
        "cancel it and add a revised item.\n\n"
        "Captured requests: when the response includes 'captures', "
        "disposition each one explicitly via the 'dispositions' parameter "
        "(merge into your plan, mark addressed, or reject). "
        "Never leave a captured request undispositioned.\n\n"
        "Always returns the full current list."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "todos": {
                "type": "array",
                "description": "Task items to write. Omit to read current list.",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {
                            "type": "string",
                            "description": (
                                "The task's label as the task block renders "
                                "it (e.g. \"2/11\"). Use it to target an "
                                "existing row in a merge write."
                            )
                        },
                        "id": {
                            "type": "string",
                            "description": (
                                "Internal store id. Omit it and pass 'label' "
                                "instead; it is not a task number."
                            )
                        },
                        "content": {
                            "type": "string",
                            "description": "Task description"
                        },
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed", "cancelled"],
                            "description": "Current status"
                        },
                        "source": {
                            "type": "string",
                            "enum": ["user"],
                            "description": (
                                "Provenance tag. Only 'user' is recognized; "
                                "omit for agent-authored items."
                            )
                        },
                        "plan": {
                            "type": "string",
                            "description": (
                                "Optional plan file path produced by "
                                "writing_plan for this task. When set, the "
                                "plan is the approved work contract: the "
                                "judge evaluates the task against the plan, "
                                "the audit checks work advances it, and the "
                                "post-close probe verifies against its "
                                "attached spec."
                            )
                        },
                        "spec": {
                            "type": "string",
                            "description": (
                                "Optional specification file path for this "
                                "task. The spec artifact is named "
                                "<plan>-<spec>.md, so it cannot be derived "
                                "from the plan ref alone; set this when the "
                                "task was authored from a spec so the "
                                "post-close probe verifies against it."
                            )
                        }
                    },
                    "required": ["content", "status"]
                }
            },
            "merge": {
                "type": "boolean",
                "description": (
                    "true: update existing items by label, add new ones. "
                    "false (default): replace the entire list."
                ),
                "default": False
            },
            "action": {
                "type": "string",
                "enum": ["begin", "complete", "cancel", "pause", "resume"],
                "description": (
                    "Lifecycle action applied to the task named by item_id. "
                    "Mutually exclusive with todos. ``cancel`` requires a "
                    "reason (shown beneath the cancelled item)."
                )
            },
            "item_id": {
                "type": "string",
                "description": (
                    "Label of the task a lifecycle action targets, exactly as "
                    "the task block renders it (e.g. \"2/11\")."
                )
            },
            "reason": {
                "type": "string",
                "description": (
                    "Why the task is cancelled. Required by ``cancel``: the "
                    "reason is shown beneath the cancelled item. Ignored by "
                    "other actions."
                )
            },
            "dispositions": {
                "type": "array",
                "description": (
                    "Captured-request dispositions: list of "
                    "{id: capture_id, status: merged|addressed|rejected}. "
                    "Disposition every captured request explicitly."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "Captured request id (e.g. c1)"
                        },
                        "status": {
                            "type": "string",
                            "enum": ["merged", "addressed", "rejected"],
                            "description": "Disposition outcome"
                        }
                    },
                    "required": ["id", "status"]
                }
            }
        },
        "required": []
    }
}


# --- Registry ---
from tools.registry import registry, tool_error

registry.register(
    name="todo",
    toolset="todo",
    schema=TODO_SCHEMA,
    handler=lambda args, **kw: todo_tool(
        todos=args.get("todos"), merge=args.get("merge", False),
        dispositions=args.get("dispositions"), store=kw.get("store"),
        action=args.get("action"), item_id=args.get("item_id"),
        reason=args.get("reason")),
    check_fn=check_todo_requirements,
    emoji="📋",
)
