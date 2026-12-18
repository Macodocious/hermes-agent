"""Persisted per-session reasoning_effort must survive a gateway restart.

The session store persists an optional reasoning effort on ``SessionEntry``
(the same boundary as ``model_override``).  Resolution checks an explicit
in-memory /reasoning override first, then the stored session effort, then
per-model and global configuration.
"""

import json

import pytest

import gateway.run as gateway_run
from gateway.config import GatewayConfig, Platform
from gateway.session import (
    SessionEntry,
    SessionSource,
    SessionStore,
    sanitize_reasoning_effort,
)


def _make_source() -> SessionSource:
    return SessionSource(
        platform=Platform.TELEGRAM,
        user_id="u1",
        chat_id="c1",
        user_name="tester",
        chat_type="dm",
    )


@pytest.fixture
def store_factory(tmp_path, monkeypatch):
    """Build SessionStores over a shared sessions dir, without SQLite."""

    def _raise():
        raise RuntimeError("SQLite disabled in test")

    import hermes_state

    monkeypatch.setattr(hermes_state, "SessionDB", _raise)

    def _make() -> SessionStore:
        store = SessionStore(sessions_dir=tmp_path, config=GatewayConfig())
        assert store._db is None
        return store

    return _make


def _sessions_json(tmp_path) -> str:
    return (tmp_path / "sessions.json").read_text(encoding="utf-8")


def _make_runner(store=None):
    runner = object.__new__(gateway_run.GatewayRunner)
    runner._session_reasoning_overrides = {}
    if store is not None:
        runner.session_store = store
    return runner


def test_sanitize_reasoning_effort_canonical_and_invalid():
    assert sanitize_reasoning_effort("high") == "high"
    assert sanitize_reasoning_effort(" HIGH ") == "high"
    assert sanitize_reasoning_effort("none") == "none"
    assert sanitize_reasoning_effort(False) == "none"
    assert sanitize_reasoning_effort("disabled") == "none"
    assert sanitize_reasoning_effort("") is None
    assert sanitize_reasoning_effort(None) is None
    assert sanitize_reasoning_effort("loud") is None
    assert sanitize_reasoning_effort(True) is None
    assert sanitize_reasoning_effort(5) is None


def test_reasoning_effort_persists_and_survives_restart(store_factory, tmp_path):
    store = store_factory()
    entry = store.get_or_create_session(_make_source())
    session_key = entry.session_key
    assert store.get_reasoning_effort(session_key) is None

    assert store.set_reasoning_effort(session_key, "high") is True

    store2 = store_factory()
    assert store2.get_reasoning_effort(session_key) == "high"
    data = json.loads(_sessions_json(tmp_path))
    assert data[session_key]["reasoning_effort"] == "high"


def test_explicit_none_is_distinct_from_unset_and_clearing_works(store_factory):
    store = store_factory()
    entry = store.get_or_create_session(_make_source())
    session_key = entry.session_key

    assert store.set_reasoning_effort(session_key, "none") is True
    assert store.get_reasoning_effort(session_key) == "none"

    assert store.set_reasoning_effort(session_key, "") is True
    assert store.get_reasoning_effort(session_key) is None

    assert store.set_reasoning_effort(session_key, "high") is True
    assert store.set_reasoning_effort(session_key, None) is True
    assert store.get_reasoning_effort(session_key) is None


def test_invalid_effort_preserves_existing_value(store_factory):
    store = store_factory()
    entry = store.get_or_create_session(_make_source())
    session_key = entry.session_key

    assert store.set_reasoning_effort(session_key, "high") is True
    assert store.set_reasoning_effort(session_key, "loud") is False
    assert store.get_reasoning_effort(session_key) == "high"
    assert store.set_reasoning_effort(session_key, "high") is True
    assert store.set_reasoning_effort("missing-session", "high") is False


def test_from_dict_handles_missing_and_malformed_values():
    base = {
        "session_key": "k1",
        "session_id": "s1",
        "created_at": "2026-01-01T00:00:00",
        "updated_at": "2026-01-01T00:00:00",
    }
    assert SessionEntry.from_dict(base).reasoning_effort is None
    assert SessionEntry.from_dict(dict(base, reasoning_effort="loud")).reasoning_effort is None
    assert SessionEntry.from_dict(dict(base, reasoning_effort="none")).reasoning_effort == "none"
    assert SessionEntry.from_dict(dict(base, reasoning_effort=" HIGH ")).reasoning_effort == "high"


def test_reset_session_clears_persisted_reasoning_effort(store_factory):
    store = store_factory()
    entry = store.get_or_create_session(_make_source())
    session_key = entry.session_key
    store.set_reasoning_effort(session_key, "high")

    fresh = store.reset_session(session_key)
    assert fresh is not None
    assert store.get_reasoning_effort(session_key) is None

    store2 = store_factory()
    assert store2.get_reasoning_effort(session_key) is None


def test_expiry_finalization_clears_persisted_reasoning_effort(store_factory):
    store = store_factory()
    entry = store.get_or_create_session(_make_source())
    session_key = entry.session_key
    store.set_reasoning_effort(session_key, "high")

    store.set_expiry_finalized(entry)

    assert store.get_reasoning_effort(session_key) is None


def test_resolver_prefers_stored_effort_over_per_model_and_global(
    store_factory, tmp_path, monkeypatch
):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        "agent:\n"
        "  reasoning_effort: max\n"
        "  reasoning_overrides:\n"
        "    test-model: minimal\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)

    store = store_factory()
    entry = store.get_or_create_session(_make_source())
    store.set_reasoning_effort(entry.session_key, "high")
    runner = _make_runner(store)

    assert runner._resolve_session_reasoning_config(
        session_key=entry.session_key, model="test-model"
    ) == {"enabled": True, "effort": "high"}


def test_resolver_prefers_explicit_memory_override_over_stored(store_factory, tmp_path, monkeypatch):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        "agent:\n  reasoning_effort: max\n", encoding="utf-8"
    )
    monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)

    store = store_factory()
    entry = store.get_or_create_session(_make_source())
    store.set_reasoning_effort(entry.session_key, "high")
    runner = _make_runner(store)
    runner._set_session_reasoning_override(
        entry.session_key, {"enabled": True, "effort": "low"}
    )

    assert runner._resolve_session_reasoning_config(
        session_key=entry.session_key, model="test-model"
    ) == {"enabled": True, "effort": "low"}


def test_resolver_falls_back_when_stored_missing_invalid_or_store_missing(
    store_factory, tmp_path, monkeypatch, caplog
):
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    (hermes_home / "config.yaml").write_text(
        "agent:\n"
        "  reasoning_effort: max\n"
        "  reasoning_overrides:\n"
        "    test-model: minimal\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(gateway_run, "_hermes_home", hermes_home)

    store = store_factory()
    entry = store.get_or_create_session(_make_source())
    runner = _make_runner(store)
    assert runner._resolve_session_reasoning_config(
        session_key=entry.session_key, model="test-model"
    ) == {"enabled": True, "effort": "minimal"}

    store._entries[entry.session_key].reasoning_effort = "loud"
    assert runner._resolve_session_reasoning_config(
        session_key=entry.session_key, model="test-model"
    ) == {"enabled": True, "effort": "minimal"}
    assert "Ignoring invalid persisted reasoning_effort" in caplog.text

    no_store_runner = _make_runner()
    assert no_store_runner._resolve_session_reasoning_config(
        session_key="any-key", model="test-model"
    ) == {"enabled": True, "effort": "minimal"}
