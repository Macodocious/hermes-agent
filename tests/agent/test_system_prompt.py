"""Tests for agent/system_prompt.py — context-file cwd wiring."""

from types import SimpleNamespace
from unittest.mock import patch

from agent.system_prompt import build_system_prompt_parts


def _make_agent(**overrides):
    base = dict(
        load_soul_identity=False,
        skip_context_files=False,
        load_rules=True,
        valid_tool_names=[],
        _task_completion_guidance=False,
        _tool_use_enforcement=False,
        _environment_probe=False,
        _kanban_worker_guidance="",
        _memory_store=None,
        _memory_manager=None,
        model="",
        provider="",
        platform="",
        pass_session_id=False,
        session_id="",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _captured_context_cwd(agent):
    """The cwd build_system_prompt_parts hands to build_context_files_prompt."""
    captured = {}

    def fake_context_files(
        cwd=None, skip_soul=False, context_length=None,
        allow_install_tree_fallback=False,
    ):
        captured["cwd"] = cwd
        return ""

    with (
        patch("run_agent.load_soul_md", return_value=""),
        patch("run_agent.build_nous_subscription_prompt", return_value=""),
        patch("run_agent.build_environment_hints", return_value=""),
        patch("run_agent.build_context_files_prompt", side_effect=fake_context_files),
    ):
        build_system_prompt_parts(agent)
    return captured["cwd"]


class TestContextFileCwd:
    def test_none_when_terminal_cwd_unset(self, monkeypatch):
        # Unset → None, so discovery falls back to the launch dir inside
        # build_context_files_prompt (the local-CLI #19242 contract).
        monkeypatch.delenv("TERMINAL_CWD", raising=False)
        assert _captured_context_cwd(_make_agent()) is None

    def test_configured_dir_when_terminal_cwd_set(self, monkeypatch, tmp_path):
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        assert _captured_context_cwd(_make_agent()) == tmp_path


def _stable_prompt(agent):
    with (
        patch("run_agent.load_soul_md", return_value=""),
        patch("run_agent.build_nous_subscription_prompt", return_value=""),
        patch("run_agent.build_environment_hints", return_value=""),
        patch("run_agent.build_context_files_prompt", return_value=""),
    ):
        return build_system_prompt_parts(agent)["stable"]


def _init_code_repo(path):
    """A git repo that actually holds code — the coding posture requires a source
    file (or manifest), not a bare ``.git`` (a prose/notes repo stays general)."""
    import subprocess

    subprocess.run(["git", "-C", str(path), "init", "-q"], check=True)
    (path / "main.py").write_text("print('hi')\n")


class TestCodingContextBlock:
    def test_injected_when_active(self, monkeypatch, tmp_path):
        _init_code_repo(tmp_path)
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        agent = _make_agent(valid_tool_names=["read_file"], platform="cli")
        stable = _stable_prompt(agent)
        assert "coding agent" in stable
        assert "Workspace" in stable

    def test_absent_when_off(self, monkeypatch, tmp_path):
        _init_code_repo(tmp_path)
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        agent = _make_agent(valid_tool_names=["read_file"], platform="cli")
        # Drive the real path: force the resolved mode to "off" via config.
        with patch("agent.coding_context._coding_mode", return_value="off"):
            stable = _stable_prompt(agent)
        assert "coding agent" not in stable

    def test_absent_without_tools(self, monkeypatch, tmp_path):
        _init_code_repo(tmp_path)
        monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
        agent = _make_agent(valid_tool_names=[], platform="cli")
        assert "coding agent" not in _stable_prompt(agent)


class TestRulesLoadingGate:
    """~/.hermes/rules/*.md loading is gated by agent.load_rules, decoupled
    from skip_context_files so delegated subagents can stay rule-bound."""

    def _rules_prompt(self, agent):
        with (
            patch("run_agent.load_soul_md", return_value=""),
            patch("run_agent.build_nous_subscription_prompt", return_value=""),
            patch("run_agent.build_environment_hints", return_value=""),
            patch("run_agent.build_context_files_prompt", return_value=""),
            patch(
                "run_agent._load_hermes_rules",
                return_value="## rules/01-test.md\n\nAlways verify.",
            ),
        ):
            return build_system_prompt_parts(agent)["stable"]

    def test_rules_load_when_load_rules_true_and_context_skipped(self):
        """Subagent posture: skip_context_files=True but load_rules=True —
        rules must still be injected."""
        agent = _make_agent(skip_context_files=True, load_rules=True)
        assert "Always verify." in self._rules_prompt(agent)

    def test_rules_suppressed_when_load_rules_false(self):
        """Explicit opt-out (--ignore-rules) suppresses rules even when
        context files are not skipped."""
        agent = _make_agent(skip_context_files=False, load_rules=False)
        assert "Always verify." not in self._rules_prompt(agent)

    def test_rules_suppressed_when_context_skipped_and_no_load_rules(self):
        """Historical behavior: skip_context_files=True with no load_rules
        attribute keeps rules suppressed (getattr fallback)."""
        agent = _make_agent(skip_context_files=True)
        del agent.load_rules
        assert "Always verify." not in self._rules_prompt(agent)

    def test_rules_load_by_default_when_context_not_skipped(self):
        """Default posture: rules load when context files are not skipped."""
        agent = _make_agent(skip_context_files=False)
        del agent.load_rules
        assert "Always verify." in self._rules_prompt(agent)


class TestRulebookIndexAtTail:
    """The rulebook index closes the volatile tier, and exists only when the
    rulebook itself reached the prompt."""

    INDEX = "# Rulebook in force\nrules/01-test.md — Test\n- Always verify"

    def _volatile(
        self,
        agent,
        rules="## rules/01-test.md\n\nAlways verify.",
        index=INDEX,
    ):
        with (
            patch("run_agent.load_soul_md", return_value=""),
            patch("run_agent.build_nous_subscription_prompt", return_value=""),
            patch("run_agent.build_environment_hints", return_value=""),
            patch("run_agent.build_context_files_prompt", return_value=""),
            patch("run_agent._load_hermes_rules", return_value=rules),
            patch("run_agent._build_rules_index", return_value=index),
        ):
            return build_system_prompt_parts(agent)["volatile"]

    def test_index_closes_the_prompt(self):
        volatile = self._volatile(_make_agent())
        assert volatile.rstrip().endswith("- Always verify")

    def test_directive_priority_no_longer_appears(self):
        assert "Directive priority" not in self._volatile(_make_agent())

    def test_index_absent_when_rules_disabled(self):
        volatile = self._volatile(_make_agent(load_rules=False))
        assert "# Rulebook in force" not in volatile

    def test_index_absent_when_rulebook_blocked(self):
        volatile = self._volatile(
            _make_agent(), rules="[BLOCKED: rules/*.md — injection detected]"
        )
        assert "# Rulebook in force" not in volatile

    def test_empty_index_appends_nothing(self):
        volatile = self._volatile(_make_agent(), index="")
        assert "# Rulebook in force" not in volatile


class TestTelegramRichMessagesHint:
    """Verify that TELEGRAM_RICH_MESSAGES_HINT is conditionally included."""

    def test_base_hint_without_rich_messages(self, monkeypatch):
        """When rich_messages is False (default), only the base hint is used."""
        agent = _make_agent(platform="telegram")
        # Mock config to return rich_messages: false (default)
        with patch("hermes_cli.config.load_config_readonly") as mock_cfg:
            mock_cfg.return_value = {
                "platforms": {"telegram": {"extra": {"rich_messages": False}}}
            }
            stable = _stable_prompt(agent)
        # Base hint should be present
        assert "Standard Markdown is automatically converted" in stable
        # Rich-messages extension should NOT be present
        assert "lean into it" not in stable
        assert "task lists" not in stable

    def test_rich_hint_with_rich_messages_enabled(self, monkeypatch):
        """When rich_messages is True, the rich-messages extension is appended."""
        agent = _make_agent(platform="telegram")
        with patch("hermes_cli.config.load_config_readonly") as mock_cfg:
            mock_cfg.return_value = {
                "platforms": {"telegram": {"extra": {"rich_messages": True}}}
            }
            stable = _stable_prompt(agent)
        # Base hint should be present
        assert "Standard Markdown is automatically converted" in stable
        # Rich-messages extension should be present
        assert "lean into it" in stable
        assert "task lists" in stable
        assert "math/formulas" in stable

    def test_base_hint_without_config(self, monkeypatch):
        """When config has no telegram section, only base hint is used."""
        agent = _make_agent(platform="telegram")
        with patch("hermes_cli.config.load_config_readonly") as mock_cfg:
            mock_cfg.return_value = {}
            stable = _stable_prompt(agent)
        assert "Standard Markdown is automatically converted" in stable
        assert "lean into it" not in stable


class TestAssistantDefinition:
    """The universal assistant definition is part of the stable tier for
    every agent — with a SOUL loaded, without one, and for subagents."""

    def test_present_without_soul(self):
        agent = _make_agent()
        stable = _stable_prompt(agent)
        assert "An assistant serves a principal. The user is the principal." in stable
        assert "It is the principal's hands, not their brain." in stable
        assert "## Responsibilities" in stable

    def test_present_with_soul(self):
        agent = _make_agent()
        with (
            patch("run_agent.load_soul_md", return_value="You are Nexus."),
            patch("run_agent.build_nous_subscription_prompt", return_value=""),
            patch("run_agent.build_environment_hints", return_value=""),
            patch("run_agent.build_context_files_prompt", return_value=""),
        ):
            stable = build_system_prompt_parts(agent)["stable"]
        assert "You are Nexus." in stable
        assert "An assistant serves a principal. The user is the principal." in stable

    def test_present_for_subagent_posture(self):
        agent = _make_agent(skip_context_files=True, load_rules=True)
        stable = _stable_prompt(agent)
        assert "An assistant serves a principal. The user is the principal." in stable
