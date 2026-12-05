"""Precedence among ``pre_tool_call`` directives: block > approve > none."""

from hermes_cli import plugins as plugins_module


def _directive(monkeypatch, results):
    monkeypatch.setattr(plugins_module, "invoke_hook", lambda *args, **kwargs: results)
    return plugins_module._get_pre_tool_call_directive_details("patch", {})


def test_block_wins_over_an_earlier_approve(monkeypatch):
    directive = _directive(
        monkeypatch,
        [
            {"action": "approve", "message": "needs a human", "rule_key": "patch:core"},
            {"action": "block", "message": "the plan sequence is not satisfied"},
        ],
    )

    assert directive.action == "block"
    assert directive.message == "the plan sequence is not satisfied"


def test_first_approve_wins_when_nothing_blocks(monkeypatch):
    directive = _directive(
        monkeypatch,
        [
            {"action": "approve", "message": "first", "rule_key": " patch:core "},
            {"action": "approve", "message": "second"},
        ],
    )

    assert directive.action == "approve"
    assert directive.message == "first"
    assert directive.rule_key == "patch:core"


def test_no_directive_when_no_hook_answers(monkeypatch):
    directive = _directive(monkeypatch, [])

    assert directive.action is None
