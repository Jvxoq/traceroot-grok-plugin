import pytest

from traceroot_grok import subagents


@pytest.mark.parametrize("over", [False, True])
def test_is_over_uses_shell_state(over):
    child = {"over": over, "stop": {"status": ""}, "turn": {"ended": False}}
    assert subagents.is_over(child) is over


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ({"name": "Task", "input": {"run_in_background": True}}, True),
        ({"name": "Task", "input": {}}, False),
        ({"name": "spawn_subagent", "input": {}}, True),
        ({"name": "spawn_subagent", "input": {"run_in_background": False}}, False),
    ],
    ids=["task-background", "task-foreground", "spawn-default", "spawn-foreground"],
)
def test_is_background(call, expected):
    assert subagents.is_background(call) is expected
