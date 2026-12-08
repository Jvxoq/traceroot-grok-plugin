import json
import random
from pathlib import Path

import pytest

from traceroot_grok import transcript

FIXTURE = Path(__file__).parent / "fixtures" / "two-turn" / "transcript.jsonl"


def test_last_turn_is_the_second_user_turn():
    turn = transcript.all_turns(transcript.read_records(str(FIXTURE)))[-1]
    assert turn.index == 1
    assert turn.user_text == "Run it and list the folder."
    assert turn.ended is True


def test_last_turn_drops_redacted_text_and_keeps_tool_order():
    turn = transcript.all_turns(transcript.read_records(str(FIXTURE)))[-1]
    assert len(turn.steps) == 2
    assert turn.steps[0].text == ""
    assert [c["name"] for c in turn.steps[0].tool_calls] == ["Shell", "Glob"]


def test_half_written_last_line_is_skipped(tmp_path):
    path = tmp_path / "transcript.jsonl"
    path.write_text(FIXTURE.read_text() + '{"role": "assist')
    records = transcript.read_records(str(path))
    assert len(records) == 8
    assert len(transcript.all_turns(records)[-1].steps) == 2


def test_no_user_lines_gives_no_turn():
    records = [{"role": "assistant", "message": {"content": [{"type": "text", "text": "hi"}]}}]
    assert transcript.all_turns(records) == []


def test_half_written_character_is_skipped(tmp_path):
    """Cursor can be halfway through an emoji when stop reads the file."""
    path = tmp_path / "transcript.jsonl"
    path.write_bytes(FIXTURE.read_bytes() + '{"role": "assistant", "x": "👋'.encode()[:-1])
    assert len(transcript.read_records(str(path))) == 8


def test_non_string_tool_name_becomes_string():
    """A transcript with a number as tool name must not put a number in a span name."""
    records = [
        {"role": "user", "message": {"content": "<user_query>go</user_query>"}},
        {
            "role": "assistant",
            "message": {"content": [{"type": "tool_use", "name": 42, "input": {}}]},
        },
    ]

    turn = transcript.all_turns(records)[0]

    assert turn.steps[0].tool_calls == [{"name": "42", "input": {}}]


def test_message_that_is_not_an_object_is_empty():
    """One odd line must not cost the whole turn."""
    records = [
        {"role": "user", "message": {"content": "go"}},
        {"role": "assistant", "message": ["x"]},
    ]

    assert transcript.all_turns(records) == [transcript.Turn(0, "go", [transcript.Step("")])]


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (
            {"namespace": "cursor", "toolName": "WebFetch", "arguments": {"url": "https://a.test"}},
            {"name": "WebFetch", "input": {"url": "https://a.test"}},
        ),
        ({"toolName": "Task"}, {"name": "CallDynamicTool", "input": {"toolName": "Task"}}),
        ({"arguments": {}}, {"name": "CallDynamicTool", "input": {"arguments": {}}}),
        ("cut off", {"name": "CallDynamicTool", "input": "cut off"}),
    ],
    ids=["wrapped", "no-arguments", "no-tool-name", "not-an-object"],
)
def test_wrapped_tool_call(args, expected):
    """A wrapped call shows as the real tool; one that cannot be unwrapped stays as it is."""
    block = {"type": "tool_use", "name": "CallDynamicTool", "input": args}
    records = [
        {"role": "user", "message": {"content": "go"}},
        {"role": "assistant", "message": {"content": [block]}},
    ]

    assert transcript.all_turns(records)[0].steps[0].tool_calls == [expected]


def _random_value(rng, depth=0):
    """JSON built from the keys and values the parser looks for, in any wrong place."""
    words = ["user", "assistant", "text", "tool_use", "turn_ended", "error", "CallDynamicTool", ""]
    keys = ["role", "type", "message", "content", "text", "name", "input", "status", "error"]
    keys += ["toolName", "arguments"]
    pick = rng.randrange(8 if depth < 5 else 5)
    if pick >= 6:
        return {k: _random_value(rng, depth + 1) for k in rng.sample(keys, rng.randrange(6))}
    if pick == 5:
        return [_random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    return [None, True, rng.randrange(-5, 5), rng.random(), rng.choice(words)][pick]


def test_random_lines_never_raise(tmp_path):
    rng = random.Random(0)
    path = tmp_path / "t.jsonl"
    for _ in range(300):
        lines = []
        for _ in range(10):
            rec = {
                "role": rng.choice(["user", "assistant"]),
                "message": {"content": _random_value(rng)},
            }
            block = {"type": rng.choice(["text", "tool_use"]), "text": _random_value(rng)}
            block.update(name=_random_value(rng), input=_random_value(rng))
            lines += [rec, {**rec, "message": {"content": [block]}}, _random_value(rng)]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        turns = transcript.all_turns(transcript.read_records(path))
        assert [t.index for t in turns] == list(range(len(turns)))
