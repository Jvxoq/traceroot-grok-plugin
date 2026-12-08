import json
import random
from dataclasses import asdict
from pathlib import Path

import pytest

from traceroot_grok import transcript

FIXTURE = Path(__file__).parent / "fixtures" / "two-turn" / "transcript.jsonl"


def fixture_records():
    return transcript.read_records(str(FIXTURE))


def test_user_text_drops_the_timestamp_and_the_query_tags():
    records = fixture_records()

    assert transcript.user_text(records[4]) == "Run it and list the folder."


def test_assistant_step_drops_redacted_text_and_keeps_tool_order():
    step = transcript.assistant_step(fixture_records()[5])

    assert step.text == ""
    assert [c["name"] for c in step.tool_calls] == ["Shell", "Glob"]


def test_assistant_step_keeps_the_text_around_redacted_thinking():
    step = transcript.assistant_step(fixture_records()[1])

    assert step.text == "Reading main.py."


def test_half_written_last_line_is_skipped(tmp_path):
    path = tmp_path / "transcript.jsonl"
    path.write_text(FIXTURE.read_text() + '{"role": "assist')

    assert len(transcript.read_records(str(path))) == 8


def test_half_written_character_is_skipped(tmp_path):
    """The file can end halfway through an emoji when the hook reads it."""
    path = tmp_path / "transcript.jsonl"
    path.write_bytes(FIXTURE.read_bytes() + '{"role": "assistant", "x": "👋'.encode()[:-1])
    assert len(transcript.read_records(str(path))) == 8


def test_missing_file_gives_no_records(tmp_path):
    assert transcript.read_records(tmp_path / "nope.jsonl") == []


def test_lines_that_are_not_objects_are_skipped(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('[1]\n"text"\n\n42\n{"role": "user"}\n')

    assert transcript.read_records(path) == [{"role": "user"}]


def test_non_string_tool_name_becomes_string():
    """A transcript with a number as tool name must not put a number in a span name."""
    rec = {"role": "assistant", "message": {"content": [{"type": "tool_use", "name": 42}]}}
    rec["message"]["content"][0]["input"] = {}

    assert transcript.assistant_step(rec).tool_calls == [{"name": "42", "input": {}}]


def test_message_that_is_not_an_object_is_empty():
    """One odd line must not cost the whole turn."""
    assert transcript.assistant_step({"role": "assistant", "message": ["x"]}) == transcript.Step("")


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
    rec = {"role": "assistant", "message": {"content": [block]}}

    assert transcript.assistant_step(rec).tool_calls == [expected]


def test_keep_ids_keeps_the_call_id_and_a_missing_name_becomes_tool():
    blocks = [
        {"type": "tool_use", "name": "Shell", "input": {}, "id": "call-1"},
        {"type": "tool_use", "name": 42, "input": {}, "id": ""},
    ]
    rec = {"role": "assistant", "message": {"content": blocks}}

    assert transcript.assistant_step(rec, keep_ids=True).tool_calls == [
        {"name": "Shell", "input": {}, "id": "call-1"},
        {"name": "tool", "input": {}},
    ]
    assert "id" not in transcript.assistant_step(rec).tool_calls[0]


def test_turn_survives_a_round_trip_through_a_pending_file():
    turn = transcript.Turn(
        2,
        "go",
        [transcript.Step("a", [{"name": "Shell", "input": {}}], "t")],
        ended=True,
        status="completed",
    )

    assert transcript.turn_from_dict(json.loads(json.dumps(asdict(turn)))) == turn


def _random_value(rng, depth=0):
    """JSON built from the keys and values the readers look for, in any wrong place."""
    words = ["user", "assistant", "text", "tool_use", "error", "CallDynamicTool", ""]
    keys = ["role", "type", "message", "content", "text", "name", "input", "id"]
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
            block.update(name=_random_value(rng), input=_random_value(rng), id=_random_value(rng))
            lines += [rec, {**rec, "message": {"content": [block]}}, _random_value(rng)]
        path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        for rec in transcript.read_records(path):
            assert isinstance(transcript.user_text(rec), str)
            step = transcript.assistant_step(rec, keep_ids=rng.random() < 0.5)
            assert isinstance(step.text, str)
            assert all(isinstance(c["name"], str) for c in step.tool_calls)
