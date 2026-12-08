import json
import random
from pathlib import Path

import pytest

from traceroot_grok.grok_daemon import read_updates, tool_event

RUNS = Path(__file__).parent / "fixtures" / "runs"


def _transcript(run):
    return next((RUNS / run / "transcripts").glob("*.jsonl"))


def _prompt_id(run):
    records = (RUNS / run / "hooks.jsonl").read_text().splitlines()
    return next(rec["promptId"] for line in records if (rec := json.loads(line)).get("promptId"))


def test_range_reads_only_resumed_turn():
    path = _transcript("one-tool")
    lines = path.read_bytes().splitlines(keepends=True)
    start = sum(map(len, lines[:3]))
    first = read_updates(path, end=start)
    second = read_updates(path, start)
    assert first.turn.user_text == "S_ONE go"
    assert second.turn.user_text == "S_ONE again"
    assert [step.text for step in second.turn.steps] == ["step 0", "FINAL_ANSWER_MARKER"]
    assert second.turn.steps[0].tool_calls == [
        {
            "id": "call_1796686542129562000_0",
            "name": "Shell",
            "input": {"command": "echo TOOL_OUTPUT_MARKER"},
        }
    ]


def test_feedback_stays_in_same_turn():
    update = read_updates(_transcript("blocked-stop"))
    assert update.turn.user_text == "S_ONE go"
    assert [step.text for step in update.turn.steps] == [
        "step 0",
        "FINAL_ANSWER_MARKER",
        "step 0",
        "FINAL_ANSWER_MARKER",
    ]


def test_damaged_lines_leave_good_steps(tmp_path):
    first, tool, answer, *_ = _transcript("one-tool").read_bytes().splitlines(keepends=True)
    path = tmp_path / "transcript.jsonl"
    path.write_bytes(first + b"\xff{\n" + tool + answer[:-1])
    update = read_updates(path)
    assert update.turn.user_text == "S_ONE go"
    assert [step.text for step in update.turn.steps] == ["step 0"]
    with path.open("ab") as transcript:
        transcript.write(b"\n")
    assert read_updates(path).answer == "FINAL_ANSWER_MARKER"


def test_partial_last_line_is_read_again(tmp_path):
    user, tool, answer, *_ = _transcript("one-tool").read_bytes().splitlines(keepends=True)
    path = tmp_path / "transcript.jsonl"
    path.write_bytes(user + tool + answer[:20])
    assert read_updates(path).answer == "step 0"

    with path.open("ab") as transcript:
        transcript.write(answer[20:])

    assert read_updates(path).answer == "FINAL_ANSWER_MARKER"


def test_random_bytes_preserve_good_turn(tmp_path):
    prefix = b"".join(_transcript("one-tool").read_bytes().splitlines(keepends=True)[:3])
    path = tmp_path / "transcript.jsonl"
    path.write_bytes(prefix)
    good = read_updates(path)
    usage = tmp_path / "usage.json"
    turn_id = _prompt_id("one-tool")
    rng = random.Random(817)
    for _ in range(50):
        path.write_bytes(prefix + rng.randbytes(rng.randrange(1024)) + b"\n")
        usage.write_bytes(rng.randbytes(rng.randrange(1024)))
        got = read_updates(path, usage_path=usage, turn_id=turn_id, ended=True)
        assert (got.turn.user_text, got.turn.steps, got.usage) == (
            good.turn.user_text,
            good.turn.steps,
            {},
        )
    assert good.turn.user_text == "S_ONE go"
    assert good.answer == "FINAL_ANSWER_MARKER"


def test_range_past_shortened_file_stays_empty(tmp_path):
    path = tmp_path / "transcript.jsonl"
    prefix = _transcript("one-tool").read_bytes()
    path.write_bytes(prefix)
    start = path.stat().st_size
    path.write_bytes(prefix.splitlines(keepends=True)[0])
    assert read_updates(path, start).turn is None


def test_missing_transcript_still_reads_tokens(tmp_path):
    run = "one-tool"
    update = read_updates(
        tmp_path / "missing.jsonl",
        usage_path=RUNS / run / "usage.json",
        turn_id=_prompt_id(run),
        ended=True,
    )
    assert update.turn is None
    assert update.usage["input_tokens"] == 2222
    assert update.usage["output_tokens"] == 44


@pytest.mark.parametrize(
    "raw", [None, b"", b"\xff", b"[]", b'{"turns": {}}', b'{"turns": [null, {"turnId": []}]}']
)
def test_bad_usage_leaves_turn_available(tmp_path, raw):
    path = tmp_path / "usage.json"
    if raw is not None:
        path.write_bytes(raw)
    run = "one-tool"
    update = read_updates(_transcript(run), usage_path=path, turn_id=_prompt_id(run), ended=True)
    assert update.usage == {}
    assert update.model == ""
    assert update.answer == "FINAL_ANSWER_MARKER"


def test_bad_token_types_are_ignored(tmp_path):
    path = tmp_path / "usage.json"
    turn_id = _prompt_id("one-tool")
    path.write_text(
        json.dumps(
            {
                "turns": [
                    {
                        "turnId": turn_id,
                        "inputTokens": False,
                        "outputTokens": "4",
                        "cachedReadTokens": 8,
                    },
                ]
            }
        )
    )

    update = read_updates(_transcript("one-tool"), usage_path=path, turn_id=turn_id, ended=True)

    assert update.usage == {"cache_read_tokens": 8}


def test_usage_sums_only_matching_rows():
    run = "blocked-stop"
    path = RUNS / run / "usage.json"
    update = read_updates(_transcript(run), usage_path=path, turn_id=_prompt_id(run), ended=True)
    assert update.usage == {
        "input_tokens": 4444,
        "output_tokens": 88,
        "cache_read_tokens": 1332,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
    }
    assert update.model == "fake"
    unrelated = read_updates(_transcript(run), usage_path=path, turn_id="elsewhere", ended=True)
    assert unrelated.usage == {}
    assert unrelated.model == ""


def test_failed_usage_row_preserves_zero_counts():
    run = "api-error"
    update = read_updates(
        _transcript(run), usage_path=RUNS / run / "usage.json", turn_id=_prompt_id(run), ended=True
    )
    assert update.usage == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_tokens": 0,
        "cache_write_tokens": 0,
        "reasoning_tokens": 0,
    }


def test_shell_decodes_bytes_when_prompt_output_is_broken():
    hooks = (RUNS / "one-tool" / "hooks.jsonl").read_text().splitlines()
    payload = next(
        rec for line in hooks if (rec := json.loads(line))["hook_event_name"] == "PostToolUse"
    )
    # No recorded run had a damaged output_for_prompt, so break the captured result here.
    payload["toolResult"]["output_for_prompt"] = "{"
    event = tool_event(payload, failed=False, ts_ns=1, max_chars=1000)
    assert event == {
        "event": "postToolUse",
        "tool_use_id": "call_1796686502849584000_0",
        "tool_output": "TOOL_OUTPUT_MARKER\n",
        "ts_ns": 1,
        "duration": payload["durationMs"],
        "metadata": {"exit_code": 0},
    }
