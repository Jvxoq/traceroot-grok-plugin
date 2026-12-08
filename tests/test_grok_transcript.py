"""The Grok CLI transcript reader: turns, steps, tool events, status and tokens.

Lines follow the CLI's real format and come from tests/grok_lines.py.
"""

import copy
import json
import random

import pytest
from grok_lines import (
    MODEL,
    TID,
    call,
    done,
    finished_raw,
    iso,
    result,
    says,
    spawned,
    started_raw,
    thinks,
    user,
)

from traceroot_grok import grok_transcript as gt

T0 = 1_700_000_000 * 10**9


def t(ms):
    return T0 + ms * 10**6


def write(path, *lines, raw=""):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines) + raw)
    return str(path)


def update(tmp_path, *lines, turn=TID, **kw):
    return gt.read_updates(write(tmp_path / "u.jsonl", *lines), turn, **kw)


def patch(line, **fields):
    line["params"]["update"].update(fields)
    return line


def test_prompt_and_model_come_from_the_turn(tmp_path):
    upd = update(tmp_path, user(t(0), "do it", model="grok-mini"), says(t(1), "ok"))

    assert (upd.turn.user_text, upd.model, upd.answer) == ("do it", "grok-mini", "ok")


def test_prompt_of_several_blocks_is_joined(tmp_path):
    upd = update(tmp_path, user(t(0), "one"), user(t(1), "two"), says(t(2), "x"))

    assert upd.turn.user_text == "one\ntwo"


def test_user_chunk_without_prompt_index_starts_no_turn(tmp_path):
    upd = update(tmp_path, user(t(0), "!ls", index=None), turn=TID, prompt="!ls", since_ns=t(0))

    assert upd.turn is None


def test_user_chunk_without_prompt_index_during_a_turn_is_not_newer_work(tmp_path):
    upd = update(
        tmp_path,
        user(t(0), "first"),
        says(t(1), "one"),
        user(t(2), "typed", index=None),
        says(t(3), "two", started=2),
    )

    assert (upd.turn.user_text, upd.newer_working, upd.newer_ns) == ("first", False, 0)
    assert [s.text for s in upd.turn.steps] == ["one", "two"]


def test_steps_group_by_model_call_start(tmp_path):
    upd = update(tmp_path, user(t(0)), says(t(1), "one", started=5), says(t(2), "two", started=6))

    assert [s.text for s in upd.turn.steps] == ["one", "two"]


def test_chunks_of_one_text_join_with_no_gap(tmp_path):
    upd = update(tmp_path, user(t(0)), says(t(1), "one "), says(t(2), "more"))

    assert [(s.text, s.tool_calls) for s in upd.turn.steps] == [("one more", [])]


def test_two_steps_with_no_text_between(tmp_path):
    """The start time alone separates two model calls."""
    upd = update(
        tmp_path,
        user(t(0)),
        call(t(1), "a", started=5),
        call(t(2), "b", started=6),
    )

    assert [[c["id"] for c in s.tool_calls] for s in upd.turn.steps] == [["a"], ["b"]]


def test_thinking_goes_on_its_step(tmp_path):
    upd = update(tmp_path, user(t(0)), says(t(1), "one", started=5), thinks(t(2), "hmm", started=5))

    (step,) = upd.turn.steps
    assert (step.text, step.thinking) == ("one", "hmm")


def test_tool_name_comes_from_meta_not_a_later_title(tmp_path):
    first = patch(call(t(1), "c1", "read_file", path="a"), title="Read a.py:")
    later = patch(result(t(2), "c1"), title="Reading a.py")

    upd = update(tmp_path, user(t(0)), first, later)

    assert upd.turn.steps[0].tool_calls[0]["name"] == "read_file"


def test_tool_without_meta_name_takes_its_title(tmp_path):
    search = patch(call(t(1), "c1", query="x"), _meta={}, title="Web search:")

    upd = update(tmp_path, user(t(0)), search)

    assert upd.turn.steps[0].tool_calls[0]["name"] == "Web search"


def test_later_input_with_variant_tag_loses_the_tag(tmp_path):
    later = patch(result(t(2), "c1"), rawInput={"variant": "Read", "path": "a"})

    upd = update(tmp_path, user(t(0)), call(t(1), "c1", path="a"), later)

    assert upd.turn.steps[0].tool_calls[0]["input"] == {"path": "a"}


def test_tool_result_becomes_an_event_with_its_duration(tmp_path):
    upd = update(
        tmp_path, user(t(0)), call(t(1000), "c1"), result(t(1250), "c1", "body", {"type": "Text"})
    )

    (event,) = upd.events
    assert (event["event"], event["tool_use_id"], event["tool_output"]) == (
        "postToolUse",
        "c1",
        "body",
    )
    assert (event["duration"], event["ts_ns"]) == (250.0, t(1250))


def test_first_terminal_result_wins(tmp_path):
    upd = update(
        tmp_path,
        user(t(0)),
        call(t(1), "c1"),
        result(t(2), "c1", "first"),
        result(t(3), "c1", "second"),
    )

    assert [e["tool_output"] for e in upd.events] == ["first"]


def test_failed_tool_result_is_a_failure_event(tmp_path):
    raw = {"error": "tool_execution_failed", "message": "file not found"}
    upd = update(tmp_path, user(t(0)), call(t(1), "c1"), result(t(2), "c1", raw=raw, failed=True))

    (event,) = upd.events
    assert (event["event"], event["error_message"]) == ("postToolUseFailure", "file not found")


def test_denied_tool_call_is_a_failure_event_with_its_text(tmp_path):
    upd = update(
        tmp_path,
        user(t(0)),
        call(t(1), "c1"),
        result(t(2), "c1", "Denied by the user.", failed=True),
    )

    (event,) = upd.events
    assert (event["event"], event["tool_output"], event["error_message"]) == (
        "postToolUseFailure",
        "Denied by the user.",
        "tool call failed",
    )


def test_call_without_result_has_no_event(tmp_path):
    upd = update(tmp_path, user(t(0)), call(t(1), "c1"), call(t(2), "c2"), result(t(3), "c1", "x"))

    assert [e["tool_use_id"] for e in upd.events] == ["c1"]


def test_backgrounded_command_with_no_status_counts_as_a_result(tmp_path):
    update_line = result(t(2), "c1", raw={"type": "Bash", "output": list(b"hi\n")})
    body = update_line["params"]["update"]
    body.pop("status")
    body["rawOutput"]["signal"] = "backgrounded"

    upd = update(tmp_path, user(t(0)), call(t(1), "c1"), update_line)

    assert [e["tool_output"] for e in upd.events] == ["hi\n"]


def test_tool_update_with_no_status_and_no_signal_is_not_a_result(tmp_path):
    update_line = result(t(2), "c1", raw={"type": "Bash", "output": list(b"hi")})
    update_line["params"]["update"].pop("status")

    upd = update(tmp_path, user(t(0)), call(t(1), "c1"), update_line)

    assert upd.events == []


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"rawOutput": {"type": "Bash", "output": list(b"hi")}}, "hi"),
        (
            {
                "rawOutput": {"type": "GrepSearch", "stdout": list(b"a.py:1"), "stderr": []},
                "content": [{"type": "content", "content": {"type": "text", "text": "1 match"}}],
            },
            "a.py:1",
        ),
        ({"rawOutput": {"type": "Mcp", "output": {"OkayOutput": "ok"}}}, "ok"),
        (
            {"content": [{"type": "content", "content": {"type": "image", "data": "AAAA"}}]},
            "[image]",
        ),
    ],
    ids=["bash bytes", "grep stdout", "mcp okay", "image"],
)
def test_tool_output_by_kind(tmp_path, fields, expected):
    upd = update(tmp_path, user(t(0)), call(t(1), "c1"), patch(result(t(2), "c1"), **fields))

    assert [e["tool_output"] for e in upd.events] == [expected]


@pytest.mark.parametrize(
    "raw", [started_raw("sub-1"), finished_raw("sub-1")], ids=["background text", "completed"]
)
def test_subagent_id_comes_from_the_result(tmp_path, raw):
    upd = update(tmp_path, user(t(0)), call(t(1), "c1"), result(t(2), "c1", raw=raw))

    assert upd.events[0]["subagent_id"] == "sub-1"


def test_spawned_holds_only_subagents_of_this_turn(tmp_path):
    upd = update(
        tmp_path,
        user(t(0)),
        says(t(1), "x"),
        spawned(t(2), sub="sub-1"),
        spawned(t(3), sub="sub-2", turn="turn-2"),
    )

    assert list(upd.spawned) == ["sub-1"]
    assert upd.spawned["sub-1"]["child_session_id"] == "child-1"


def test_completed_counts_map_to_token_names(tmp_path):
    upd = update(
        tmp_path,
        user(t(0)),
        says(t(1), "x"),
        done(
            t(2),
            inputTokens=10,
            cachedReadTokens=4,
            cacheCreationTokens=3,
            outputTokens=5,
            reasoningTokens=2,
            costUsdTicks=10_000_000_000,
        ),
    )

    assert upd.usage == {
        "input_tokens": 10,
        "output_tokens": 5,
        "cache_read_tokens": 4,
        "cache_write_tokens": 3,
        "reasoning_tokens": 2,
    }
    assert gt.cost_usd(upd.cost) == 1.0


def test_error_kind_and_stop_reason_are_kept(tmp_path):
    upd = update(tmp_path, user(t(0)), done(t(1), stop="error", error="rate_limit"))

    assert (upd.status, upd.error) == ("error", "rate_limit")


def test_cancel_category_falls_back_to_cancel_trigger(tmp_path):
    by_category = update(tmp_path, user(t(0)), done(t(1), stop="cancelled", cancel="user"))
    trigger = done(t(1), stop="cancelled")
    trigger["params"]["_meta"]["cancelTrigger"] = "esc"

    by_trigger = update(tmp_path, user(t(0)), trigger)

    assert (by_category.cancel, by_trigger.cancel) == ("user", "esc")


def test_incomplete_usage_marks_incomplete_and_drops_cost(tmp_path):
    upd = update(
        tmp_path,
        user(t(0)),
        done(t(1), inputTokens=10, costUsdTicks=100, usageIsIncomplete=True),
    )

    assert (upd.incomplete, upd.cost, upd.usage) == (True, 0, {"input_tokens": 10})


def test_partial_cost_is_dropped(tmp_path):
    upd = update(tmp_path, user(t(0)), done(t(1), costUsdTicks=100, costIsPartial=True))

    assert (upd.cost, upd.incomplete) == (0, False)


def test_counts_that_are_not_counts_are_ignored(tmp_path):
    upd = update(
        tmp_path,
        user(t(0)),
        done(
            t(1),
            inputTokens="ten",
            outputTokens=-1,
            cachedReadTokens=True,
            cacheCreationTokens=1.5,
            reasoningTokens=None,
            costUsdTicks=-5,
        ),
    )

    assert (upd.usage, upd.cost) == ({}, 0)


def test_missing_counts_leave_usage_empty(tmp_path):
    upd = update(tmp_path, user(t(0)), done(t(1)))

    assert (upd.usage, upd.cost, upd.complete) == ({}, 0, True)


def test_no_completion_is_not_complete(tmp_path):
    assert update(tmp_path, user(t(0)), says(t(1), "x")).complete is False


def test_empty_file_gives_defaults(tmp_path):
    assert update(tmp_path) == gt.Update()


def test_missing_file_gives_defaults(tmp_path):
    assert gt.read_updates(tmp_path / "nope.jsonl", TID) == gt.Update()


def test_empty_turn_id_gives_defaults(tmp_path):
    upd = update(tmp_path, user(t(0)), says(t(1), "x"), done(t(2)), turn="")

    assert (upd.turn, upd.complete, upd.spawned, upd.lines) == (None, False, {}, 3)


def test_broken_middle_line_is_skipped(tmp_path):
    path = tmp_path / "u.jsonl"
    write(path, user(t(0)), says(t(1), "one"))
    with path.open("a") as fh:
        fh.write("{not json\n")
        fh.write(json.dumps(says(t(2), "two", started=2)) + "\n")

    upd = gt.read_updates(path, TID)

    assert ([s.text for s in upd.turn.steps], upd.lines) == (["one", "two"], 4)


def test_half_written_last_line_is_left_for_the_next_read(tmp_path):
    path = tmp_path / "u.jsonl"
    last = json.dumps(says(t(2), "two", started=2))
    write(path, user(t(0)), says(t(1), "one"), raw=last[:-5])

    first = gt.read_updates(path, TID)
    with path.open("a") as fh:
        fh.write(last[-5:] + "\n")
    second = gt.read_updates(path, TID)

    assert (first.lines, [s.text for s in first.turn.steps]) == (2, ["one"])
    assert (second.lines, [s.text for s in second.turn.steps]) == (3, ["one", "two"])


def test_turn_completed_with_no_user_line_and_no_steps_is_blocked(tmp_path):
    assert update(tmp_path, done(t(0), stop="cancelled")).blocked is True


def test_turn_completed_right_after_a_previous_turn_is_blocked(tmp_path):
    upd = update(
        tmp_path,
        user(t(0), "first"),
        says(t(1), "one"),
        done(t(2)),
        done(t(3), turn="turn-2", stop="cancelled"),
        turn="turn-2",
    )

    assert upd.blocked is True


def test_normal_turn_is_not_blocked(tmp_path):
    upd = update(tmp_path, user(t(0)), says(t(1), "x"), done(t(2)))

    assert upd.blocked is False


def test_normal_turn_after_a_previous_turn_is_not_blocked(tmp_path):
    upd = update(
        tmp_path,
        user(t(0), "first"),
        says(t(1), "one"),
        done(t(2)),
        user(t(3), "second", index=1),
        says(t(4), "two", turn="turn-2"),
        done(t(5), turn="turn-2"),
        turn="turn-2",
    )

    assert (upd.blocked, upd.turn.user_text) == (False, "second")


def test_turn_with_only_its_user_line_is_found_by_prompt_and_time(tmp_path):
    upd = update(tmp_path, user(t(0), "hello"), prompt="hello", since_ns=t(500))

    assert (upd.turn.user_text, upd.turn.steps, upd.model) == ("hello", [], MODEL)


def test_same_prompt_text_from_an_old_time_is_not_taken(tmp_path):
    upd = update(tmp_path, user(t(0), "hello"), prompt="hello", since_ns=t(60_000))

    assert upd.turn is None


def test_other_prompt_text_is_not_taken(tmp_path):
    upd = update(tmp_path, user(t(0), "hello"), prompt="bye", since_ns=t(0))

    assert upd.turn is None


def test_second_turn_in_the_file_is_not_ours(tmp_path):
    upd = update(
        tmp_path,
        user(t(0), "first"),
        says(t(10), "answer one"),
        user(t(100), "second", index=1),
        says(t(200), "working", turn="turn-2"),
    )

    assert [s.text for s in upd.turn.steps] == ["answer one"]
    assert (upd.newer_working, upd.complete) == (True, False)
    assert (upd.last_ns, upd.newer_ns) == (t(10), t(100))


def test_a_later_prompt_alone_is_not_working(tmp_path):
    """It can wait in line while the turn before it still runs."""
    upd = update(tmp_path, user(t(0), "first"), says(t(1), "answer"), user(t(2), "next", index=1))

    assert (upd.newer_working, upd.newer_ns) == (False, t(2))


def test_read_run_drops_copied_lines_before_since(tmp_path):
    path = write(
        tmp_path / "u.jsonl",
        user(t(0), "old"),
        says(t(1), "old answer"),
        user(t(100), "new"),
        says(t(101), "new answer"),
    )

    upd = gt.read_run(path, t(50))

    assert (upd.turn.user_text, [s.text for s in upd.turn.steps]) == ("new", ["new answer"])


def test_read_run_sums_usage_and_cost_of_several_turns(tmp_path):
    path = write(
        tmp_path / "u.jsonl",
        user(t(0)),
        done(t(1), turn="a", inputTokens=10, costUsdTicks=100),
        done(t(2), turn="b", inputTokens=5, costUsdTicks=50),
    )

    upd = gt.read_run(path)

    assert (upd.usage, upd.cost) == ({"input_tokens": 15}, 150)


@pytest.mark.parametrize("no_cost_first", [True, False], ids=["first", "last"])
def test_read_run_with_one_turn_without_cost_has_no_cost(tmp_path, no_cost_first):
    with_cost, without = done(t(1), turn="a", costUsdTicks=100), done(t(2), turn="b")
    lines = [without, with_cost] if no_cost_first else [with_cost, without]

    upd = gt.read_run(write(tmp_path / "u.jsonl", user(t(0)), *lines))

    assert upd.cost == 0


def test_read_run_since_with_sub_millisecond_digits_keeps_the_same_millisecond(tmp_path):
    path = write(tmp_path / "u.jsonl", user(t(5), "now"), says(t(6), "x"))

    upd = gt.read_run(path, t(5) + 400_000)

    assert upd.turn.user_text == "now"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1_700_000_000, 1_700_000_000 * 10**9),
        (1_700_000_000_123, 1_700_000_000_123 * 10**6),
        (1_700_000_000_123_456_789, 1_700_000_000_123_456_789),
        ("2023-11-14T22:13:20Z", 1_700_000_000 * 10**9),
        ("2023-11-14T23:13:20+01:00", 1_700_000_000 * 10**9),
        ("2023-11-14T22:13:20.123456789Z", 1_700_000_000 * 10**9 + 123_456_789),
        (iso(T0 + 987_654_321), T0 + 987_654_321),
        ("yesterday", 0),
        ("", 0),
        (None, 0),
        (True, 0),
        (-1, 0),
        (0, 0),
        (1e400, 0),
        (float("nan"), 0),
    ],
    ids=[
        "seconds",
        "ms",
        "ns",
        "rfc3339 z",
        "rfc3339 offset",
        "nine digits",
        "iso helper",
        "garbage",
        "empty",
        "none",
        "bool",
        "negative",
        "zero",
        "infinity",
        "nan",
    ],
)
def test_ns(value, expected):
    assert gt.ns(value) == expected


_ODD = [None, [], {}, "", -1, True, 1e400, 10**30, [[[1]]]]


def _slots(node, found):
    items = node.items() if isinstance(node, dict) else enumerate(node)
    for key, value in list(items):
        found.append((node, key))
        if isinstance(value, dict | list):
            _slots(value, found)
    return found


def _mutate(rng, line):
    line = copy.deepcopy(line)
    slots = _slots(line, [])
    for _ in range(rng.randrange(1, 4)):
        node, key = rng.choice(slots)
        value = node[key]
        if isinstance(value, str) and rng.random() < 0.5:
            node[key] = value[: rng.randrange(len(value) + 1)]
        else:
            node[key] = rng.choice(_ODD)
    return line


def test_random_odd_values_never_crash(tmp_path):
    rng = random.Random(0)
    lines = [
        user(t(0), "Do the work."),
        user(t(1), "More.", index=0),
        thinks(t(2), "hmm"),
        says(t(3), "ok", started=2),
        call(t(4), "c1", "read_file", path="a"),
        result(
            t(5), "c1", "body", {"type": "Bash", "output": list(b"hi"), "signal": "backgrounded"}
        ),
        call(t(6), "c2", started=3),
        result(t(7), "c2", raw=started_raw(), started=3),
        result(t(8), "c2", "no", {"error": "x", "message": "m"}, failed=True, started=3),
        spawned(t(9)),
        done(t(10), inputTokens=10, costUsdTicks=100, usageIsIncomplete=False),
    ]
    path = tmp_path / "u.jsonl"
    for _ in range(300):
        picked = {rng.randrange(len(lines)) for _ in range(rng.randrange(1, 5))}
        text = "".join(
            json.dumps(_mutate(rng, x) if i in picked else x) + "\n" for i, x in enumerate(lines)
        )
        path.write_text(text[: len(text) - rng.randrange(0, 40) * (rng.random() < 0.3)])

        for upd in (
            gt.read_updates(path, TID, "Do the work.", t(0)),
            gt.read_updates(path, "", "", 0),
            gt.read_run(path, t(0)),
        ):
            assert isinstance(upd, gt.Update)
