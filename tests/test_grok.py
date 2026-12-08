"""Grok CLI hooks, notes and worker, driven like the CLI drives them.

Hook payloads and transcript files follow the CLI's own source, through the builders in
grok_lines.py. The span builder is the shared one, so these tests check the CLI's data and rules.
"""

import copy
import os
from types import SimpleNamespace

import grok_lines as g
import pytest

from traceroot_grok import config, emit, grok, state

REAL_START = emit._start_recovery  # the isolated fixture replaces it

SID, TID, CTID = g.SID, g.TID, "child-turn"
MS = 1_000_000
SECOND = 10**9
MINUTE = 60 * SECOND
LONG = 30 * MINUTE


@pytest.fixture
def cli(isolated, exporter, clock, monkeypatch):
    """The Grok app, its home, a folder, the real transcript path, and a clock grok.py follows."""
    monkeypatch.setattr(
        grok,
        "time",
        SimpleNamespace(
            time_ns=lambda: clock[0],
            monotonic=lambda: clock[0] / 10**9,
            sleep=lambda s: clock.__setitem__(0, clock[0] + int(s * 10**9)),
        ),
    )
    home = isolated / "grok-home"
    monkeypatch.setenv("GROK_HOME", str(home))
    folder = isolated / "repo"
    folder.mkdir()
    path = g.transcript(home)
    g.append(path)  # a later turn of a session: the file is there when the prompt hook runs
    return SimpleNamespace(folder=folder, home=home, path=path, clock=clock, exp=exporter)


# ---------------------------------------------------------------------------
# Payloads and transcript lines
# ---------------------------------------------------------------------------


def base(scene):
    out = {"sessionId": SID, "cwd": str(scene.folder)}
    return {**out, "transcriptPath": str(scene.path)} if scene.path.exists() else out


def prompt(scene, **over):
    return {
        "hook_event_name": "UserPromptSubmit",
        "promptId": TID,
        "prompt": "Do the work.",
        **base(scene),
        **over,
    }


def end(scene, event="Stop", **over):
    reason = {"Stop": {"reason": "end_turn"}, "StopCancelled": {"reason": "user_interrupt"}}
    return {
        "hook_event_name": event,
        "promptId": TID,
        "lastAssistantMessage": "",
        **reason.get(event, {}),
        **base(scene),
        **over,
    }


def session_end(scene):
    return {"hook_event_name": "SessionEnd", "reason": "shutdown", **base(scene)}  # no promptId


def tick(scene, ms=1):
    scene.clock[0] += ms * MS
    return scene.clock[0]


def user(scene, text="Do the work.", index=0, model=g.MODEL):
    return g.user(tick(scene), text, index, model)


def says(scene, text, started=1, turn=TID):
    return g.says(tick(scene), text, started, turn)


def call(scene, cid, name="read_file", started=1, turn=TID, **args):
    return g.call(tick(scene), cid, name, started, turn, **args)


def result(scene, cid, text="", started=1, turn=TID, **kw):
    return g.result(tick(scene), cid, text, started=started, turn=turn, **kw)


def done(scene, turn=TID, **kw):
    return g.done(tick(scene), turn, **kw)


def write(scene, *lines, path=None):
    g.append(path or scene.path, *lines, mtime=scene.clock[0])


def notes():
    return state.list_notes()


def note():
    (one,) = notes()
    return one


def collect(scene, send=True):
    return grok.collect(scene.clock[0], scene.clock[0] / 10**9 + 60, None, send=send)


def work(scene):
    """One worker pass with a fresh pace, like a restarted worker."""
    return grok.collect(scene.clock[0], scene.clock[0] / 10**9 + 60, emit._Pace())


def resend(scene):
    emit._send_pending(config.load_config(), None, scene.clock[0] / 10**9 + 60)


def wait(scene, ns):
    scene.clock[0] += ns


def spans(scene, name):
    return [s for s in scene.exp.get_finished_spans() if s.name == name]


def llm_spans(scene):
    return sorted(
        (
            s
            for s in scene.exp.get_finished_spans()
            if s.attributes.get("openinference.span.kind") == "LLM"
        ),
        key=lambda s: s.start_time,
    )


def llm_counts(scene):
    keys = ("llm.token_count.prompt", "llm.token_count.completion")
    return [tuple(s.attributes.get(k) for k in keys) for s in llm_spans(scene)]


# ---------------------------------------------------------------------------
# Hooks write notes
# ---------------------------------------------------------------------------


def test_prompt_hook_saves_the_note(cli):
    grok.handle_hook(prompt(cli))

    assert {k: note()[k] for k in ("session", "turn", "prompt", "cwd", "transcript")} == {
        "session": SID,
        "turn": TID,
        "prompt": "Do the work.",
        "cwd": str(cli.folder),
        "transcript": str(cli.path),
    }


def test_first_prompt_hook_has_no_path_and_the_worker_finds_the_file_later(cli):
    cli.path.unlink()
    grok.handle_hook(prompt(cli))
    assert "transcriptPath" not in prompt(cli) and note()["transcript"] == ""

    write(cli, user(cli), says(cli, "one", started=1), says(cli, "two", started=2))
    write(cli, done(cli, inputTokens=100, outputTokens=10))
    grok.handle_hook(end(cli))
    work(cli)

    assert llm_counts(cli) == [(0, 0), (100, 10)]
    assert spans(cli, "Grok Turn")


def test_prompt_hook_without_key_saves_nothing(cli, monkeypatch):
    monkeypatch.delenv("TRACEROOT_API_KEY")

    grok.handle_hook(prompt(cli))

    assert notes() == []


def test_prompt_hook_off_saves_nothing(cli, monkeypatch):
    monkeypatch.setenv("TRACEROOT_ENABLED", "false")

    grok.handle_hook(prompt(cli))

    assert notes() == []


def test_prompt_hook_inside_a_subagent_saves_no_note_but_starts_the_worker(cli, monkeypatch):
    started = []
    monkeypatch.setattr(grok, "_start_worker", started.append)

    grok.handle_hook(prompt(cli, subagentType="explore", sessionId="child-1", promptId=CTID))

    assert notes() == []
    assert len(started) == 1


def test_end_hook_adds_the_end_to_the_note(cli):
    grok.handle_hook(prompt(cli))
    wait(cli, SECOND)

    grok.handle_hook(end(cli, "StopFailure", error="rate_limit", lastAssistantMessage="half"))

    assert {k: note()[k] for k in ("status", "error", "answer", "git")} == {
        "status": "error",
        "error": "rate_limit",
        "answer": "half",
        "git": ["o/r", "abc"],
    }


def test_end_hook_without_a_prompt_hook_makes_no_note(cli):
    """A turn copied into a fork, or from before the install, must give no trace."""
    grok.handle_hook(end(cli))

    assert notes() == []


def test_cancelled_end_hook_is_not_red(cli):
    grok.handle_hook(prompt(cli))

    grok.handle_hook(end(cli, "StopCancelled"))

    assert (note()["status"], note()["error"]) == ("cancelled", "user_interrupt")


def test_session_end_marks_the_session_and_waits_a_short_budget(cli, monkeypatch):
    monkeypatch.setattr(grok, "SESSION_END_WAIT_S", 0.05)
    grok.handle_hook(prompt(cli))

    began = cli.clock[0]
    grok.handle_hook(session_end(cli))

    assert note()["session_end"] is True
    assert cli.clock[0] - began <= int(grok.SESSION_END_WAIT_S * 2 * SECOND)


def test_session_end_touches_the_wake_file_again_after_saving_the_turn(cli, monkeypatch):
    monkeypatch.setattr(grok, "SESSION_END_WAIT_S", 0.05)
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "one"), done(cli, inputTokens=1))
    pending_at_touch = []
    touch = grok._touch_wake
    monkeypatch.setattr(
        grok, "_touch_wake", lambda: (pending_at_touch.append(bool(state.list_pending())), touch())
    )

    grok.handle_hook(session_end(cli))

    assert pending_at_touch == [False, True]


def test_tool_hook_wakes_the_worker(cli, monkeypatch):
    woken = []
    monkeypatch.setattr(grok, "_touch_wake", lambda: woken.append(True))
    grok.handle_hook(prompt(cli))
    woken.clear()

    grok.handle_hook({"hook_event_name": "PostToolUse", **base(cli), "toolName": "read_file"})

    assert woken == [True]


def test_session_end_gives_a_stopped_turn_two_seconds_for_its_tokens(cli):
    now = cli.clock[0]
    stopped = {"session_end": True, "status": "completed", "session_end_ns": now}
    assert not grok._session_closed(stopped, now + SECOND)
    assert grok._session_closed(stopped, now + 2 * SECOND)
    assert grok._session_closed({"session_end": True}, now)
    assert not grok._session_closed({"status": "completed"}, now + 10 * SECOND)


def test_subagent_end_event_never_ends_a_turn(cli):
    grok.handle_hook(prompt(cli))
    before = note()

    grok.handle_hook(
        end(
            cli,
            "StopFailure",
            subagentType="explore",
            sessionId="child-1",
            promptId=CTID,
            error="boom",
        )
    )

    assert note() == before


def test_shutdown_stop_does_nothing(cli, monkeypatch):
    """Only SessionEnd is the session end. The Stop with no turn id must not wait."""
    monkeypatch.setattr(grok, "SESSION_END_WAIT_S", 0.05)
    grok.handle_hook(prompt(cli))
    began = cli.clock[0]

    grok.handle_hook({"hook_event_name": "Stop", "reason": "shutdown", **base(cli)})

    assert "session_end" not in note()
    assert cli.clock[0] == began


def test_subagent_session_end_ends_nothing(cli):
    grok.handle_hook(prompt(cli))
    before = note()

    grok.handle_hook({**session_end(cli), "subagentType": "explore", "sessionId": "child-1"})

    assert note() == before


def test_session_end_budget_is_eight_seconds_or_the_job_limit(monkeypatch):
    monkeypatch.delenv(grok.SESSION_END_TIMEOUT_ENV, raising=False)
    assert grok._session_end_budget() == 0.5
    monkeypatch.setenv(grok.SESSION_END_TIMEOUT_ENV, "10000")
    assert grok._session_end_budget() == 8.0
    monkeypatch.setenv(grok.SESSION_END_TIMEOUT_ENV, "3000")
    assert grok._session_end_budget() == 2.0
    monkeypatch.setenv(grok.SESSION_END_TIMEOUT_ENV, "500")
    assert grok._session_end_budget() == 0.0


@pytest.mark.parametrize("payload", [{}, {"hook_event_name": "Stop"}, {"hook_event_name": 5}])
def test_broken_payload_never_raises(cli, payload):
    grok.handle_hook(payload)  # must not raise


@pytest.mark.parametrize("session", ["../x", "a/b", "*", ".."])
def test_a_session_id_with_a_path_in_it_finds_no_transcript(cli, session):
    write(cli, user(cli))
    for decoy in (
        cli.home / "sessions" / "x" / "updates.jsonl",
        cli.home / "sessions" / "updates.jsonl",
        g.transcript(cli.home, "a", "%2Frepo").parent / "b" / "updates.jsonl",
    ):
        write(cli, path=decoy)

    assert grok._find_transcript(SID) == str(cli.path)
    assert grok._find_transcript(session) == ""


# ---------------------------------------------------------------------------
# The worker builds and sends
# ---------------------------------------------------------------------------


def complete_turn(cli, input_tokens=100, output_tokens=10):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "working"))
    write(cli, done(cli, inputTokens=input_tokens, outputTokens=output_tokens))
    grok.handle_hook(end(cli, "Stop"))
    work(cli)


def test_completed_turn_is_one_trace(cli):
    complete_turn(cli)

    names = [s.name for s in cli.exp.accepted]
    assert sorted(names) == ["Grok Turn", "grok-code"]
    assert names[-1] == "Grok Turn"  # the root goes last
    assert spans(cli, "Grok Turn")[0].attributes["tag.grok"] is True
    assert state.list_pending() == []


def test_turn_without_tools_runs_from_the_prompt_hook_to_turn_completed(cli):
    began = cli.clock[0]
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "thinking"))
    wait(cli, 4 * SECOND)
    write(cli, done(cli, inputTokens=5))
    finished = cli.clock[0] // MS * MS
    grok.handle_hook(end(cli))
    wait(cli, 3 * SECOND)

    work(cli)

    root = spans(cli, "Grok Turn")[0]
    assert (root.start_time, root.end_time) == (began, finished)


def test_two_stops_or_no_stop_give_one_trace(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "working"), done(cli, inputTokens=5))
    grok.handle_hook(end(cli))
    grok.handle_hook(end(cli))

    work(cli)

    assert len(spans(cli, "Grok Turn")) == 1


def test_running_turn_under_a_minute_is_left_alone(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "working"), call(cli, "c1"))

    work(cli)

    assert cli.exp.attempts == []


def test_running_turn_over_a_minute_sends_live_steps_without_root(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "one"), call(cli, "c1"), result(cli, "c1", "out"))
    write(cli, says(cli, "two", started=2))
    wait(cli, 61 * SECOND)

    work(cli)

    names = [s.name for s in cli.exp.accepted]
    assert "Grok Turn" not in names
    assert "out" in [s.attributes.get("output.value") for s in cli.exp.accepted]


def test_live_send_is_not_repeated_within_30s(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "one"), call(cli, "c1"), result(cli, "c1", "out"))
    wait(cli, 61 * SECOND)
    pace = emit._Pace()
    grok.collect(cli.clock[0], cli.clock[0] / 10**9 + 60, pace)
    sent = len(cli.exp.attempts)

    grok.collect(cli.clock[0], cli.clock[0] / 10**9 + 60, pace)

    assert len(cli.exp.attempts) == sent


def test_newer_turn_working_makes_the_old_one_lost_after_a_quiet_minute(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "old"))
    write(cli, user(cli, "next", 1), says(cli, "new", turn="turn-2"))
    work(cli)
    assert spans(cli, "Grok Turn") == []  # still in its quiet minute

    wait(cli, 61 * SECOND)
    work(cli)

    assert spans(cli, "Grok Turn")[0].attributes["input.value"] == "Do the work."


def test_a_newer_prompt_alone_does_not_take_the_turn(cli):
    """It can wait in line while the turn before it still runs."""
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "old"))
    write(cli, user(cli, "next", 1))
    wait(cli, 61 * SECOND)

    work(cli)

    assert state.list_pending() == []


def test_session_end_closes_a_turn_with_no_end_at_once(cli, monkeypatch):
    monkeypatch.setattr(grok, "SESSION_END_WAIT_S", 0)
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "old"))
    grok.handle_hook(session_end(cli))

    work(cli)

    assert spans(cli, "Grok Turn")[0].attributes["input.value"] == "Do the work."


def test_silent_turn_is_sent_after_30_minutes(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "old"))
    wait(cli, LONG)

    work(cli)

    assert spans(cli, "Grok Turn")[0].attributes["input.value"] == "Do the work."


def test_lost_turn_has_no_tokens_and_is_not_red(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "old"))
    wait(cli, LONG)
    work(cli)

    root = spans(cli, "Grok Turn")[0]
    assert root.attributes["grok.turn.status"] == "unknown"
    assert root.status.status_code.name == "UNSET"


def test_lost_turn_that_goes_on_adds_to_the_same_trace(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "first"), call(cli, "c1"), result(cli, "c1", "one"))
    wait(cli, LONG)
    work(cli)
    # A lost send keeps the sent list and the key, so later steps join the same trace.
    assert list(state.STATE_ROOT.glob("*/sent-*"))

    write(cli, says(cli, "second", started=2), call(cli, "c2", started=2))
    write(cli, result(cli, "c2", "two", started=2))
    write(cli, done(cli, inputTokens=40, outputTokens=4))
    grok.handle_hook(end(cli))
    work(cli)

    stored = {(s.start_time, s.context.span_id): s for s in cli.exp.accepted}
    assert len({span_id for _, span_id in stored}) == len(stored)  # nothing twice
    assert len({s.context.trace_id for s in stored.values()}) == 1
    outputs = [s.attributes.get("output.value") for s in stored.values()]
    assert "one" in outputs and "two" in outputs


def test_turn_silent_for_30_minutes_is_not_lost_while_its_subagent_writes(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli, raw=g.started_raw())
    child(cli, status="running")
    wait(cli, 25 * MINUTE)
    write(cli, g.says(tick(cli), "still going", 2, CTID), path=child_path(cli))
    wait(cli, 6 * MINUTE)

    work(cli)
    assert (state.list_pending(), spans(cli, "Grok Turn")) == ([], [])

    wait(cli, LONG)
    work(cli)
    assert len(spans(cli, "Grok Turn")) == 1


def test_failed_send_is_retried_with_the_same_span_ids(cli):
    from opentelemetry.sdk.trace.export import SpanExportResult

    cli.exp.answer = SpanExportResult.FAILURE
    complete_turn(cli)
    assert len(state.list_pending()) == 1
    cli.exp.answer = SpanExportResult.SUCCESS

    resend(cli)

    first, second = cli.exp.attempts
    assert [(s.context.trace_id, s.context.span_id) for s in first] == [
        (s.context.trace_id, s.context.span_id) for s in second
    ]
    assert state.list_pending() == []


def test_no_new_lines_means_no_new_send(cli):
    complete_turn(cli)
    sent = len(cli.exp.attempts)

    work(cli)

    assert len(cli.exp.attempts) == sent


def test_prompt_another_hook_blocked_gives_no_trace_and_drops_the_note(cli):
    grok.handle_hook(prompt(cli))
    write(cli, done(cli, stop="cancelled", cancel="HookDenied"))

    work(cli)

    assert cli.exp.attempts == []
    assert notes() == []


def test_prompt_with_no_lines_and_no_answer_gives_no_trace_when_the_session_ends(cli, monkeypatch):
    monkeypatch.setattr(grok, "SESSION_END_WAIT_S", 0)
    grok.handle_hook(prompt(cli))
    grok.handle_hook(session_end(cli))
    wait(cli, 61 * SECOND)

    work(cli)

    assert cli.exp.attempts == []


# ---------------------------------------------------------------------------
# Tokens, cost, status and the incomplete mark
# ---------------------------------------------------------------------------


def test_total_goes_on_the_last_llm_span_and_the_others_say_zero(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "one", started=1), says(cli, "two", started=2))
    write(cli, done(cli, inputTokens=100, outputTokens=10))
    grok.handle_hook(end(cli))

    work(cli)

    assert llm_counts(cli) == [(0, 0), (100, 10)]


def test_cost_ticks_become_usd_on_the_last_llm_span(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "one"), done(cli, inputTokens=1, costUsdTicks=25_000_000_000))
    grok.handle_hook(end(cli))

    work(cli)

    assert spans(cli, "grok-code")[0].attributes["llm.cost.total"] == 2.5


def test_incomplete_total_is_sent_with_its_mark_and_no_cost(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "one"))
    write(cli, done(cli, inputTokens=7, usageIsIncomplete=True, costUsdTicks=10**10))
    grok.handle_hook(end(cli))

    work(cli)

    llm = spans(cli, "grok-code")[0]
    assert (llm.attributes["llm.token_count.prompt"], llm.attributes.get("llm.cost.total")) == (
        7,
        None,
    )
    assert spans(cli, "Grok Turn")[0].attributes["grok.incomplete"] is True


@pytest.mark.parametrize(
    ("stop", "status", "red"),
    [
        ("end_turn", "completed", False),
        ("cancelled", "cancelled", False),
        ("max_turn_requests", "cancelled", False),
        ("error", "error", True),
        ("rate_limit", "error", True),
        ("refusal", "error", True),
    ],
)
def test_stop_reason_sets_the_turn_status(cli, stop, status, red):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "one"), done(cli, stop=stop))
    grok.handle_hook(end(cli))

    work(cli)

    root = spans(cli, "Grok Turn")[0]
    assert root.attributes["grok.turn.status"] == status
    assert (root.status.status_code.name == "ERROR") is red


def test_error_turn_is_red_with_its_kind(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "one"), done(cli, stop="error", error="rate_limit"))
    grok.handle_hook(end(cli, "StopFailure", error="rate_limit"))

    work(cli)

    root = spans(cli, "Grok Turn")[0]
    assert root.status.status_code.name == "ERROR"
    assert root.attributes["grok.error_kind"] == "rate_limit"


def test_cancelled_turn_is_not_red_and_says_why(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "one"), done(cli, stop="cancelled", cancel="user_interrupt"))
    grok.handle_hook(end(cli, "StopCancelled"))

    work(cli)

    root = spans(cli, "Grok Turn")[0]
    assert root.status.status_code.name == "UNSET"
    assert root.attributes["grok.cancel_reason"] == "user_interrupt"


# ---------------------------------------------------------------------------
# Subagents and the token split
# ---------------------------------------------------------------------------


def child_path(cli, child="child-1", folder="%2Frepo"):
    return g.transcript(cli.home, child, folder)


def child(
    cli,
    counts=None,
    status="completed",
    prompt_text="look",
    answer="found",
    sub="sub-1",
    cid="child-1",
    folder="%2Frepo",
    **meta,
):
    """A subagent: its own session file, and the parent's meta.json for it."""
    g.save_meta(cli.home, tick(cli), sub, cid, status, prompt=prompt_text, **meta)
    lines = [
        g.user(tick(cli), prompt_text, model="grok-mini"),
        says(cli, answer, turn=CTID),
        call(cli, f"{cid}-t", turn=CTID),
        result(cli, f"{cid}-t", "hits", turn=CTID),
    ]
    if counts is not None:
        lines.append(done(cli, turn=CTID, **counts))
    write(cli, *lines, path=child_path(cli, cid, folder))


def finish_child(cli, counts, cid="child-1"):
    """The child's turn_completed, later than the parent's end."""
    write(cli, done(cli, turn=CTID, **counts), path=child_path(cli, cid))


def spawn(cli, cid="call-1", prompt_text="look", raw=None, failed=False, sub="sub-1"):
    """The parent's spawn_subagent call, its subagent_spawned line and its result."""
    write(
        cli,
        says(cli, "delegate", started=3),
        call(cli, cid, "spawn_subagent", started=3, prompt=prompt_text),
        g.spawned(tick(cli), sub, "child-1"),
    )
    if failed:
        write(cli, result(cli, cid, "boom", started=3, failed=True))
    else:
        write(cli, result(cli, cid, started=3, raw=raw or g.finished_raw(sub)))


def test_result_id_links_the_subagent_under_its_call(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli)
    child(cli, counts={"inputTokens": 30, "outputTokens": 3})
    write(cli, done(cli, inputTokens=100, outputTokens=10))
    grok.handle_hook(end(cli))

    work(cli)

    sub = spans(cli, "Grok Subagent")[0]
    task = spans(cli, "spawn_subagent")[0]
    assert sub.parent.span_id == task.context.span_id


def test_prompt_links_a_failed_call_with_no_id(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli, failed=True)
    child(cli, counts={"inputTokens": 1})
    write(cli, done(cli, inputTokens=10))
    grok.handle_hook(end(cli))

    work(cli)

    sub = spans(cli, "Grok Subagent")[0]
    assert sub.parent.span_id == spans(cli, "spawn_subagent")[0].context.span_id


def test_two_calls_one_subagent_links_none_and_goes_under_the_turn(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    write(
        cli,
        says(cli, "delegate", started=3),
        call(cli, "a", "spawn_subagent", started=3, prompt="look"),
        call(cli, "b", "spawn_subagent", started=3, prompt="look"),
        g.spawned(tick(cli)),
    )
    child(cli, counts={})
    write(cli, done(cli, inputTokens=10))
    grok.handle_hook(end(cli))

    work(cli)

    sub = spans(cli, "Grok Subagent")[0]
    assert sub.parent.span_id == spans(cli, "Grok Turn")[0].context.span_id


def test_child_uses_its_own_model(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli)
    child(cli, counts={}, effective_model_id="grok-mini")
    write(cli, done(cli, inputTokens=10))
    grok.handle_hook(end(cli))

    work(cli)

    assert [s.name for s in spans(cli, "Grok Subagent")] == ["Grok Subagent"]
    assert {s.name for s in cli.exp.accepted} >= {"grok-mini"}


def test_failed_subagent_is_red_with_its_error(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli)
    child(cli, counts={"inputTokens": 1}, status="failed", error="model unavailable")
    write(cli, done(cli, inputTokens=10))
    grok.handle_hook(end(cli))

    work(cli)

    sub = spans(cli, "Grok Subagent")[0]
    assert (sub.status.status_code.name, sub.status.description) == ("ERROR", "model unavailable")


def split_turn(cli, parent, own, late=False, **done_fields):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli)
    child(cli, counts=None if late else own)
    write(cli, done(cli, **parent, **done_fields))
    grok.handle_hook(end(cli))
    if late:
        wait(cli, SECOND)
        finish_child(cli, own)
    work(cli)


@pytest.mark.parametrize(
    ("parent", "own", "fields", "late", "expected"),
    [
        (
            {"inputTokens": 100, "outputTokens": 10},
            {"inputTokens": 30, "outputTokens": 3},
            {},
            False,
            ((70, 7), (30, 3)),
        ),
        (
            {"inputTokens": 100, "outputTokens": 10},
            {"inputTokens": 30, "outputTokens": 3},
            {"usageIsIncomplete": True},
            True,
            ((100, 10), (30, 3)),
        ),
        (
            {"inputTokens": 100, "outputTokens": 10},
            {},
            {},
            False,
            ((100, 10), (0, 0)),
        ),
        (
            {"inputTokens": 10, "outputTokens": 1},
            {"inputTokens": 30, "outputTokens": 3},
            {},
            False,
            ((10, 1), (0, 0)),
        ),
    ],
    ids=["not-marked", "marked-late", "no-own-count", "below-zero"],
)
def test_subagent_split(cli, parent, own, fields, late, expected):
    split_turn(cli, parent, own, late=late, **fields)

    parent_span = sorted(spans(cli, "grok-code"), key=lambda s: s.start_time)[-1]
    child_span = sorted(spans(cli, "grok-mini"), key=lambda s: s.start_time)[-1]
    got = tuple(
        (s.attributes.get("llm.token_count.prompt"), s.attributes.get("llm.token_count.completion"))
        for s in (parent_span, child_span)
    )
    assert got == expected


def test_split_keeps_the_cli_total(cli):
    split_turn(
        cli, {"inputTokens": 100, "outputTokens": 10}, {"inputTokens": 30, "outputTokens": 3}
    )

    counts = [s.attributes.get("llm.token_count.prompt") or 0 for s in cli.exp.accepted]
    assert sum(counts) == 100


def test_cost_is_split_like_tokens(cli):
    split_turn(
        cli,
        {"inputTokens": 100, "costUsdTicks": 25_000_000_000},
        {"inputTokens": 30, "costUsdTicks": 10_000_000_000},
    )

    parent = sorted(spans(cli, "grok-code"), key=lambda s: s.start_time)[-1]
    child_span = sorted(spans(cli, "grok-mini"), key=lambda s: s.start_time)[-1]
    assert (parent.attributes["llm.cost.total"], child_span.attributes["llm.cost.total"]) == (
        1.5,
        1.0,
    )


@pytest.mark.parametrize(
    ("parent", "own", "fields"),
    [
        ({"inputTokens": 100}, {"inputTokens": 30}, {}),
        (
            {"inputTokens": 100, "costUsdTicks": 25_000_000_000},
            {"inputTokens": 30, "costUsdTicks": 10_000_000_000},
            {"usageIsIncomplete": True},
        ),
    ],
    ids=["no-cost", "incomplete"],
)
def test_unknown_cost_gives_no_cost_on_parent_or_child(cli, parent, own, fields):
    split_turn(cli, parent, own, **fields)

    assert llm_spans(cli)
    assert all("llm.cost.total" not in s.attributes for s in llm_spans(cli))


def test_cost_that_cannot_be_split_is_not_sent(cli):
    split_turn(cli, {"inputTokens": 100, "costUsdTicks": 25_000_000_000}, {"inputTokens": 30})

    assert "llm.cost.total" not in spans(cli, "grok-code")[0].attributes


def test_resumed_subagent_shows_only_the_new_run(cli):
    write(
        cli,
        user(cli, "look", model="grok-mini"),
        says(cli, "old answer", turn=CTID),
        done(cli, turn=CTID),
        path=child_path(cli),
    )
    wait(cli, 10 * SECOND)
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli)
    child(cli, counts={}, answer="new answer")
    write(cli, done(cli, inputTokens=10))
    grok.handle_hook(end(cli))

    work(cli)

    assert spans(cli, "Grok Subagent")[0].attributes["output.value"] == "new answer"


def test_subagent_in_another_folder_is_found_by_its_session_id(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli)
    child(cli, counts={"inputTokens": 1}, folder="%2Fworktree")
    write(cli, done(cli, inputTokens=10))
    grok.handle_hook(end(cli))

    work(cli)

    assert spans(cli, "Grok Subagent")[0].attributes["output.value"] == "found"


def test_background_child_never_seen_at_work_gets_a_minute(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli, raw=g.started_raw())
    g.save_meta(cli.home, tick(cli), status="running")  # no session file yet
    write(cli, done(cli, inputTokens=10))
    grok.handle_hook(end(cli))
    work(cli)
    assert spans(cli, "Grok Turn") == []

    wait(cli, 61 * SECOND)
    work(cli)
    resend(cli)

    assert len(spans(cli, "Grok Turn")) == 1


def background_turn(cli):
    """The parent has ended while its background subagent still runs."""
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli, raw=g.started_raw())
    child(cli, status="running")
    write(cli, done(cli, inputTokens=10))
    grok.handle_hook(end(cli))
    work(cli)


def test_session_end_closes_a_background_child_that_still_runs(cli, monkeypatch):
    monkeypatch.setattr(grok, "SESSION_END_WAIT_S", 0)
    background_turn(cli)
    assert spans(cli, "Grok Turn") == []

    grok.handle_hook(session_end(cli))
    work(cli)
    resend(cli)

    assert len(spans(cli, "Grok Turn")) == 1
    assert state.list_pending() == []


def test_background_child_still_running_holds_the_root_then_sends_all_its_steps(cli):
    background_turn(cli)
    assert spans(cli, "Grok Turn") == []

    wait(cli, 2 * MINUTE)
    write(
        cli,
        g.says(tick(cli), "second", 2, CTID),
        g.says(tick(cli), "third", 3, CTID),
        done(cli, turn=CTID, inputTokens=1),
        path=child_path(cli),
    )
    g.save_meta(cli.home, cli.clock[0] - 2 * MINUTE, status="completed", prompt="look")
    resend(cli)

    assert len(spans(cli, "Grok Turn")) == 1
    outputs = [s.attributes.get("output.value") for s in spans(cli, "Grok Subagent")]
    assert outputs == ["third"]
    child_steps = {s.attributes.get("output.value") for s in cli.exp.accepted}
    assert {"hits", "second"} <= child_steps


def test_background_child_that_keeps_writing_is_not_closed_early(cli):
    background_turn(cli)

    for n in range(3):
        wait(cli, 20 * MINUTE)  # 20, 40 and 60 minutes after the parent ended
        write(cli, g.says(tick(cli), f"more {n}", 2 + n, CTID), path=child_path(cli))
        resend(cli)
        assert spans(cli, "Grok Turn") == []

    wait(cli, 31 * MINUTE)
    resend(cli)

    assert len(spans(cli, "Grok Turn")) == 1


def test_a_newer_pending_copy_still_gets_its_children_closed(cli):
    """A worker can save a newer revision between our read and our write."""
    background_turn(cli)
    (stale,) = state.list_pending()
    fresh = copy.deepcopy(stale)
    fresh["revision"] = int(stale.get("revision") or 0) + 1
    state.replace_pending(SID, TID, fresh)  # another worker got there first

    assert grok._save(stale, grok._close) is True

    saved = state.load_pending(SID, TID)
    assert saved["revision"] == fresh["revision"]
    assert "subagent_wait" not in saved
    assert all(sub.get("over") for sub in grok._children(saved["turn"]))


# ---------------------------------------------------------------------------
# Starting and waking the worker
# ---------------------------------------------------------------------------


def test_worker_command_carries_recover_and_its_uv_cache(cli, monkeypatch):
    calls = []
    monkeypatch.setattr(emit, "_spawn_hook", lambda command, *a, **k: calls.append((command, k)))
    monkeypatch.setattr(emit, "_start_recovery", REAL_START)
    state.ensure_root()

    emit._start_recovery(config.load_config())

    ((command, kw),) = calls
    assert command.count("--recover") == 2
    assert "--grok" not in command
    assert kw["env"]["UV_CACHE_DIR"].endswith("traceroot-uv")


@pytest.mark.parametrize(("touched", "woken", "slept"), [(True, True, 0), (False, False, 15)])
def test_worker_sleep_wakes_for_a_touch_made_after_the_pass_began(
    tmp_path, monkeypatch, touched, woken, slept
):
    wake = tmp_path / ".wake"
    wake.touch()
    seen = emit._wake_time(wake)
    if touched:
        os.utime(wake, ns=(seen + SECOND, seen + SECOND))
    now = [0.0]
    monkeypatch.setattr(emit.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(emit.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))

    assert emit._worker_sleep(15, wake, seen) is woken
    assert now[0] == slept


def test_session_end_stop_gives_up_after_its_budget(cli, monkeypatch):
    """A hanging server or a slow worker must not hold the hook past its 5 s."""
    monkeypatch.setattr(grok, "SESSION_END_WAIT_S", 0.1)
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "one"), done(cli, inputTokens=1))

    began = cli.clock[0]
    grok.handle_hook(session_end(cli))

    assert cli.clock[0] - began <= int(grok.SESSION_END_WAIT_S * 2 * SECOND)
    assert [r["key"] for r in state.list_pending()] == [TID]  # saved, for the worker


# ---------------------------------------------------------------------------
# Notes live until their turn is complete, and lost turns stay bounded
# ---------------------------------------------------------------------------


def test_completed_turn_drops_its_note(cli):
    complete_turn(cli)

    assert notes() == []


def test_a_sent_lost_turn_does_not_keep_the_worker_alive(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "old"))
    wait(cli, LONG)

    assert work(cli) is False
    sent = len(cli.exp.attempts)
    assert work(cli) is False  # no new lines: the worker has nothing to do
    assert len(cli.exp.attempts) == sent


def test_a_lost_note_keeps_its_time_and_prunes(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "old"))
    wait(cli, LONG)
    work(cli)
    kept = note()["updated_ns"]

    work(cli)
    assert note()["updated_ns"] == kept

    state.prune_notes(cli.clock[0] + 7 * 24 * 3600 * SECOND)
    assert notes() == []


def test_end_hook_reads_git_from_the_cli_folder(cli, monkeypatch):
    seen = {}

    def fake(payload, st):
        seen.update(payload)
        return ("o/r", "abc")

    monkeypatch.setattr(emit, "_resolve_git", fake)
    grok.handle_hook(prompt(cli))
    grok.handle_hook(end(cli))

    assert seen["workspace_roots"] == [str(cli.folder)]


def test_normal_stop_saves_no_error_and_a_lost_turn_has_its_answer_and_no_error_kind(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))

    grok.handle_hook(end(cli, "Stop", lastAssistantMessage="the answer"))
    assert note()["error"] == ""
    wait(cli, LONG)
    work(cli)

    root = spans(cli, "Grok Turn")[0]
    assert root.attributes["output.value"] == "the answer"
    assert "grok.error_kind" not in root.attributes


def test_lost_error_turn_keeps_its_error_kind(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "half"))
    grok.handle_hook(end(cli, "StopFailure", error="rate_limit"))
    wait(cli, LONG)
    work(cli)

    root = spans(cli, "Grok Turn")[0]
    assert root.status.status_code.name == "ERROR"
    assert root.attributes["grok.error_kind"] == "rate_limit"


def test_lost_cancelled_turn_says_why(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli), says(cli, "half"))
    grok.handle_hook(end(cli, "StopCancelled"))
    wait(cli, LONG)
    work(cli)

    root = spans(cli, "Grok Turn")[0]
    assert root.status.status_code.name == "UNSET"
    assert root.attributes["grok.cancel_reason"] == "user_interrupt"


def test_subagent_stop_without_a_turn_id_does_not_end_the_session(cli):
    grok.handle_hook(prompt(cli))
    payload = {"hook_event_name": "Stop", "subagentType": "explore", **base(cli)}

    grok.handle_hook(payload)

    assert "session_end" not in note()


def test_stop_ns_does_not_take_a_newer_prompt_time(cli):
    begun = cli.clock[0]
    write(cli, user(cli), says(cli, "old"), user(cli, "next", 1))
    upd = grok._gt.read_updates(cli.path, TID, "Do the work.", begun)
    saved = {"transcript": str(cli.path), "updated_ns": 5}

    assert upd.newer_ns
    assert grok._stop_ns(saved, upd, lost=False) < cli.path.stat().st_mtime_ns


def test_stop_ns_of_a_complete_turn_is_its_turn_completed_time(cli):
    begun = cli.clock[0]
    write(cli, user(cli), says(cli, "old"), done(cli, inputTokens=1))
    finished = cli.clock[0] // MS * MS
    wait(cli, 5 * SECOND)
    write(cli, g.says(tick(cli), "late", 2, CTID))  # a later line, like a subagent's end
    upd = grok._gt.read_updates(cli.path, TID, "Do the work.", begun)

    assert grok._stop_ns({"transcript": str(cli.path)}, upd, lost=False) == finished


@pytest.fixture
def finished_child_turn(cli):
    grok.handle_hook(prompt(cli))
    write(cli, user(cli))
    spawn(cli)
    child(cli, counts={"inputTokens": 30, "outputTokens": 3})
    write(cli, done(cli, inputTokens=100, outputTokens=10))
    grok.handle_hook(end(cli))


def test_child_span_identity(cli, finished_child_turn):
    work(cli)
    (sub,) = spans(cli, "Grok Subagent")
    assert {k: v for k, v in sub.attributes.items() if k.startswith("grok.")} == {
        "grok.subagent.id": "sub-1",
        "grok.subagent.type": "explore",
        "grok.subagent.status": "completed",
    }
    assert sub.attributes["session.id"] == SID
    assert "tag.grok" not in sub.attributes


def test_child_span_input_and_output(cli, finished_child_turn):
    work(cli)
    (sub,) = spans(cli, "Grok Subagent")
    assert (sub.attributes["input.value"], sub.attributes["output.value"]) == ("look", "found")
    assert {s.context.trace_id for s in cli.exp.accepted} == {sub.context.trace_id}


def test_child_tool_has_output_and_call_id(cli, finished_child_turn):
    work(cli)
    (tool,) = spans(cli, "read_file")
    assert (tool.attributes["output.value"], tool.attributes["gen_ai.tool.call.id"]) == (
        "hits",
        "child-1-t",
    )
    assert tool.end_time - tool.start_time == MS


def test_retry_keeps_child_tree_after_file_deleted(cli, finished_child_turn):
    from opentelemetry.sdk.trace.export import SpanExportResult

    cli.exp.answer = SpanExportResult.FAILURE
    work(cli)
    child_path(cli).unlink()
    cli.exp.answer = SpanExportResult.SUCCESS

    resend(cli)

    first, second = cli.exp.attempts
    assert [(s.context, s.start_time) for s in second] == [(s.context, s.start_time) for s in first]
    (sub,) = spans(cli, "Grok Subagent")
    (task,) = spans(cli, "spawn_subagent")
    assert (sub.parent.span_id, sub.attributes["output.value"]) == (task.context.span_id, "found")
    assert state.list_pending() == []


def test_old_pending_turn_without_subagent_still_sends(cli, finished_child_turn):
    collect(cli, send=False)
    (record,) = state.list_pending()
    steps = record["turn"]["steps"]
    for step in steps:
        for tool in step["tool_calls"]:
            tool.pop("subagent", None)
    state.replace_pending(SID, TID, record)

    resend(cli)

    assert {span.name for span in cli.exp.accepted} == {"Grok Turn", "spawn_subagent", "grok-code"}


def test_background_retry_uses_frozen_child(cli):
    from opentelemetry.sdk.trace.export import SpanExportResult

    background_turn(cli)
    finish_child(cli, {"inputTokens": 1})
    g.save_meta(cli.home, cli.clock[0], status="completed", prompt="look")
    cli.exp.attempts.clear()  # only the sends of the finished turn count here
    cli.exp.answer = SpanExportResult.FAILURE
    resend(cli)
    child_path(cli).unlink()
    cli.exp.answer = SpanExportResult.SUCCESS

    resend(cli)

    first, second = cli.exp.attempts
    assert [(s.context, s.start_time) for s in first] == [(s.context, s.start_time) for s in second]
    assert spans(cli, "Grok Subagent")[0].attributes["output.value"] == "found"


def test_expiring_worker_hands_off_child_wait(cli, worker_clock, monkeypatch):
    background_turn(cli)
    started = []

    def start(cfg):
        with emit._worker_lock(cfg) as acquired:
            assert acquired
            started.extend(r["key"] for r in state.list_pending())

    monkeypatch.setattr(emit, "_start_recovery", start)
    monkeypatch.setattr(emit, "_WORKER_BUDGET_S", 10)

    emit.run_recovery()

    assert started == [TID]
    assert "Grok Turn" not in {s.name for s in cli.exp.accepted}  # the root waits for the child
