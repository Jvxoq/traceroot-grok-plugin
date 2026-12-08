"""Shared delivery through the Grok shell hooks and worker."""

import threading

import grok_lines as g
import pytest
from opentelemetry.sdk.trace.export import SpanExportResult

from traceroot_grok import config, emit, spans, state


@pytest.fixture(autouse=True)
def _setup(isolated, exporter):
    pass


def kind(span):
    return span.attributes.get("openinference.span.kind")


def by_kind(exporter, name):
    return [span for span in exporter.accepted if kind(span) == name]


def full_turn(shell):
    shell.begin("g1", "Run it and list the folder.")
    shell.write(
        "g1",
        g.call(shell.now(), "shell", "execute_command", turn="g1", command="ls"),
        g.result(shell.now(), "shell", "hello", turn="g1"),
        g.call(shell.now(), "glob", "glob", turn="g1", pattern="*.py"),
        g.result(shell.now(), "glob", "main.py", turn="g1"),
    )
    shell.finish("g1", "The folder has main.py.")


@pytest.fixture
def sent(shell, exporter):
    full_turn(shell)
    shell.collect()
    return exporter.accepted


def test_full_turn_sends_one_agent_two_llm_and_two_tool_spans(sent):
    assert sorted(s.name for s in sent) == [
        "Grok Turn",
        "execute_command",
        "glob",
        "grok-code",
        "grok-code",
    ]


def test_full_turn_agent_span_has_prompt_in_and_final_answer_out(exporter, sent):
    (root,) = by_kind(exporter, "AGENT")
    assert (root.attributes["input.value"], root.attributes["output.value"]) == (
        "Run it and list the folder.",
        "The folder has main.py.",
    )


def test_full_turn_shell_tool_span_has_output_and_call_id(exporter, sent):
    tool = next(s for s in by_kind(exporter, "TOOL") if s.name == "execute_command")
    assert (tool.attributes["output.value"], tool.attributes["gen_ai.tool.call.id"]) == (
        "hello",
        "shell",
    )


def test_full_turn_tool_spans_nest_under_first_llm_span(exporter, sent):
    first = min(by_kind(exporter, "LLM"), key=lambda s: s.start_time)
    assert {s.parent.span_id for s in by_kind(exporter, "TOOL")} == {first.context.span_id}


def test_full_turn_llm_spans_use_model_name(exporter, sent):
    assert [s.name for s in by_kind(exporter, "LLM")] == ["grok-code", "grok-code"]


def test_repeat_stop_keeps_pending_turn(exporter, shell):
    exporter.answer = SpanExportResult.FAILURE
    full_turn(shell)
    shell.collect()
    shell.hook("Stop", "g1")
    exporter.answer = SpanExportResult.SUCCESS

    shell.turn("g2", "next")

    assert [s.attributes["output.value"] for s in by_kind(exporter, "TOOL")] == ["hello", "main.py"]


def test_retry_cap_per_stop(exporter, shell, monkeypatch):
    monkeypatch.setattr(emit, "_RETRY_PER_STOP", 2)
    exporter.answer = SpanExportResult.FAILURE
    for n in range(3):
        shell.turn(f"g{n}", f"old {n}")
    exporter.answer = SpanExportResult.SUCCESS

    shell.turn("g9", "now")
    assert root_inputs(exporter.accepted) == ["now", "old 0", "old 1"]
    emit._send_pending(config.load_config(), None, emit.time.monotonic() + 60)
    assert root_inputs(exporter.accepted) == ["now", "old 0", "old 1", "old 2"]


def test_worker_retries_pending_without_stop(exporter, shell, worker_clock, monkeypatch):
    exporter.answer = SpanExportResult.FAILURE
    shell.turn("retry", "Question")
    assert [r["key"] for r in state.list_pending()] == ["retry"]

    real_sleep = emit.time.sleep

    def collector_recovers(delay):
        exporter.answer = SpanExportResult.SUCCESS
        real_sleep(delay)

    monkeypatch.setattr(emit.time, "sleep", collector_recovers)
    emit.run_recovery()

    assert state.list_pending() == []
    assert [[s.context for s in batch] for batch in exporter.attempts] == [
        [s.context for s in exporter.accepted]
    ] * 3


def test_worker_respects_active_worker(exporter, shell, worker_clock):
    shell.begin("lost", "First question")
    shell.finish("lost", "the answer")
    with emit._worker_lock(config.load_config()):
        emit.run_recovery()
    assert exporter.attempts == []
    assert worker_clock == []


def test_out_of_time_skips_retries(exporter, shell):
    exporter.answer = SpanExportResult.FAILURE
    shell.turn("g1", "old")
    exporter.answer = SpanExportResult.SUCCESS
    shell.begin("g2", "now")
    shell.finish("g2", "answer")

    shell.collect(budget=emit._SEND_TIMEOUT_S)

    assert (root_inputs(exporter.accepted), [r["key"] for r in state.list_pending()]) == (
        ["now"],
        ["g1"],
    )


def test_no_span_ends_before_it_starts_and_children_fit_in_root(exporter, sent):
    for s in sent:
        assert s.end_time >= s.start_time
    root = by_kind(exporter, "AGENT")[0]
    for s in sent:
        if s is not root:
            assert s.start_time >= root.start_time
            assert s.end_time <= root.end_time


def root_inputs(batch):
    return [s.attributes[spans.OI["INPUT"]] for s in batch if kind(s) == "AGENT"]


@pytest.mark.parametrize(
    ("attribute", "failure"),
    [
        pytest.param("answer", SpanExportResult.FAILURE, id="failed-export"),
        pytest.param("raises", ConnectionError("network is unreachable"), id="connection-error"),
    ],
)
def test_failed_send_resent_next_stop(exporter, shell, monkeypatch, attribute, failure):
    with monkeypatch.context() as patch:
        patch.setattr(exporter, attribute, failure)
        shell.turn("g1", "first")

    shell.turn("g2", "second")

    assert root_inputs(exporter.get_finished_spans()) == ["second", "first"]


def test_hung_send_resent_next_stop(exporter, shell, monkeypatch):
    """A post that never answers (DNS stall) must give up and keep the turn."""
    monkeypatch.setattr(emit, "_SEND_TIMEOUT_S", 0.05)
    release = threading.Event()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(exporter, "export", lambda s: release.wait())
            shell.turn("g1", "first")
        shell.turn("g2", "second")
    finally:
        release.set()

    assert root_inputs(exporter.get_finished_spans()) == ["second", "first"]


def test_resend_keeps_span_ids(exporter, shell):
    """Same ids on resend: the server upserts by id, so a resend never duplicates."""
    exporter.answer = SpanExportResult.FAILURE
    shell.turn("g1", "first")
    failed = {(s.context.trace_id, s.context.span_id) for s in exporter.attempts[0]}
    exporter.answer = SpanExportResult.SUCCESS

    shell.turn("g2", "second")

    resent = {
        (s.context.trace_id, s.context.span_id)
        for s in exporter.get_finished_spans()
        if s.context.trace_id == next(iter(failed))[0]
    }
    assert resent == failed


def test_turns_get_distinct_trace_ids(exporter, shell):
    """Seeded ids must still differ per turn, or two turns would overwrite each other."""
    shell.turn("g1", "first")
    shell.turn("g2", "second")

    roots = by_kind(exporter, "AGENT")
    assert len({s.context.trace_id for s in roots}) == 2


def test_accepted_turn_not_resent(exporter, shell):
    shell.turn("g1", "first")

    shell.turn("g2", "second")

    assert [root_inputs(batch) for batch in exporter.attempts] == [["first"], ["second"]]


def test_offline_stop_tries_once(exporter, shell):
    """Offline: one failed post per stop, not one per stored turn."""
    exporter.answer = SpanExportResult.FAILURE
    shell.turn("g1", "first")
    shell.turn("g2", "second")

    shell.turn("g3", "third")

    assert [root_inputs(batch) for batch in exporter.attempts] == [
        ["first"],
        ["second"],
        ["third"],
    ]


def test_other_conversation_turn_resent(exporter, shell):
    """The last turn of a closed conversation still goes out on a stop elsewhere."""
    exporter.answer = SpanExportResult.FAILURE
    shell.turn("g1", "first")
    exporter.answer = SpanExportResult.SUCCESS

    shell.turn("h1", "elsewhere", session="c2")

    assert root_inputs(exporter.get_finished_spans()) == ["elsewhere", "first"]


def test_exporter_closed_after_each_send(exporter, shell):
    exporter.raises = ConnectionError("network is unreachable")
    shell.turn("g1", "first")
    exporter.raises = None
    shell.turn("g2", "second")

    assert exporter.open == 0


def test_spans_carry_tree_paths(exporter, sent):
    """The backend places each span in the tree from these paths."""
    root = by_kind(exporter, "AGENT")[0]
    llm = min(by_kind(exporter, "LLM"), key=lambda s: s.start_time)
    tool = next(s for s in by_kind(exporter, "TOOL") if s.name == "execute_command")
    hexid = lambda s: format(s.context.span_id, "016x")  # noqa: E731

    assert (
        tuple(tool.attributes["traceroot.span.path"]),
        tuple(tool.attributes["traceroot.span.ids_path"]),
    ) == (("Grok Turn", "grok-code", "execute_command"), (hexid(root), hexid(llm)))


def test_git_on_every_span(sent):
    assert {
        (s.attributes["traceroot.git.repo"], s.attributes["traceroot.git.ref"]) for s in sent
    } == {("o/r", "abc")}


def test_rejected_turn_does_not_block_others(exporter, shell, monkeypatch):
    """A turn the server always refuses (too large) must not hold back the turns behind it."""
    real_export = exporter.export

    def export(batch):
        if "huge" in root_inputs(batch):
            exporter.attempts.append(list(batch))
            return SpanExportResult.FAILURE
        return real_export(batch)

    monkeypatch.setattr(exporter, "export", export)
    shell.turn("g1", "huge")
    exporter.answer = SpanExportResult.FAILURE
    shell.turn("g2", "lost")
    exporter.answer = SpanExportResult.SUCCESS

    shell.turn("g3", "now")
    shell.turn("g4", "next")

    assert root_inputs(exporter.get_finished_spans()) == ["now", "next", "lost"]


def test_broken_record_does_not_block_others(exporter, shell, clock):
    """A pending file that cannot be rebuilt must not stop the hook or block other turns."""
    cfg = config.load_config()
    with state.conversation_lock("c9"):
        state.save_pending(
            "c9",
            "bad",
            {"conversation_id": "c9", "key": "bad", "stop_ns": clock[0], "dest": emit._dest(cfg)},
        )
    exporter.answer = SpanExportResult.FAILURE
    shell.turn("g1", "lost")
    exporter.answer = SpanExportResult.SUCCESS

    shell.turn("g2", "now")
    shell.turn("g3", "next")

    assert root_inputs(exporter.get_finished_spans()) == ["now", "next", "lost"]


def test_other_api_key_turn_not_resent(exporter, shell, monkeypatch):
    """A turn stored under one project's key must never be sent with another project's key."""
    exporter.answer = SpanExportResult.FAILURE
    shell.turn("g1", "project x")
    exporter.answer = SpanExportResult.SUCCESS
    monkeypatch.setenv("TRACEROOT_API_KEY", "other-key")

    shell.turn("g2", "project y")

    assert root_inputs(exporter.get_finished_spans()) == ["project y"]


@pytest.mark.parametrize("where", ["env", "file"])
def test_disabled_sends_nothing(exporter, shell, monkeypatch, where):
    """The switch for every folder. test_config.py covers the one for a single folder."""
    if where == "env":
        monkeypatch.setenv("TRACEROOT_ENABLED", "false")
    else:
        config.CONFIG_FILE.write_text('{"enabled": false}')

    shell.turn("g1", "secret")

    assert (exporter.attempts, state.list_notes(), state.list_pending()) == ([], [], [])


def export_with_host(monkeypatch, host):
    monkeypatch.setenv("TRACEROOT_PLUGIN_DEBUG", "1")
    monkeypatch.setenv("TRACEROOT_HOST_URL", host)
    return emit._export(config.load_config(), ["span"])


def debug_text():
    log = state.STATE_ROOT / "debug.log"
    return log.read_text() if log.exists() else ""


@pytest.mark.parametrize("host", ["http://traceroot.example.com", "HTTP://Traceroot.Example.COM"])
def test_plain_http_remote_host_warns_and_still_sends(host, exporter, monkeypatch):
    assert export_with_host(monkeypatch, host) is True

    assert len(exporter.attempts) == 1
    text = debug_text()
    assert "not https" in text
    assert "test-key" not in text
    assert "example.com" not in text


@pytest.mark.parametrize(
    "host",
    [
        "https://app.traceroot.ai",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://[::1]:8000",
        "http://[bad",
    ],
)
def test_no_cleartext_warning_for_https_local_or_malformed_host(host, exporter, monkeypatch):
    assert export_with_host(monkeypatch, host) is True

    assert len(exporter.attempts) == 1
    assert "not https" not in debug_text()


def test_resend_keeps_token_counts(exporter, shell):
    exporter.answer = SpanExportResult.FAILURE
    shell.begin("retry", "prompt")
    shell.finish("retry", "answer", inputTokens=90, outputTokens=7)
    shell.collect()
    exporter.answer = SpanExportResult.SUCCESS

    shell.turn("new", "another prompt")

    totals = [
        (
            s.name,
            s.attributes.get("llm.token_count.prompt"),
            s.attributes.get("llm.token_count.completion"),
        )
        for s in exporter.accepted
        if s.attributes["session.id"] == "chat"
    ]
    assert totals == [
        ("grok-code", None, None),
        ("Grok Turn", None, None),
        ("grok-code", 90, 7),
        ("Grok Turn", None, None),
    ]


def test_old_pending_turn_without_usage_still_sends(exporter, shell):
    shell.begin("old", "old prompt")
    shell.finish("old", "old answer", inputTokens=90, outputTokens=7)
    shell.collect(send=False)
    (rec,) = state.list_pending()
    rec.pop("usage")
    state.replace_pending("chat", "old", rec)

    shell.turn("new", "new prompt")

    assert root_inputs(exporter.accepted) == ["new prompt", "old prompt"]
    assert all("llm.token_count.prompt" not in s.attributes for s in exporter.accepted)


def test_thinking_follows_model_step(exporter, shell):
    shell.begin("thought", "think")
    shell.write(
        "thought",
        g.thinks(shell.now(), "first", started=1, turn="thought"),
        g.says(shell.now(), "one", started=1, turn="thought"),
        g.thinks(shell.now(), "second", started=2, turn="thought"),
        g.says(shell.now(), "two", started=2, turn="thought"),
        g.done(shell.now(), "thought"),
    )
    shell.hook("Stop", "thought")

    shell.collect()

    models = sorted(by_kind(exporter, "LLM"), key=lambda s: s.start_time)
    assert [s.attributes.get("grok.thinking") for s in models] == ["first", "second"]


def test_unknown_hook_records_nothing(exporter, shell):
    shell.hook("invented_hook", "turn", prompt="secret")

    assert (exporter.attempts, state.list_notes(), state.list_pending()) == ([], [], [])
