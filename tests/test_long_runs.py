"""Shell-route turns sent in pieces, with the root last."""

import random
from contextlib import ExitStack
from types import SimpleNamespace

import grok_lines as g
import pytest
from opentelemetry.sdk.trace.export import SpanExportResult

from traceroot_grok import config, emit, send, state

ROOT = "Grok Turn"
MODEL = "grok-code"
KEY = "long-turn"
SECOND = 10**9


class Run:
    def __init__(self, shell, exporter):
        self.shell = shell
        self.exporter = exporter
        self.step = 0

    def begin(self, folder=None):
        self.folder = folder
        self.shell.begin(KEY, "Do a lot.", folder=folder)

    def add(self, output="ok", *, result=True):
        self.step += 1
        call_id = f"call-{self.step}"
        lines = [
            g.call(
                self.shell.now(),
                call_id,
                "read_file",
                started=self.step,
                turn=KEY,
                path=f"file-{self.step}",
            )
        ]
        if result:
            lines.append(g.result(self.shell.now(), call_id, output, started=self.step, turn=KEY))
        self.shell.write(KEY, *lines)
        self.shell.hook("PostToolUse", KEY, folder=self.folder)

    def finish(self, **counts):
        self.shell.finish(KEY, "done", folder=self.folder, **counts)
        self.shell.collect()

    def worker(self):
        self.shell.collect(pace=emit._Pace())
        return emit._send_pending(config.load_config(), None, emit.time.monotonic() + 60)

    def wait(self, seconds):
        self.shell.clock[0] += seconds * SECOND

    def names(self):
        return [span.name for span in self.exporter.accepted]

    def stored(self):
        """The last value sent per span id and start time."""
        return {(span.start_time, span.context.span_id): span for span in self.exporter.accepted}


@pytest.fixture
def run(shell, exporter, monkeypatch):
    monkeypatch.setattr(emit, "_resolve_git", lambda *_: (None, None))
    return Run(shell, exporter)


def check_complete(run):
    pieces = run.stored()
    ids = {span_id for _, span_id in pieces}
    assert len(ids) == len(pieces)
    assert run.names().count(ROOT) == 1
    assert run.names()[-1] == ROOT
    assert len({s.context.trace_id for s in pieces.values()}) == 1
    assert {s.parent.span_id for s in pieces.values() if s.parent} <= ids


def test_running_turn_follows_its_folder(run, isolated):
    folder = isolated / "repo"
    file = folder / ".grok" / "traceroot.json"
    file.parent.mkdir(parents=True)
    file.write_text('{"environment": "repo"}')
    run.begin(folder)
    run.add()
    run.add()
    run.wait(61)
    run.worker()
    assert {s.attributes["traceroot.environment"] for s in run.exporter.accepted} == {"repo"}

    sent = len(run.exporter.attempts)
    file.write_text('{"enabled": false}')
    run.add()
    run.wait(61)
    run.worker()
    assert len(run.exporter.attempts) == sent


def test_finished_steps_go_out_while_the_turn_runs(run):
    run.begin()
    run.add("first output")
    run.add(result=False)
    run.wait(61)
    run.worker()

    assert run.names() == ["read_file", MODEL]
    assert run.exporter.accepted[0].attributes["output.value"] == "first output"

    run.worker()
    assert len(run.exporter.attempts) == 1

    run.finish(inputTokens=100, outputTokens=7)
    assert run.names() == ["read_file", MODEL, "read_file", MODEL, MODEL, ROOT]
    check_complete(run)
    assert list(state.STATE_ROOT.glob("*/sent-*")) == []


def test_short_turn_sends_each_finished_step_at_once(run):
    run.begin()
    run.add()
    run.wait(5)
    run.worker()
    assert run.names() == ["read_file"]
    run.add()
    run.worker()
    assert run.names() == ["read_file", MODEL, "read_file"]
    run.finish()
    assert run.names()[-1] == ROOT
    check_complete(run)


def test_days_long_turn_keeps_its_first_events(run):
    run.wait(-10 * 24 * 3600)
    run.begin()
    run.add("first output")
    began = run.shell.clock[0]
    run.exporter.answer = SpanExportResult.FAILURE
    for _ in range(10):
        run.wait(20 * 3600)
        run.add()
        run.worker()
    run.exporter.answer = SpanExportResult.SUCCESS
    run.finish()

    root = run.exporter.accepted[-1]
    assert root.start_time < began
    assert [
        s.attributes["output.value"] for s in run.exporter.accepted if s.name == "read_file"
    ] == ["first output", *(["ok"] * 10)]
    check_complete(run)


@pytest.mark.parametrize("counts", [{}, {"inputTokens": 100, "outputTokens": 7}])
def test_token_counts_are_right_after_stop(run, counts):
    run.begin()
    for _ in range(3):
        run.add()
    run.wait(61)
    run.worker()
    live = [s for s in run.exporter.accepted if s.name == MODEL]
    assert [s.attributes.get("llm.token_count.prompt") for s in live] == [0, 0]
    run.finish(**counts)
    stored = sorted(
        (s for s in run.stored().values() if s.name == MODEL), key=lambda s: s.start_time
    )
    assert [s.attributes.get("llm.token_count.prompt") for s in stored] == (
        [0, 0, 0, 100] if counts else [None] * 4
    )
    check_complete(run)


def test_tool_whose_event_never_comes_does_not_hold_the_rest(run):
    run.begin()
    run.add(result=False)
    run.add()
    run.add()
    run.wait(61)
    run.worker()
    assert run.names() == ["read_file", MODEL, "read_file", MODEL, "read_file"]
    run.finish()
    check_complete(run)


def test_big_turn_is_split_and_goes_on_after_a_failure(run, monkeypatch):
    monkeypatch.setattr(send, "MAX_REQUEST_SPANS", 4)
    run.begin()
    for _ in range(6):
        run.add()
    real = run.exporter.export

    def second_fails(spans):
        run.exporter.answer = SpanExportResult(int(len(run.exporter.attempts) == 1))
        return real(spans)

    run.exporter.export = second_fails
    run.finish()
    assert [len(b) for b in run.exporter.attempts] == [4, 4]
    assert [r["key"] for r in state.list_pending()] == [KEY]

    run.worker()
    assert [len(b) for b in run.exporter.attempts] == [4, 4, 4, 4, 2]
    assert len(run.names()) == len(run.stored()) == 14
    assert state.list_pending() == []
    check_complete(run)


def test_request_size_is_limited(run, monkeypatch):
    monkeypatch.setattr(send, "MAX_REQUEST_BYTES", 50_000)
    run.begin()
    for _ in range(10):
        run.add("x" * 15_000)
    run.finish()
    for batch in run.exporter.attempts:
        assert sum(map(send._size, batch)) <= 50_000
    assert len(run.exporter.attempts) > 5
    check_complete(run)


def test_switch_to_another_project_starts_over(run, monkeypatch):
    run.begin()
    run.add()
    run.add()
    run.wait(61)
    run.worker()
    assert run.names() == ["read_file", MODEL, "read_file"]
    run.exporter.accepted.clear()
    monkeypatch.setenv("TRACEROOT_API_KEY", "other-key")
    run.finish()
    assert sorted(run.names()) == sorted([ROOT, MODEL, MODEL, MODEL, "read_file", "read_file"])


def test_half_written_sent_line_only_costs_a_resend(isolated):
    entries = [{"id": f"{n:016x}", "start": n, "hash": "h"} for n in range(3)]
    state.add_sent("chat", KEY, "d", entries[:2])
    (file,) = state.STATE_ROOT.glob("*/sent-*")
    file.write_text(file.read_text()[:-5])
    state.add_sent("chat", KEY, "d", entries[2:])
    assert state.load_sent("chat", KEY, "d") == {e["id"]: e for e in (entries[0], entries[2])}


def test_worker_stops_sending_once_the_turn_is_queued(run, monkeypatch):
    monkeypatch.setattr(send, "MAX_REQUEST_SPANS", 2)
    run.begin()
    for _ in range(6):
        run.add()
    run.wait(61)
    real = run.exporter.export

    def stop_comes(spans):
        rec = {
            "conversation_id": "chat",
            "key": KEY,
            "stop_ns": run.shell.clock[0],
            "dest": "other",
        }
        state.save_pending("chat", KEY, rec)
        return real(spans)

    run.exporter.export = stop_comes
    run.worker()
    assert len(run.exporter.attempts) == 1


@pytest.mark.parametrize("seed", range(40))
def test_pieces_add_up_to_the_whole(run, seed, monkeypatch):
    rnd = random.Random(seed)
    monkeypatch.setattr(send, "MAX_REQUEST_SPANS", rnd.choice([1, 3, 1000]))
    real_export = run.exporter.export

    def flaky(spans):
        run.exporter.answer = SpanExportResult(int(rnd.random() < 0.3))
        return real_export(spans)

    run.exporter.export = flaky
    run.begin()
    for n in range(rnd.randint(2, 8)):
        run.add(f"output {n}", result=rnd.random() < 0.85)
        run.wait(rnd.choice([0, 1, 40, 90]))
        if rnd.random() < 0.6:
            run.worker()

    whole = []
    real_collect = send.collect_spans

    def collect(seed, git, labels, build, sent=None):
        whole[:] = real_collect(seed, git, labels, build)
        return real_collect(seed, git, labels, build, sent)

    monkeypatch.setattr(send, "collect_spans", collect)
    run.finish(**rnd.choice([{}, {"inputTokens": 100, "outputTokens": 7}]))
    for _ in range(30):
        if not state.list_pending():
            break
        run.worker()

    assert state.list_pending() == []
    check_complete(run)
    want = {s.context.span_id: s for s in whole}
    got = {s.context.span_id: s for s in run.stored().values()}
    assert got.keys() == want.keys()
    for span_id, expected in want.items():
        span = got[span_id]
        assert (span.name, span.parent, span.status.status_code, dict(span.attributes)) == (
            expected.name,
            expected.parent,
            expected.status.status_code,
            dict(expected.attributes),
        )
        assert span.end_time == max(expected.end_time, span.start_time)


def test_out_of_time_turn_gets_another_worker(run, monkeypatch, worker_clock):
    monkeypatch.setattr(send, "MAX_REQUEST_SPANS", 1)
    run.begin()
    for _ in range(20):
        run.add()
    run.exporter.answer = SpanExportResult.FAILURE
    run.finish()
    run.wait(3600)
    run.exporter.answer = SpanExportResult.SUCCESS
    real_export = run.exporter.export

    def slow(spans):
        emit.time.sleep(4)
        return real_export(spans)

    run.exporter.export = slow
    started = []
    monkeypatch.setattr(emit, "_start_recovery", started.append)
    emit.run_recovery()
    assert (len(started), ROOT in run.names()) == (1, False)
    emit.run_recovery()
    assert len(started) == 1
    check_complete(run)


def test_stop_waits_for_the_worker_to_let_go(run, monkeypatch):
    run.begin()
    attempts = []
    with ExitStack() as stack:
        assert stack.enter_context(state.send_lock("chat"))

        def worker_finishes(_):
            attempts.append("waited")
            if len(attempts) == 3:
                stack.close()

        worker_time = SimpleNamespace(
            time_ns=emit.time.time_ns,
            monotonic=emit.time.monotonic,
            sleep=worker_finishes,
        )
        monkeypatch.setattr(state, "time", worker_time)
        run.finish()

    assert (attempts, run.names()) == (["waited"] * 3, [MODEL, ROOT])
