import gzip
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.sdk.trace.export import SpanExportResult

from traceroot_grok import config, emit, grok, state


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Keep state, config and API key away from the real machine."""
    monkeypatch.setattr(state, "STATE_ROOT", tmp_path / "state")
    monkeypatch.setattr(config, "CONFIG_FILE", tmp_path / "nope.json")
    for name in [n for n in os.environ if n.startswith("TRACEROOT_")]:
        monkeypatch.delenv(name)
    monkeypatch.delenv(grok.SESSION_END_TIMEOUT_ENV, raising=False)
    monkeypatch.setenv("TRACEROOT_API_KEY", "test-key")
    monkeypatch.setenv("GROK_HOME", str(tmp_path / "grok-home"))
    monkeypatch.setattr(emit, "_warm_uv", lambda: None)  # never spawn uv from tests
    monkeypatch.setattr(emit, "_start_recovery", lambda cfg: None)
    return tmp_path


@pytest.fixture
def traceroot_server():
    """Local stand-in for traceroot. Set `handler.status` to choose the answer."""
    got: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        status = 200

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                body = gzip.decompress(body)
            req = ExportTraceServiceRequest()
            req.ParseFromString(body)
            status = Handler.status
            auth = self.headers["Authorization"]
            got.append({"path": self.path, "auth": auth, "req": req, "status": status})
            self.send_response(status)
            self.end_headers()

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield SimpleNamespace(url=f"http://127.0.0.1:{srv.server_port}", handler=Handler, got=got)
    srv.shutdown()
    srv.server_close()


class FakeExporter:
    """Stands in for the OTLP exporter: same export() result type, no network.

    get_finished_spans() holds only what the "server" accepted. Set `answer` to
    FAILURE (server error or offline), or `raises` to an exception, to fail sends.
    """

    def __init__(self):
        self.answer = SpanExportResult.SUCCESS
        self.raises: Exception | None = None
        self.accepted: list = []
        self.attempts: list[list] = []  # every batch posted, accepted or not
        self.open = 0

    def build(self, cfg):
        self.open += 1
        return self

    def export(self, spans):
        self.attempts.append(list(spans))
        if self.raises:
            raise self.raises
        if self.answer == SpanExportResult.SUCCESS:
            self.accepted.extend(spans)
        return self.answer

    def shutdown(self):
        self.open -= 1

    def get_finished_spans(self):
        return tuple(self.accepted)


@pytest.fixture
def exporter(monkeypatch):
    """Send spans to memory instead of traceroot. traceroot is never imported."""
    exp = FakeExporter()
    monkeypatch.setattr(emit, "_exporter", exp.build)
    monkeypatch.setattr(emit, "_resolve_git", lambda payload, st: ("o/r", "abc"))
    return exp


@pytest.fixture
def clock(monkeypatch):
    """Every hook gets a ts_ns 1 ms after the last one, so event order is known."""
    now = [time.time_ns()]

    def tick():
        now[0] += 1_000_000
        return now[0]

    monkeypatch.setattr(
        emit, "time", SimpleNamespace(time_ns=tick, monotonic=time.monotonic, sleep=time.sleep)
    )
    monkeypatch.setattr(grok, "time", emit.time)
    return now


@pytest.fixture
def worker_clock(clock, monkeypatch):
    """Advance the worker's backoff and transcript age without waiting in real time."""
    elapsed = []

    def sleep(delay):
        elapsed.append(delay)
        clock[0] += round(delay * 10**9)

    monkeypatch.setattr(emit.time, "sleep", sleep)
    monkeypatch.setattr(emit.time, "monotonic", lambda: sum(elapsed))
    return elapsed


class Shell:
    """Write shell-route transcript lines between calls to the hook handler."""

    def __init__(self, root, clock):
        self.root = root
        self.clock = clock

    def base(self, turn, session, folder):
        path = self.root / "grok-home" / "sessions" / "repo" / session / "updates.jsonl"
        return {
            "sessionId": session,
            "promptId": turn,
            "cwd": str(folder or self.root),
            "transcriptPath": str(path),
        }

    def hook(self, event, turn, session="chat", folder=None, **fields):
        emit.dispatch(
            {
                **self.base(turn, session, folder),
                "hook_event_name": event,
                **fields,
            }
        )

    def write(self, turn, *lines, session="chat"):
        from pathlib import Path

        import grok_lines as g

        g.append(
            Path(self.base(turn, session, None)["transcriptPath"]),
            *lines,
            mtime=self.clock[0],
        )

    def now(self):
        return emit.time.time_ns()

    def begin(self, turn, prompt, session="chat", folder=None, model="grok-code"):
        import grok_lines as g

        self.hook("UserPromptSubmit", turn, session, folder, prompt=prompt)
        self.write(
            turn, g.user(self.now(), prompt, index=self.clock[0], model=model), session=session
        )

    def finish(self, turn, answer, session="chat", folder=None, **counts):
        import grok_lines as g

        self.write(
            turn,
            g.says(self.now(), answer, turn=turn, started=self.clock[0]),
            g.done(self.now(), turn, **counts),
            session=session,
        )
        self.hook("Stop", turn, session, folder, lastAssistantMessage=answer)

    def collect(self, *, send=True, budget=60, pace=None):
        return grok.collect(self.clock[0], emit.time.monotonic() + budget, pace=pace, send=send)

    def turn(self, turn, prompt, session="chat", folder=None):
        self.begin(turn, prompt, session, folder)
        self.finish(turn, f"answer to {prompt}", session, folder)
        self.collect()


@pytest.fixture
def shell(isolated, clock):
    return Shell(isolated, clock)
