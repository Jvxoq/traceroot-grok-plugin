"""Build one turn's spans on a private provider and collect them for export.

A long turn is sent in pieces while it runs: finished spans first, its root last.
traceroot reads a finished root as "this trace is done".

traceroot.flush() reports nothing back, so a send that failed looked like one
that worked and the turn was gone. Here the spans are collected instead, and
the caller posts them with an exporter whose result it can read.

Span and trace ids come from a seed (conversation id + turn key) and the span's
place in the turn, so every build of a turn gives a span the same id, also when
the turn has grown. The server keeps one copy per id and start time, so a span
sent again keeps the start time it was first sent with.

The span-path attributes match what TracerootSpanProcessor stamps: the backend
uses them to place each span in the tree.
"""

from __future__ import annotations

import hashlib
import json

from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.id_generator import IdGenerator

from . import app

# The server takes 32 MiB unzipped. Smaller requests also fit the send timeout on a slow line.
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_REQUEST_SPANS = 1000
_GIT = "traceroot.git."


class SeededIds(IdGenerator):
    """Same seed, same place in the turn -> same id. Call place() before each start_span."""

    def __init__(self, seed: str, sent: dict[str, dict] | None = None):
        self._seed = seed
        self._sent = sent or {}
        self._place = ""
        self.unfinished: set[int] = set()  # ids of spans that can still change

    def place(self, place: str, start_ns: int) -> int:
        """Name the next span's place. Returns the start time to give it."""
        self._place = place
        before = self._sent.get(format(self.generate_span_id(), "016x"))
        return before["start"] if before else start_ns

    def _id(self, label: str, nbytes: int) -> int:
        digest = hashlib.sha256(f"{self._seed}:{label}".encode()).digest()
        return int.from_bytes(digest[:nbytes], "big") or 1  # 0 is the invalid id

    def generate_trace_id(self) -> int:
        return self._id("trace", 16)

    def generate_span_id(self) -> int:
        return self._id(f"span:{self._place}", 8)


class _Collect(SpanProcessor):
    def __init__(self, git: tuple, labels: dict):
        self.spans: list[ReadableSpan] = []
        self._git = git
        self._labels = labels
        self._paths: dict[int, tuple[list, list]] = {}

    def on_start(self, span, parent_context=None) -> None:
        path, ids = [], []
        if span.parent:
            pid = span.parent.span_id
            path, ids = self._paths.get(pid, ([], []))
            ids = ids + [format(pid, "016x")]
        path = path + [span.name]
        self._paths[span.context.span_id] = (path, ids)
        span.set_attribute("traceroot.span.path", path)
        span.set_attribute("traceroot.span.ids_path", ids)
        span.set_attributes(self._labels)
        for name, value in zip(("repo", "ref"), self._git):
            if value:
                span.set_attribute(f"traceroot.git.{name}", value)

    def on_end(self, span: ReadableSpan) -> None:
        self.spans.append(span)


def sent_entry(span: ReadableSpan) -> dict:
    """What to remember of a sent span. A span is sent again only if this changes.

    Some facts come late: token counts with the stop hook, or which of two equal
    Task calls started a subagent.
    """
    # The agent can commit during a turn. That alone is no reason to send it all again.
    attrs = {k: v for k, v in (span.attributes or {}).items() if not k.startswith(_GIT)}
    status = (span.status.status_code.name, span.status.description)
    content = [span.name, span.parent and span.parent.span_id, span.end_time, status, attrs]
    text = json.dumps(content, sort_keys=True, default=str)
    return {
        "id": format(span.context.span_id, "016x"),
        "start": span.start_time,
        "hash": hashlib.sha256(text.encode()).hexdigest()[:16],
    }


def collect_spans(
    seed: str, git: tuple, labels: dict, build, sent: dict | None = None
) -> list[ReadableSpan]:
    """Run build(tracer, ids) and return the finished spans to send, in end order.

    sent maps a span id to its sent_entry, for spans the server already has.
    """
    sent = sent or {}
    col = _Collect(git, labels)
    ids = SeededIds(seed, sent)
    provider = TracerProvider(id_generator=ids, shutdown_on_exit=False)
    provider.add_span_processor(col)
    build(provider.get_tracer(app.TRACER), ids)

    def to_send(span: ReadableSpan) -> bool:
        if span.context.span_id in ids.unfinished:
            return False
        before = sent.get(format(span.context.span_id, "016x"))
        return not before or before != sent_entry(span)

    return [s for s in col.spans if to_send(s)]


def _size(span: ReadableSpan) -> int:
    text = sum(len(v.encode()) for v in (span.attributes or {}).values() if isinstance(v, str))
    return text + 2048  # names, ids, numbers and the span paths


def split_requests(spans: list[ReadableSpan]):
    """Cut spans into requests the server accepts, in order, so the root stays last."""
    batch: list[ReadableSpan] = []
    size = 0
    for span in spans:
        n = _size(span)
        if batch and (size + n > MAX_REQUEST_BYTES or len(batch) >= MAX_REQUEST_SPANS):
            yield batch
            batch, size = [], 0
        batch.append(span)
        size += n
    if batch:
        yield batch
