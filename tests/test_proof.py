"""Replay each recorded real Grok run and compare the trace to a saved copy.

The saved copies live in docs/proof. They are the proof a reviewer can read.
No Grok account and no network are needed.

  pytest tests/test_proof.py -s            replay all runs and print each trace
  UPDATE_PROOF=1 pytest tests/test_proof.py   rewrite the saved copies
"""

import os
from pathlib import Path

import pytest
from opentelemetry.proto.trace.v1.trace_pb2 import Status

from tests.test_daemon_replay import RUNS, attr, call_hook, final_trace, replay  # noqa: F401

PROOF = Path(__file__).parents[1] / "docs" / "proof"
RUN_NAMES = sorted(p.name for p in RUNS.iterdir() if p.is_dir())
TOKENS = {
    "llm.token_count.prompt": "in",
    "llm.token_count.completion": "out",
    "llm.token_count.prompt_details.cache_read": "cached",
}


def one_line(text, limit=70):
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def describe(span):
    ms = (span.end_time_unix_nano - span.start_time_unix_nano) // 10**6
    parts = [span.name, f"[{attr(span, 'openinference.span.kind')}]", f"{ms} ms"]
    tokens = [f"{label} {attr(span, key)}" for key, label in TOKENS.items() if attr(span, key)]
    if tokens:
        parts.append(", ".join(tokens))
    status = attr(span, "grok.turn.status")
    if status:
        parts.append(status)
    if span.status.code == Status.STATUS_CODE_ERROR:
        parts.append("ERROR")
    return " ".join(parts)


def render(spans, parent, indent=""):
    lines = []
    children = sorted(
        (s for s in spans if s.parent_span_id == parent.span_id),
        key=lambda s: (s.start_time_unix_nano, s.name),
    )
    lines.append(f"{indent}{describe(parent)}")
    for label in ("input.value", "output.value"):
        value = attr(parent, label)
        if value:
            lines.append(f"{indent}    {label.split('.')[0]}: {one_line(value)}")
    for child in children:
        lines.extend(render(spans, child, indent + "  "))
    return lines


@pytest.mark.parametrize("run", RUN_NAMES)
def test_replayed_run_matches_saved_proof(run, replay, traceroot_server):  # noqa: F811
    replay(run).play()
    spans, roots = final_trace(traceroot_server)
    roots = sorted(roots, key=lambda s: s.start_time_unix_nano)
    text = "\n".join(line for root in roots for line in render(spans, root)) + "\n"
    print(f"\n--- {run} ---\n{text}")
    saved = PROOF / f"{run}.txt"
    if os.environ.get("UPDATE_PROOF"):
        PROOF.mkdir(parents=True, exist_ok=True)
        saved.write_text(text)
    assert saved.read_text() == text
