"""The real OTLP exporter against a local HTTP server: what the stop hook posts
and how the server's answer decides whether a turn stays pending."""

import grok_lines as g
import pytest

from traceroot_grok import emit, state

CID = "c1"


@pytest.fixture
def server(isolated, traceroot_server, monkeypatch):
    monkeypatch.setenv("TRACEROOT_HOST_URL", traceroot_server.url + "/")
    monkeypatch.setattr(emit, "_resolve_git", lambda payload, st: ("o/r", "abc"))
    return traceroot_server.handler, traceroot_server.got


def span_names(post):
    return sorted(
        s.name for rs in post["req"].resource_spans for ss in rs.scope_spans for s in ss.spans
    )


def test_accepted_post_marks_turn_sent(server, shell):
    _, got = server

    shell.turn("g1", "hi", session=CID)

    assert [(p["path"], p["auth"], span_names(p)) for p in got] == [
        ("/api/v1/public/traces", "Bearer test-key", ["Grok Turn", "grok-code"])
    ]
    assert (state.load_state(CID).emitted_keys, state.list_pending()) == (["g1"], [])


def test_rejected_post_keeps_turn_pending(server, shell):
    handler, _ = server
    handler.status = 400

    shell.turn("g1", "hi", session=CID)

    assert [r["key"] for r in state.list_pending()] == ["g1"]
    assert state.load_state(CID).emitted_keys == []


HALF_EMOJI = "cut \ud83d"


@pytest.mark.parametrize("max_chars", ["20000", "20"], ids=["whole", "cut"])
def test_half_emoji_still_sends_every_text(server, shell, monkeypatch, max_chars):
    """Text cut in the middle of an emoji is not valid UTF-8, which the exporter refuses."""
    monkeypatch.setenv("TRACEROOT_PLUGIN_MAX_CHARS", max_chars)
    _, got = server
    patch = HALF_EMOJI + " patch" * 10 + HALF_EMOJI
    shell.begin("g1", HALF_EMOJI, CID)
    call = g.call(shell.now(), "patch", "apply_patch", turn="g1")
    call["params"]["update"]["rawInput"] = patch
    shell.write(
        "g1",
        call,
        g.result(
            shell.now(), "patch", HALF_EMOJI, raw={"message": HALF_EMOJI}, turn="g1", failed=True
        ),
        session=CID,
    )
    shell.finish("g1", "done", CID)
    shell.collect()

    assert (len(got), state.list_pending()) == (1, [])
    (rs,) = got[0]["req"].resource_spans
    by_name = {s.name: s for ss in rs.scope_spans for s in ss.spans}
    tool = by_name["apply_patch"]
    attrs = {a.key: a.value.string_value for a in tool.attributes}
    assert "cut ?" in attrs["input.value"]
    assert (attrs["output.value"], tool.status.message) == ("cut ?", "cut ?")
    root = {a.key: a.value.string_value for a in by_name["Grok Turn"].attributes}
    assert root["input.value"] == "cut ?"
