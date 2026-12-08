"""Replay the captured Grok 2.0.15 daemon hooks against a loopback trace sink."""

import io
import json
import os
import runpy
import subprocess
import sys
from datetime import datetime
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from opentelemetry.proto.trace.v1.trace_pb2 import Status

from traceroot_grok import config, emit, grok, state

RUNS = Path(__file__).parent / "fixtures" / "runs"
HOOK = Path(__file__).parents[1] / "hooks" / "traceroot_hook.py"
HOME_IN_SAMPLE = "/home/ci/.grok"
WORK_IN_SAMPLE = "/home/ci/work"
END_EVENTS = {"Stop", "StopFailure", "StopCancelled", "SubagentStop"}
ANSWER = "FINAL_ANSWER_MARKER"
SECOND = 10**9


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def at_ns(value):
    return round(datetime.fromisoformat(value).timestamp() * 10**6) * 1000


@pytest.fixture
def call_hook(isolated, traceroot_server, monkeypatch, capsys):
    monkeypatch.setenv("TRACEROOT_GROK_HOST_URL", traceroot_server.url)
    main = runpy.run_path(str(HOOK))["main"]

    def call(payload):
        with monkeypatch.context() as restore:
            restore.setattr(sys, "argv", [str(HOOK)])
            restore.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
            assert main() == 0
        assert capsys.readouterr() == ("", "")

    return call


def tool_ids(line):
    return {
        block["id"]
        for block in line["message"]["content"]
        if block["type"] == "tool_use" and "id" in block
    }


class Replay:
    def __init__(self, run, root, call_hook, monkeypatch):
        self.run = run
        self.root = root
        self.home = root / "grok-home"
        self.call_hook = call_hook
        source = RUNS / run
        self.hooks = records(source / "hooks.jsonl")
        self.session = self.hooks[0]["sessionId"]
        self.parent_dir = (
            self.home
            / "agent-host"
            / "projects"
            / "home-ci-work"
            / "agent-transcripts"
            / self.session
        )
        # Flat child transcripts have no call ids. The daemon hooks use the nested file.
        self.lines = {
            p.stem: records(p)
            for p in (source / "transcripts").rglob("*.jsonl")
            if p.parent.name != "subagents"
        }
        self.offset = dict.fromkeys(self.lines, 0)
        usage_source = source / "usage.json"
        self.usage = json.loads(usage_source.read_text()) if usage_source.exists() else None
        self.usage_path = self.home / "agent-host" / "sessions" / self.session / "usage.json"
        self.now_ns = at_ns(self.hooks[0]["timestamp"])
        self.elapsed = 0.0
        self.pace = emit._Pace()
        fake_time = SimpleNamespace(
            time_ns=lambda: self.now_ns,
            monotonic=lambda: self.elapsed,
            sleep=self.wait,
        )
        monkeypatch.setattr(grok, "time", fake_time)
        monkeypatch.setattr(emit, "time", fake_time)
        if run == "resumed-session":
            self.append_through(self.session, 3)

    def wait(self, seconds):
        self.elapsed += seconds
        self.now_ns += round(seconds * SECOND)

    def path(self, sid):
        folder = self.parent_dir if sid == self.session else self.parent_dir / "subagents" / sid
        return folder / f"{sid}.jsonl"

    def append_through(self, sid, stop):
        start = self.offset[sid]
        if stop <= start:
            return
        path = self.path(sid)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as file:
            file.writelines(json.dumps(line) + "\n" for line in self.lines[sid][start:stop])
        os.utime(path, ns=(self.now_ns, self.now_ns))
        self.offset[sid] = stop

    def update_usage(self):
        if not self.usage:
            return
        rows = [row for row in self.usage["turns"] if at_ns(row["endedAt"]) <= self.now_ns]
        if not rows:
            return
        last = max(rows, key=lambda row: row["endedAt"])
        self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        self.usage_path.write_text(
            json.dumps({**self.usage, "turns": rows, "updatedAt": last["endedAt"]})
        )

    def rewrite_paths(self, value):
        if isinstance(value, str):
            if value.startswith(HOME_IN_SAMPLE + "/"):
                return str(self.home) + value.removeprefix(HOME_IN_SAMPLE)
            if value == WORK_IN_SAMPLE:
                return str(self.root)
        if isinstance(value, dict):
            return {key: self.rewrite_paths(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.rewrite_paths(item) for item in value]
        return value

    def work(self, send=True):
        deadline = self.elapsed + 60
        grok.collect(self.now_ns, deadline, self.pace, send=send)
        if send:
            emit._send_pending(config.load_config(), None, deadline, self.pace)

    def play(self, *, after_hook=None, work=True, transform=None):
        for original in self.hooks:
            hook = self.rewrite_paths(original)
            next_ns = max(self.now_ns, at_ns(hook["timestamp"]))
            self.elapsed += (next_ns - self.now_ns) / SECOND
            self.now_ns = next_ns
            event, sid = hook["hook_event_name"], hook["sessionId"]
            if event in {"PreToolUse", "PostToolUse", "PostToolUseFailure"}:
                # A whole line holds several parallel calls. Write it before the first hook.
                (index,) = [
                    i
                    for i, line in enumerate(self.lines[sid])
                    if hook["toolUseId"] in tool_ids(line)
                ]
                self.append_through(sid, index + 1)
            if event in END_EVENTS and hook.get("promptId"):
                index = self.offset[sid]
                upcoming = self.lines[sid][index : index + 1]
                if upcoming and upcoming[0]["role"] == "assistant" and not tool_ids(upcoming[0]):
                    self.append_through(sid, index + 1)
            self.update_usage()
            payload = transform(hook) if transform else hook
            if payload is not None:
                self.call_hook(payload)
            if event == "UserPromptSubmit":
                index = self.offset[sid]
                assert self.lines[sid][index]["role"] == "user"
                self.append_through(sid, index + 1)
            if work:
                self.work()
            if after_hook:
                after_hook(hook)


@pytest.fixture
def replay(isolated, call_hook, monkeypatch):
    return partial(Replay, root=isolated, call_hook=call_hook, monkeypatch=monkeypatch)


def received(server):
    return [
        span
        for post in server.got
        if post["status"] == 200
        for resource in post["req"].resource_spans
        for scope in resource.scope_spans
        for span in scope.spans
    ]


def attr(span, key, default=None):
    for item in span.attributes:
        if item.key == key:
            return getattr(item.value, item.value.WhichOneof("value"))
    return default


def llm_input(role, text):
    return {"role": role, "content": text}


def llm_output(calls):
    return {
        "role": "assistant",
        "content": "step 0",
        "tool_calls": [{"name": name, "input": args} for name, args in calls],
    }


def value(span, key, expected):
    actual = attr(span, key)
    return json.loads(actual) if isinstance(expected, dict) else actual


def span_tree(spans, root, expected):
    """Check every span's name, I/O and error flag. Each row owns its child rows."""
    children = [span for span in spans if span.parent_span_id == root.span_id]
    assert (
        root.name,
        value(root, "input.value", expected[1]),
        value(root, "output.value", expected[2]),
        root.status.code == Status.STATUS_CODE_ERROR,
    ) == expected[:4]
    assert root.start_time_unix_nano <= root.end_time_unix_nano
    assert len(children) == len(expected[4])
    for child, row in zip(children, expected[4], strict=True):
        assert child.trace_id == root.trace_id
        assert (
            root.start_time_unix_nano
            <= child.start_time_unix_nano
            <= child.end_time_unix_nano
            <= root.end_time_unix_nano
        )
        span_tree(spans, child, row)


def tree_node(name, inp, out, *children, error=False):
    return name, inp, out, error, children


def final_trace(server):
    """The sink keys each span by trace id, span id and start time."""
    posted = received(server)
    latest = {(s.trace_id, s.span_id, s.start_time_unix_nano): s for s in posted}
    spans = list(latest.values())
    roots = [span for span in spans if not span.parent_span_id]
    assert roots, "the test sink received no complete traces"
    assert len({(s.trace_id, s.span_id) for s in spans}) == len(spans)
    for root in roots:
        assert [s.span_id for s in posted if s.trace_id == root.trace_id][-1] == root.span_id
    assert all(
        span in roots
        or any(p.span_id == span.parent_span_id and p.trace_id == span.trace_id for p in spans)
        for span in spans
    )
    return spans, roots


def tool_results(*pairs):
    return {
        "role": "tool",
        "tool_results": [{"tool_call_id": key, "content": value} for key, value in pairs],
    }


def model_totals(spans, parent):
    models = [
        s
        for s in spans
        if s.parent_span_id == parent.span_id and attr(s, "openinference.span.kind") == "LLM"
    ]
    return [
        (attr(s, "llm.token_count.prompt"), attr(s, "llm.token_count.completion")) for s in models
    ]


def check_turn(spans, root, prompt, calls, results, *, totals=(2222, 44), model="fake"):
    tools = [
        tree_node(name, args, output, *children)
        for (name, args), (_, output, children) in zip(calls, results, strict=True)
    ]
    tree = tree_node(
        "Grok Turn",
        prompt,
        ANSWER,
        tree_node(model, llm_input("user", prompt), llm_output(calls), *tools),
        tree_node(model, tool_results(*((key, out) for key, out, _ in results)), ANSWER),
    )
    span_tree(spans, root, tree)
    assert model_totals(spans, root) == [(0, 0), totals]


def test_one_tool_replays_complete_trace(replay, traceroot_server):
    run = replay("one-tool")
    run.play()
    spans, (root,) = final_trace(traceroot_server)
    assert len(spans) == 4
    check_turn(
        spans,
        root,
        "S_ONE go",
        [("Shell", {"command": "echo TOOL_OUTPUT_MARKER"})],
        [("call_1796686502849584000_0", "TOOL_OUTPUT_MARKER\n", ())],
    )


def test_resumed_session_traces_only_new_turn(replay, traceroot_server):
    replay("resumed-session").play()
    spans, (root,) = final_trace(traceroot_server)
    assert len(spans) == 4
    check_turn(
        spans,
        root,
        "S_ONE again",
        [("Shell", {"command": "echo TOOL_OUTPUT_MARKER"})],
        [("call_1796686542129562000_0", "TOOL_OUTPUT_MARKER\n", ())],
    )


def test_parallel_tools_keep_outputs_and_exit_code(replay, traceroot_server):
    replay("parallel-tools").play()
    spans, (root,) = final_trace(traceroot_server)
    assert len(spans) == 7
    check_turn(
        spans,
        root,
        "S_PAR go",
        [
            ("Shell", {"command": "echo PAR_A"}),
            ("Read", {"path": "a.txt"}),
            ("Shell", {"command": "exit 3"}),
            ("Read", {"path": "missing.txt"}),
        ],
        [
            ("call_1796686516100961000_0", "PAR_A\n", ()),
            ("call_1796686516100963000_1", "1→hi\n", ()),
            ("call_1796686516100964000_2", "", ()),
            ("call_1796686516100965000_3", "File not found", ()),
        ],
    )
    (bad_exit,) = [
        s for s in spans if attr(s, "gen_ai.tool.call.id") == "call_1796686516100964000_2"
    ]
    assert json.loads(attr(bad_exit, "traceroot.span.metadata"))["exit_code"] == 3


def test_api_error_sends_one_red_step(replay, traceroot_server):
    replay("api-error").play()
    spans, (root,) = final_trace(traceroot_server)
    assert len(spans) == 2
    error = (
        "Turn failed: API error (status 400 Bad Request): invalid_request_error: fake bad request"
    )
    span_tree(
        spans,
        root,
        tree_node(
            "Grok Turn",
            "S_FAIL go",
            error,
            tree_node("grok-agent", llm_input("user", "S_FAIL go"), error),
            error=True,
        ),
    )
    assert attr(root, "grok.error_kind") == "invalid_request"
    assert model_totals(spans, root) in [[(0, 0)], [(None, None)]]


@pytest.mark.parametrize(
    ("name", "status", "tool_id"),
    [
        ("killed-sigterm", "cancelled", "call_1796686555181267000_0"),
        ("killed-sigkill", "unknown", "call_1796686566402182000_0"),
    ],
)
def test_killed_turn_keeps_unfinished_tool(replay, traceroot_server, name, status, tool_id):
    run = replay(name)
    run.play()
    if name == "killed-sigkill":
        run.work()  # SessionEnd closed the turn at once, with no quiet minute
    spans, (root,) = final_trace(traceroot_server)
    assert len(spans) == 3
    args = {"command": "sleep 25", "block_until_ms": 60000}
    span_tree(
        spans,
        root,
        tree_node(
            "Grok Turn",
            "S_SLOW go",
            "step 0",
            tree_node(
                "grok-agent",
                llm_input("user", "S_SLOW go"),
                llm_output([("Shell", args)]),
                tree_node("Shell", args, ""),
            ),
        ),
    )
    (tool,) = [s for s in spans if s.name == "Shell"]
    assert attr(tool, "gen_ai.tool.call.id") == tool_id
    assert attr(root, "grok.turn.status") == status


def check_subagent_trace(spans, root, prompt, *, background, task_id, child_tool_id):
    child_command = {"command": "echo CHILD_OUT"}
    child_input = "S_CHILD do it"
    child = tree_node(
        "Grok Subagent",
        child_input,
        ANSWER,
        tree_node(
            "fake",
            llm_input("user", child_input),
            llm_output([("Shell", child_command)]),
            tree_node("Shell", child_command, "CHILD_OUT\n"),
        ),
        tree_node("fake", tool_results((child_tool_id, "CHILD_OUT\n")), ANSWER),
    )
    task_input = {
        "description": "child job",
        "prompt": child_input,
        "subagent_type": "generalPurpose",
        "run_in_background": background,
    }
    check_turn(spans, root, prompt, [("Task", task_input)], [(task_id, ANSWER, (child,))])
    (subagent,) = [s for s in spans if s.name == "Grok Subagent"]
    assert model_totals(spans, subagent) == [(0, 0), (2222, 44)]
    assert attr(subagent, "session.id") == attr(root, "session.id")


def test_subagent_nested_under_task_with_own_tokens(replay, traceroot_server):
    replay("subagent").play()
    spans, (root,) = final_trace(traceroot_server)
    assert len(spans) == 8
    check_subagent_trace(
        spans,
        root,
        "S_SUB go",
        background=False,
        task_id="call_1796686520789984000_0",
        child_tool_id="call_1796686520886347000_0",
    )


def test_background_child_and_automatic_turn_both_arrive(replay, traceroot_server):
    run = replay("background-subagent")
    run.play()
    spans, roots = final_trace(traceroot_server)
    assert len(spans) == 12
    first, follow_up = sorted(roots, key=lambda span: span.start_time_unix_nano)
    check_subagent_trace(
        spans,
        first,
        "S_SUBBG go",
        background=True,
        task_id="call_1796686523298297000_0",
        child_tool_id="call_1796686523422330000_0",
    )
    # The prompt for the automatic turn is generated by Grok, not a user hook.
    content = run.lines[run.session][3]["message"]["content"][0]["text"]
    prompt = content.removeprefix("<user_query>").removesuffix("</user_query>")
    check_turn(
        spans,
        follow_up,
        prompt,
        [("Shell", {"command": "echo CHILD_OUT"})],
        [("call_1796686523584874000_0", "CHILD_OUT\n", ())],
    )


def test_second_stop_extends_existing_trace(replay, traceroot_server):
    run = replay("blocked-stop")
    snapshots = []

    def after_hook(hook):
        if hook["hook_event_name"] == "Stop" and hook.get("promptId"):
            snapshots.append(received(traceroot_server))

    run.play(after_hook=after_hook)
    first, after = snapshots
    spans, (root,) = final_trace(traceroot_server)
    early_roots = [s for s in first if not s.parent_span_id]
    assert len(early_roots) == 1
    assert model_totals(first, early_roots[0]) == [(0, 0), (2222, 44)]
    assert len(spans) == 7
    assert len(after) > len(first)
    identity = lambda s: (s.trace_id, s.span_id, s.start_time_unix_nano)  # noqa: E731
    assert {identity(s) for s in first} <= {identity(s) for s in spans}
    assert root.end_time_unix_nano > early_roots[0].end_time_unix_nano

    command = {"command": "echo TOOL_OUTPUT_MARKER"}
    result = "TOOL_OUTPUT_MARKER\n"
    model_output = llm_output([("Shell", command)])
    tree = tree_node(
        "Grok Turn",
        "S_ONE go",
        ANSWER,
        tree_node(
            "fake", llm_input("user", "S_ONE go"), model_output, tree_node("Shell", command, result)
        ),
        tree_node("fake", tool_results(("call_1796687259634754000_0", result)), ANSWER),
        tree_node("fake", None, model_output, tree_node("Shell", command, result)),
        tree_node("fake", tool_results(("call_1796687259926584000_0", result)), ANSWER),
    )
    span_tree(spans, root, tree)
    assert model_totals(spans, root) == [(0, 0), (0, 0), (0, 0), (4444, 88)]


def test_rejected_daemon_turn_survives_hook_exit(replay, traceroot_server):
    run = replay("one-tool")
    traceroot_server.handler.status = 400
    run.play()
    assert received(traceroot_server) == []
    (pending,) = state.list_pending()
    assert (pending["conversation_id"], pending["key"]) == (
        run.session,
        "b4891914-4eb0-4914-9627-847a7f2537b3",
    )
    rejected = traceroot_server.got[-1]["req"]

    traceroot_server.handler.status = 200
    run.work()

    spans, (root,) = final_trace(traceroot_server)
    check_turn(
        spans,
        root,
        "S_ONE go",
        [("Shell", {"command": "echo TOOL_OUTPUT_MARKER"})],
        [("call_1796686502849584000_0", "TOOL_OUTPUT_MARKER\n", ())],
    )
    assert state.list_pending() == []
    accepted = traceroot_server.got[-1]["req"]
    assert rejected == accepted


WORKER = """
import os
import runpy
import sys
from types import SimpleNamespace
from traceroot_grok import config, emit, send, state

hook, state_path, config_path, kill = sys.argv[1:]
state.STATE_ROOT = state.STATE_ROOT.__class__(state_path)
config.CONFIG_FILE = config.CONFIG_FILE.__class__(config_path)
send.MAX_REQUEST_SPANS = 1
now = 0
def sleep(seconds):
    global now
    now += emit._WORKER_BUDGET_S

emit.time = SimpleNamespace(
    time_ns=emit.time.time_ns, monotonic=lambda: now, sleep=sleep,
)
if kill == "yes":
    export = emit._export
    answered = False
    def export_or_kill(cfg, spans):
        global answered
        if answered:
            os._exit(91)
        answered = export(cfg, spans)
        return answered
    emit._export = export_or_kill
sys.argv = [hook, "--recover"]
assert runpy.run_path(hook)["main"]() == 0
"""


def test_new_worker_resumes_after_process_dies(replay, traceroot_server):
    run = replay("one-tool")
    run.play(work=False, transform=lambda h: h if h.get("promptId") or h.get("toolUseId") else None)
    run.work(send=False)
    (pending,) = state.list_pending()

    def worker(kill):
        return subprocess.run(
            [
                sys.executable,
                "-c",
                WORKER,
                str(HOOK),
                str(state.STATE_ROOT),
                str(config.CONFIG_FILE),
                kill,
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )

    first = worker("yes")
    assert (first.returncode, first.stdout, first.stderr) == (91, "", "")
    accepted = received(traceroot_server)
    (first_span,) = accepted
    assert first_span.name != "Grok Turn"
    assert state.load_pending(run.session, pending["key"]) is not None

    second = worker("no")

    assert (second.returncode, second.stdout, second.stderr) == (0, "", "")
    spans, (root,) = final_trace(traceroot_server)
    assert len(received(traceroot_server)) == len(spans) == 4
    check_turn(
        spans,
        root,
        "S_ONE go",
        [("Shell", {"command": "echo TOOL_OUTPUT_MARKER"})],
        [("call_1796686502849584000_0", "TOOL_OUTPUT_MARKER\n", ())],
    )
    assert state.list_pending() == []
