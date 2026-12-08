"""Read the Grok CLI's updates.jsonl into a turn, tool events, status and tokens.

The CLI writes one JSON line per update:
  {"timestamp": <s>, "method": "session/update" or "_x.ai/session/update",
   "params": {"sessionId", "update": {"sessionUpdate": <kind>, ...}, "_meta": {...}}}

_meta holds agentTimestampMs. Lines the agent wrote also have promptId (the turn id)
and streamStartMs (when the model call started). User lines have neither. The kinds
this module reads:
  user_message_chunk    one per prompt block. Its own _meta has modelId and promptIndex.
                        One with no promptIndex was typed during a turn, or is a
                        "!" command, and starts no turn.
  agent_message_chunk, agent_thought_chunk    text
  tool_call, tool_call_update    several lines per toolCallId, later ones add to it
  subagent_spawned      names the turn that started it in parent_prompt_id
  turn_completed        prompt_id, stop_reason, error_kind, usage

Lines with the same model call start time are one step. A broken line is skipped; a
half-written last line stays unread, so the next read sees it whole. No state, no network.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .text import head
from .transcript import Step, Turn

_TEXT_KINDS = ("agent_message_chunk", "agent_thought_chunk")
_TOOL_KINDS = ("tool_call", "tool_call_update")
_TOKENS = {
    "input_tokens": "inputTokens",
    "output_tokens": "outputTokens",
    "cache_read_tokens": "cachedReadTokens",
    "cache_write_tokens": "cacheCreationTokens",
    "reasoning_tokens": "reasoningTokens",
}
_SUBAGENT_ID = re.compile(r"^subagent_id: *(\S+)", re.MULTILINE)
_RFC3339 = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9})\d*)?(Z|[+-]\d\d:\d\d)")
# A turn's user line comes after its prompt hook. The line's clock has only milliseconds.
_CLOCK_SLACK_NS = 10**9


@dataclass
class Update:
    """What one read of a transcript found. Defaults mean "nothing there"."""

    turn: Turn | None = None
    events: list = field(default_factory=list)  # tool results as hook events
    spawned: dict = field(default_factory=dict)  # subagent id -> its subagent_spawned line
    model: str = ""
    answer: str = ""
    status: str = ""  # the CLI's stop_reason
    error: str = ""  # the CLI's error_kind
    cancel: str = ""  # why a cancelled turn was cancelled
    usage: dict = field(default_factory=dict)
    cost: int = 0  # ticks; 10_000_000_000 are 1 USD. 0 means unknown.
    incomplete: bool = False
    complete: bool = False  # a turn_completed line was seen
    blocked: bool = False  # it ended before the CLI took the prompt: another hook blocked it
    newer_working: bool = False  # a later turn in this session has started working
    lines: int = 0  # raw lines consumed; the next read starts after them
    last_ns: int = 0  # newest time among this turn's own lines
    newer_ns: int = 0  # earliest time of a later turn, when one is there


@dataclass
class _Line:
    """One transcript line, checked once here so the rest can trust it."""

    kind: str
    body: dict
    at: int  # ns, 0 if unknown
    turn: str  # "" for lines with no turn id
    stream: object  # start of the model call it belongs to, None if unknown
    meta: dict


def _dict(value) -> dict:
    return value if isinstance(value, dict) else {}


def _str(value) -> str:
    return value if isinstance(value, str) else ""


def ns(value) -> int:
    """Epoch time in ns, 0 if unknown. Reads RFC 3339, and s, ms or ns by the number's size."""
    if isinstance(value, str):
        m = _RFC3339.fullmatch(value)
        if not m:
            return 0
        try:
            seconds = datetime.fromisoformat(m[1] + m[3].replace("Z", "+00:00")).timestamp()
        except (ValueError, OverflowError):
            return 0
        return int(seconds) * 10**9 + int((m[2] or "").ljust(9, "0"))
    if type(value) not in (int, float) or not 0 < value < 10**19:
        return 0
    if value < 10**11:  # seconds
        return int(value) * 10**9
    if value < 10**14:  # milliseconds
        return int(value) * 10**6
    return int(value)


def _line(rec) -> _Line | None:
    rec = _dict(rec)
    params = _dict(rec.get("params")) or rec  # very old lines have no envelope
    body = _dict(params.get("update"))
    if not body:
        return None
    meta = _dict(params.get("_meta"))
    kind = _str(body.get("sessionUpdate"))
    turn = body.get("prompt_id") if kind == "turn_completed" else meta.get("promptId")
    # A fork stamps the envelope again and keeps _meta, so _meta has the real time.
    at = ns(meta.get("agentTimestampMs")) or ns(rec.get("timestamp"))
    stream = meta.get("streamStartMs")
    return _Line(kind, body, at, _str(turn), stream if type(stream) is int else None, meta)


def _lines(path) -> tuple[list[_Line], int]:
    """The readable lines, and how many raw lines were consumed.

    A broken line in the middle is skipped. A broken last line is not consumed:
    it may still be half written, and the next read must see it whole.
    """
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            raw = fh.readlines()
    except (OSError, TypeError, ValueError):
        return [], 0
    out: list[_Line] = []
    for i, text in enumerate(raw):
        try:
            rec = json.loads(text)
        except (ValueError, RecursionError):
            if i == len(raw) - 1:
                return out, i
            continue
        if line := _line(rec):
            out.append(line)
    return out, len(raw)


def _block_text(block) -> str:
    """The text of one content block. An image is only named: its data is huge."""
    block = _dict(block)
    if block.get("type") == "content":  # tool content is wrapped once more
        block = _dict(block.get("content"))
    if block.get("type") in ("image", "audio"):
        return f"[{block['type']}]"
    return _str(block.get("text"))


def _prompt_index(line: _Line):
    if line.kind != "user_message_chunk":
        return None
    return _dict(line.body.get("_meta")).get("promptIndex")


def _run_before(lines: list[_Line], end: int, turn_id: str) -> list[int]:
    """The user lines of the prompt right before lines[end], oldest first."""
    run: list[int] = []
    for i in range(end - 1, -1, -1):
        index = _prompt_index(lines[i])
        if index is not None and (not run or index == _prompt_index(lines[run[0]])):
            run.insert(0, i)
        elif index is not None or (lines[i].turn and lines[i].turn != turn_id):
            break  # another prompt, or another turn's work
    return run


def _prompt_text(lines: list[_Line], run: list[int]) -> str:
    return "\n".join(t for i in run if (t := _block_text(lines[i].body.get("content"))))


def _find_turn(lines: list[_Line], turn_id: str, prompt: str, since_ns: int) -> list[int] | None:
    """The user lines of this turn. [] if it has lines of its own but no prompt, None if none.

    User lines carry no turn id. They come right before the first line that does. A turn
    that has written nothing else yet is found by its prompt, if no other turn follows it.
    """
    own = next((i for i, line in enumerate(lines) if line.turn == turn_id), None)
    if own is not None:
        return _run_before(lines, own, turn_id)
    end = len(lines)
    while end and not lines[end - 1].turn:
        end -= 1
    users = [i for i in range(end, len(lines)) if _prompt_index(lines[i]) is not None]
    if not users:
        return None
    run = _run_before(lines, users[-1] + 1, turn_id)
    late = lines[run[0]].at >= since_ns - _CLOCK_SLACK_NS
    return run if late and head(_prompt_text(lines, run)) == head(prompt) else None


def _decode(value):
    """A command's output, which the CLI writes as a list of byte numbers, as text."""
    if isinstance(value, list) and value and all(type(b) is int and 0 <= b < 256 for b in value):
        return bytes(value).decode("utf-8", "replace")
    return value


def _tool_output(body: dict):
    """What a tool gave back: its text if it has one, else its raw result."""
    content = body.get("content")
    text = "\n".join(
        t for b in (content if isinstance(content, list) else []) if (t := _block_text(b))
    )
    raw = body.get("rawOutput")
    if _dict(raw).get("type") == "GrepSearch":  # its text only says how many matches
        return _str(_decode(raw.get("stdout"))) or _str(_decode(raw.get("stderr"))) or text
    if text:
        return text
    if not isinstance(raw, dict):
        return raw
    raw = {k: _decode(v) if k == "output" else v for k, v in raw.items() if k != "type"}
    for key in ("text", "content", "output", "output_for_prompt"):
        value = raw.get(key)
        if isinstance(value, dict):  # an MCP tool
            value = value.get("OkayOutput") or value.get("Error")
        if isinstance(value, str) and value:
            return value
    return raw


class _Tools:
    """The tool calls of a turn. Several lines describe one call."""

    def __init__(self):
        self.calls: dict[str, dict] = {}
        self.began: dict[str, int] = {}
        self.results: dict[str, dict] = {}

    def add(self, line: _Line) -> dict | None:
        """Take one line. Returns the call if this is its first line."""
        body = line.body
        cid = _str(body.get("toolCallId"))
        if not cid:
            return None
        new = None if cid in self.calls else {"name": "tool", "input": None, "id": cid}
        call = self.calls.setdefault(cid, new)
        self.began.setdefault(cid, line.at)
        # The title is display text. Only the web search tools of the backend have no name.
        name = _str(_dict(_dict(body.get("_meta")).get("x.ai/tool")).get("name"))
        title = _str(body.get("title")).strip().rstrip(":")
        if name or (title and call["name"] == "tool"):
            call["name"] = name or title
        args = body.get("rawInput")
        if args is not None:
            # "variant" is the CLI's own type tag, not something the model sent.
            call["input"] = (
                {k: v for k, v in args.items() if k != "variant"}
                if isinstance(args, dict)
                else args
            )
        self._result(cid, line)
        return new

    def _result(self, cid: str, line: _Line) -> None:
        body, raw = line.body, _dict(line.body.get("rawOutput"))
        failed = body.get("status") == "failed"
        # A command moved to the background never gets a status.
        over = failed or body.get("status") == "completed" or raw.get("signal") == "backgrounded"
        if not over or cid in self.results:
            return
        output = _tool_output(body)
        began = self.began[cid]
        found = _SUBAGENT_ID.search(output) if isinstance(output, str) else None
        self.results[cid] = {
            "event": "postToolUseFailure" if failed else "postToolUse",
            "ts_ns": line.at,
            "tool_use_id": cid,
            "tool_output": output,
            "error_message": (_str(raw.get("message")) or "tool call failed") if failed else None,
            "duration": (line.at - began) / 10**6 if 0 < began <= line.at else None,
            "subagent_id": _str(raw.get("subagent_id")) or (found[1] if found else ""),
        }


class _Steps:
    """The model steps of a turn. A new model call start time opens the next one."""

    def __init__(self):
        self.steps: list[Step] = []
        self.tools = _Tools()
        self._stream = None
        self._last = ""

    def add(self, line: _Line) -> None:
        if line.kind in _TOOL_KINDS:
            call = self.tools.add(line)
            if call:
                self._step(line).tool_calls.append(call)
        else:
            text = _block_text(line.body.get("content"))
            if not text:
                return
            step = self._step(line)
            name = "text" if line.kind == "agent_message_chunk" else "thinking"
            before = getattr(step, name) or ""
            # Two chunks in a row are one text cut in two.
            glue = "" if not before or self._last == line.kind else "\n"
            setattr(step, name, before + glue + text)
        self._last = line.kind

    def _step(self, line: _Line) -> Step:
        new = line.stream is not None and line.stream != self._stream
        if not self.steps or new:
            self.steps.append(Step(""))
            self._last = ""
        if line.stream is not None:
            self._stream = line.stream
        return self.steps[-1]


def _count(value) -> int:
    return value if type(value) is int and value >= 0 else 0


def _end(out: Update, line: _Line) -> None:
    """Add one turn_completed line. A subagent can have several, one per turn of its run."""
    body, usage = line.body, _dict(line.body.get("usage"))
    cost = _count(usage.get("costUsdTicks"))
    if usage.get("usageIsIncomplete") is True:
        out.incomplete = True
    whole = cost and usage.get("usageIsIncomplete") is not True
    whole = whole and usage.get("costIsPartial") is not True
    # One turn with no sure cost makes the sum unsure.
    out.cost = out.cost + cost if whole and (out.cost or not out.complete) else 0
    out.complete = True
    out.status = _str(body.get("stop_reason"))
    out.error = _str(body.get("error_kind"))
    meta = line.meta
    out.cancel = _str(meta.get("cancellationCategory")) or _str(meta.get("cancelTrigger"))
    for key, name in _TOKENS.items():
        if type(usage.get(name)) is int and usage[name] >= 0:
            out.usage[key] = out.usage.get(key, 0) + usage[name]


def _finish(out: Update, steps: _Steps, user_text: str) -> None:
    out.turn = Turn(index=0, user_text=user_text, steps=steps.steps)
    out.events = list(steps.tools.results.values())
    out.answer = next((s.text for s in reversed(steps.steps) if s.text), "")


def _model(line: _Line) -> str:
    return _str(_dict(line.body.get("_meta")).get("modelId"))


def read_updates(path, turn_id: str, prompt: str = "", since_ns: int = 0) -> Update:
    """Read one turn from a CLI transcript. Missing or broken input gives defaults.

    prompt and since_ns are the prompt hook's text and time. They find a turn that
    has only written its prompt so far.
    """
    lines, count = _lines(Path(path) if path else None)
    out = Update(lines=count)
    run = _find_turn(lines, turn_id, prompt, since_ns) if turn_id else None
    own = [i for i, line in enumerate(lines) if turn_id and line.turn == turn_id]
    begin = min([*(run or []), *own], default=None)
    steps = _Steps()
    for i in own:
        line = lines[i]
        out.last_ns = max(out.last_ns, line.at)
        if line.kind == "turn_completed":
            _end(out, line)
        elif line.kind in _TEXT_KINDS or line.kind in _TOOL_KINDS:
            steps.add(line)
    for i in run or []:
        out.last_ns = max(out.last_ns, lines[i].at)
        out.model = _model(lines[i]) or out.model
    for line in lines:
        sid = _str(line.body.get("subagent_id"))
        if sid and line.kind == "subagent_spawned" and line.body.get("parent_prompt_id") == turn_id:
            out.spawned[sid] = line.body
    out.blocked = out.complete and not run and not steps.steps
    if run or steps.steps or out.complete:
        _finish(out, steps, _prompt_text(lines, run or []) or prompt)
    _look_for_newer(out, lines, turn_id, begin, run or [], since_ns)
    return out


def _look_for_newer(out: Update, lines, turn_id: str, begin, run: list[int], since_ns) -> None:
    """Find work of a turn that started after ours. A late line of an older turn proves nothing."""
    older: set[str] = set()
    for i, line in enumerate(lines):
        after = i > begin if begin is not None else line.at > since_ns
        if not after:
            older.add(line.turn)
            continue
        prompt = _prompt_index(line) is not None and i not in run
        work = bool(line.turn) and line.turn != turn_id and line.turn not in older
        if (prompt or work) and line.at:
            out.newer_ns = min(out.newer_ns or line.at, line.at)
        out.newer_working |= work


def read_run(path, since_ns: int = 0) -> Update:
    """Read a subagent's whole run: every line from since_ns on, as one turn.

    A resumed or forked subagent's transcript starts with a copy of the old one.
    """
    lines, count = _lines(Path(path) if path else None)
    out = Update(lines=count)
    steps = _Steps()
    prompts: list[int] = []
    since_ns -= since_ns % 10**6  # the lines' clock has only milliseconds
    for i, line in enumerate(lines):
        if line.at < since_ns:
            continue
        out.last_ns = max(out.last_ns, line.at)
        if line.kind == "turn_completed":
            _end(out, line)
        elif line.kind in _TEXT_KINDS or line.kind in _TOOL_KINDS:
            steps.add(line)
        elif _prompt_index(line) is not None:
            out.model = _model(line) or out.model
            if not prompts or _prompt_index(line) == _prompt_index(lines[prompts[0]]):
                prompts.append(i)
    if prompts or steps.steps:
        _finish(out, steps, _prompt_text(lines, prompts))
    return out


def cost_usd(ticks: int) -> float | None:
    """The CLI's cost in USD. 0 or missing means unknown."""
    return ticks / 10_000_000_000 if ticks else None
