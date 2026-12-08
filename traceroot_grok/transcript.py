"""Read message transcripts (JSONL) and store turns and model steps.

Line shapes this reader accepts:
  {"role": "user", "message": {"content": [{"type": "text", "text": "<timestamp>..</timestamp>\\n<user_query>..</user_query>"}]}}
  {"role": "assistant", "message": {"content": [{"type": "text", "text": ".."},
                                                {"type": "tool_use", "name": "Shell", "input": {..}}]}}
  {"type": "turn_ended", "status": "success"}

Each assistant line is one model step.
Thinking shows up as the literal text "[REDACTED]" and is dropped.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_QUERY_RE = re.compile(r"<user_query>\s*(.*?)\s*</user_query>", re.DOTALL)
_TIMESTAMP_RE = re.compile(r"<timestamp>.*?</timestamp>\s*", re.DOTALL)
_REDACTED = "[REDACTED]"


@dataclass
class Step:
    text: str
    # [{"name": str, "input": Any, "id": str?}], plus "subagent" on a call that started one
    tool_calls: list = field(default_factory=list)
    thinking: str = ""


@dataclass
class Turn:
    index: int  # 0-based position of this turn's user line among user lines
    user_text: str
    steps: list = field(default_factory=list)
    ended: bool = False  # a turn_ended marker follows the user line
    status: str = ""  # how the marker says it ended, in the stop hook's words
    # Subagents the CLI found with no sure tool call. They go under the turn itself.
    subagents: list = field(default_factory=list)
    strict_tool_ids: bool = False


def turn_from_dict(data: dict) -> Turn:
    """Undo dataclasses.asdict for a turn read back from a pending file."""
    return Turn(**{**data, "steps": [Step(**step) for step in data["steps"]]})


def read_records(path) -> list[dict]:
    """Read JSONL, skipping blank and half-written lines."""
    out = []
    try:
        # "replace": the last line can stop in the middle of a multi-byte character.
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                if isinstance(rec, dict):
                    out.append(rec)
    except OSError:
        pass
    return out


def _blocks(rec: dict) -> list:
    message = rec.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []


def _joined_text(blocks: list) -> str:
    texts = (b.get("text") for b in blocks if b.get("type") == "text")
    return "\n".join(t if isinstance(t, str) else "" for t in texts)


def clean_user_text(text: str) -> str:
    m = _QUERY_RE.search(text)
    return m.group(1) if m else _TIMESTAMP_RE.sub("", text).strip()


def _tool_call(name, args) -> dict:
    """One tool call, under the name and input its hooks report.

    A transcript can wrap a call, such as a subagent's Task:
      CallDynamicTool {"namespace": "cursor", "toolName": "Task", "arguments": {..}}
    """
    wrapped = name == "CallDynamicTool" and isinstance(args, dict)
    if wrapped and args.get("toolName") and "arguments" in args:
        name, args = args["toolName"], args["arguments"]
    return {"name": str(name or "tool"), "input": args}


def assistant_step(rec: dict, *, keep_ids: bool = False) -> Step:
    blocks = _blocks(rec)
    calls = []
    for block in blocks:
        if block.get("type") != "tool_use":
            continue
        name = block.get("name")
        if keep_ids and not isinstance(name, str):
            name = None
        call = _tool_call(name, block.get("input"))
        call_id = block.get("id")
        if keep_ids and isinstance(call_id, str) and call_id:
            call["id"] = call_id
        calls.append(call)
    return Step(_joined_text(blocks).replace(_REDACTED, "").strip(), calls)


def user_text(rec: dict) -> str:
    return clean_user_text(_joined_text(_blocks(rec)))


def _end_status(rec: dict) -> str:
    """completed, aborted or error. A cancelled turn can also be recorded as an error."""
    status = str(rec.get("status") or "")
    if status == "error" and re.search(r"user_stopped|cancell?ed", str(rec.get("error")), re.I):
        return "aborted"
    return "completed" if status == "success" else status


def all_turns(records: list[dict]) -> list[Turn]:
    """Return every turn in the transcript, oldest first."""
    turns: list[Turn] = []
    for rec in records:
        role = rec.get("role")
        if role == "user":
            turns.append(Turn(len(turns), user_text(rec)))
        elif not turns:
            continue
        elif rec.get("type") == "turn_ended":
            turns[-1].ended = True
            turns[-1].status = _end_status(rec)
        elif role == "assistant":
            turns[-1].steps.append(assistant_step(rec))
    return turns


def has_turn_markers(records: list[dict]) -> bool:
    """True if this transcript includes turn_ended lines."""
    return any(r.get("type") == "turn_ended" for r in records)
